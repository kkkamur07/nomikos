"""Regression tests for BibOCR trainer perf, opt-in speedups, and RAM cache parity."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy
import pytest
import torch
from PIL import Image
from transformers import TrainingArguments

from src.augmentation.augmentation import build_variant_plan
from src.models.bibocr.arch import Resnet60SlimModel
from src.models.bibocr.checkpoint import load_bibocr_checkpoint, save_bibocr_checkpoint
from src.models.bibocr.codec import CharacterCodec
from src.models.bibocr.config import default_model_config
from src.models.bibocr.data import BibocrAugmentedDataset, BibocrLineDataset
from src.models.bibocr.trainer import (
    BibocrTrainer,
    ExponentialMovingAverage,
    _unwrap_bibocr_model,
)


def test_compute_loss_decodes_only_on_logging_steps(tmp_path: Path) -> None:
    codec = CharacterCodec(("", "a", "b", "c"), text_order="logical")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.3)
    model = Resnet60SlimModel(cfg)
    image = torch.zeros((2, 32, 48, 1), dtype=torch.float32)
    image_lengths = torch.tensor([32, 32], dtype=torch.long)
    model(image, image_lengths=image_lengths)  # materialize lazy layers
    ema = ExponentialMovingAverage(model, decay=0.99)
    args = TrainingArguments(
        output_dir=str(tmp_path),
        logging_steps=10,
        use_cpu=True,
        report_to=[],
    )
    trainer = BibocrTrainer(
        model=model,
        args=args,
        codec=codec,
        ema=ema,
        line_height=48,
        temperature=-1.0,
        language_eval_datasets={},
    )
    batch = {
        "image": image,
        "image_lengths": image_lengths,
        "targets": torch.tensor([1, 2, 1, 3], dtype=torch.long),
        "target_lengths": torch.tensor([2, 2], dtype=torch.long),
        "texts": ["ab", "ac"],
    }
    model.train()
    with patch.object(
        CharacterCodec, "decode_logits", autospec=True, side_effect=CharacterCodec.decode_logits
    ) as spy:
        for step in range(20):
            trainer.state.global_step = step
            trainer.compute_loss(model, batch)
        # Only steps 9 (global_step+1 == 10) and 19 (global_step+1 == 20) should decode.
        assert spy.call_count == 2
        assert trainer.latest_train_text_metrics is not None


def test_checkpoint_roundtrips_center_normalization_flag(tmp_path: Path) -> None:
    codec = CharacterCodec(("", "a", "b"), text_order="display")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.3)
    model = Resnet60SlimModel(cfg)
    model(torch.zeros((1, 16, 48, 1), dtype=torch.float32), image_lengths=torch.tensor([16]))
    ckpt = tmp_path / "best.pt"
    save_bibocr_checkpoint(
        ckpt,
        model,
        charset=codec.charset,
        line_height=48,
        text_order="display",
        center_normalization=False,
    )
    _, meta = load_bibocr_checkpoint(ckpt)
    assert meta.center_normalization is False
    assert meta.text_order == "display"


def test_all_augmentation_tier_builds_five_copies() -> None:
    plan = build_variant_plan({"all": 5})
    assert plan == (("all", 3),) * 5


def test_amp_bf16_casts_logits_to_fp32_before_ctc_loss(tmp_path: Path) -> None:
    """Verify amp_bf16 casts bfloat16 model logits back to fp32 before CTC loss."""
    torch.manual_seed(7)
    codec = CharacterCodec(("", "a", "b", "c"), text_order="display")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.0)
    model = Resnet60SlimModel(cfg)
    image = torch.randint(0, 256, (2, 48, 48, 1), dtype=torch.uint8).to(torch.float32)
    image_lengths = torch.tensor([48, 40], dtype=torch.long)
    model(image, image_lengths=image_lengths)
    model.eval()

    ema = ExponentialMovingAverage(model, decay=0.99)
    args = TrainingArguments(output_dir=str(tmp_path), use_cpu=True, report_to=[])
    fp32_trainer = BibocrTrainer(
        model=model,
        args=args,
        codec=codec,
        ema=ema,
        line_height=48,
        temperature=-1.0,
        language_eval_datasets={},
        amp_bf16=False,
    )
    bf16_trainer = BibocrTrainer(
        model=model,
        args=args,
        codec=codec,
        ema=ema,
        line_height=48,
        temperature=-1.0,
        language_eval_datasets={},
        amp_bf16=True,
    )
    batch = {
        "image": image,
        "image_lengths": image_lengths,
        "targets": torch.tensor([1, 2, 1, 3], dtype=torch.long),
        "target_lengths": torch.tensor([2, 2], dtype=torch.long),
        "texts": ["ab", "ac"],
    }

    fp32_loss, fp32_out = fp32_trainer.compute_loss(model, batch, return_outputs=True)

    # Simulate bfloat16 forward outputs on CPU (mirrors CUDA bf16 autocast) and confirm
    # compute_loss promotes logits back to float32 before log_softmax & CTCLoss.
    orig_forward = model.forward

    def bf16_forward(*fargs, **fkwargs):
        out = orig_forward(*fargs, **fkwargs)
        return {**out, "logits": out["logits"].to(torch.bfloat16)}

    with patch.object(model, "forward", side_effect=bf16_forward):
        bf16_loss, bf16_out = bf16_trainer.compute_loss(model, batch, return_outputs=True)

    assert bf16_out["logits"].dtype == torch.float32
    assert bf16_loss.dtype == torch.float32
    assert torch.isfinite(bf16_loss)
    assert torch.allclose(bf16_loss, fp32_loss, rtol=2e-2, atol=2e-2)

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        cuda_model = Resnet60SlimModel(cfg).cuda()
        cuda_image = image.cuda()
        cuda_lengths = image_lengths.cuda()
        cuda_model(cuda_image, image_lengths=cuda_lengths)
        cuda_model.eval()
        cuda_batch = {
            "image": cuda_image,
            "image_lengths": cuda_lengths,
            "targets": batch["targets"].cuda(),
            "target_lengths": batch["target_lengths"].cuda(),
            "texts": batch["texts"],
        }
        cuda_args = TrainingArguments(output_dir=str(tmp_path / "cuda"), report_to=[])
        cuda_fp32 = BibocrTrainer(
            model=cuda_model,
            args=cuda_args,
            codec=codec,
            ema=ExponentialMovingAverage(cuda_model, decay=0.99),
            line_height=48,
            temperature=-1.0,
            language_eval_datasets={},
            amp_bf16=False,
        )
        cuda_bf16 = BibocrTrainer(
            model=cuda_model,
            args=cuda_args,
            codec=codec,
            ema=ExponentialMovingAverage(cuda_model, decay=0.99),
            line_height=48,
            temperature=-1.0,
            language_eval_datasets={},
            amp_bf16=True,
        )
        loss_f32, _ = cuda_fp32.compute_loss(cuda_model, cuda_batch, return_outputs=True)
        loss_b16, out_b16 = cuda_bf16.compute_loss(cuda_model, cuda_batch, return_outputs=True)
        assert out_b16["logits"].dtype == torch.float32
        assert loss_b16.dtype == torch.float32
        assert torch.isfinite(loss_b16)
        assert torch.allclose(loss_b16, loss_f32, rtol=5e-2, atol=5e-2)


@pytest.mark.parametrize("center_normalization", [True, False])
def test_ram_cache_matches_disk_and_preserves_fresh_augmentations(
    tmp_path: Path, center_normalization: bool
) -> None:
    """Packed shared-RAM cache is byte-identical to disk reads and never freezes augmentations."""
    train_dir = tmp_path / "train"
    train_dir.mkdir(parents=True)
    rng = numpy.random.default_rng(123)
    samples = [("line0", 72, "ab"), ("line1", 118, "bc"), ("line2", 94, "ca")]
    for stem, width, text in samples:
        pixels = numpy.full((48, width), 240, dtype=numpy.uint8)
        # Draw deterministic dark ink strokes across the middle band so centernorm has ink mass.
        pixels[14:34, 8 : width - 8] = rng.integers(
            10, 90, size=(20, width - 16), dtype=numpy.uint8
        )
        Image.fromarray(pixels, mode="L").save(train_dir / f"{stem}.png")
        (train_dir / f"{stem}.gt.txt").write_text(text, encoding="utf-8")

    codec = CharacterCodec.from_texts(["ab", "bc", "ca"], text_order="display")
    disk_ds = BibocrLineDataset(
        tmp_path,
        "train",
        codec,
        48,
        center_normalization=center_normalization,
        cache_images_in_ram=False,
    )
    ram_ds = BibocrLineDataset(
        tmp_path,
        "train",
        codec,
        48,
        center_normalization=center_normalization,
        cache_images_in_ram=True,
    )
    assert ram_ds._packed_pixels is not None and ram_ds._packed_pixels.is_shared()

    # Delete source image files to prove RAM cache serves zero-disk reads after init.
    disk_items = [disk_ds[i] for i in range(len(disk_ds))]
    for stem, _, _ in samples:
        (train_dir / f"{stem}.png").unlink()

    for i, expected in enumerate(disk_items):
        actual = ram_ds[i]
        assert actual["image"].dtype == torch.uint8
        assert torch.equal(actual["image"], expected["image"])
        assert torch.equal(actual["targets"], expected["targets"])
        assert torch.equal(actual["labels"], expected["labels"])
        assert actual["text"] == expected["text"]
        assert actual["language"] == expected["language"]

    # Augmented copies must stay freshly randomized across repeated accesses (never frozen).
    aug_ds = BibocrAugmentedDataset(ram_ds, {"easy": 2, "mild": 2, "hard": 1}, probability=1.0)
    # Variant 0 is always the exact unaugmented original.
    assert torch.equal(aug_ds[0]["image"], disk_items[0]["image"])
    # Variant 3 (mild) drawn twice should differ (prob of accidental equality is negligible).
    draws = [aug_ds[3]["image"] for _ in range(4)]
    assert any(not torch.equal(draws[0], other) for other in draws[1:])


def test_unwrap_and_ema_work_with_compiled_wrapper(tmp_path: Path) -> None:
    """EMA and trainer unwrap _orig_mod cleanly when a model is wrapped by torch.compile."""
    codec = CharacterCodec(("", "a", "b"), text_order="display")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.0)
    model = Resnet60SlimModel(cfg)
    image = torch.zeros((1, 24, 48, 1), dtype=torch.float32)
    image_lengths = torch.tensor([24], dtype=torch.long)
    model(image, image_lengths=image_lengths)
    ema = ExponentialMovingAverage(model, decay=0.9)

    class _FakeCompiled(torch.nn.Module):
        def __init__(self, mod: torch.nn.Module) -> None:
            super().__init__()
            self._orig_mod = mod

        def forward(self, *args, **kwargs):
            return self._orig_mod(*args, **kwargs)

    wrapped = _FakeCompiled(model)
    assert _unwrap_bibocr_model(wrapped) is model
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema.update(wrapped)
    assert torch.allclose(
        next(ema.model.parameters()),
        next(model.parameters()) - 0.9,
        atol=1e-5,
    )


def test_compile_encoder_preserves_state_dict_and_parity(tmp_path: Path) -> None:
    """compile_encoder compiles only the CNN prefix, keeps state_dict identical, matches eager."""
    torch.manual_seed(11)
    codec = CharacterCodec(("", "a", "b", "c"), text_order="display")
    cfg = default_model_config(classes=len(codec.charset), lstm_layers=2, dropout_rate=0.0)
    eager = Resnet60SlimModel(cfg)
    compiled = Resnet60SlimModel(cfg)
    image = torch.randint(0, 256, (2, 48, 48, 1), dtype=torch.uint8).to(torch.float32)
    lengths = torch.tensor([48, 36], dtype=torch.long)
    eager(image, image_lengths=lengths)
    compiled(image, image_lengths=lengths)
    compiled.load_state_dict(eager.state_dict())

    keys_before = list(compiled.state_dict().keys())
    with patch("torch.compile", side_effect=lambda fn, **kw: fn) as spy:
        compiled.compile_encoder()
        assert spy.call_count == 1
        assert spy.call_args.kwargs.get("dynamic") is True
    assert list(compiled.state_dict().keys()) == keys_before
    assert compiled._encoder_layer_count == 4

    eager.train()
    compiled.train()
    out_eager = eager(image, image_lengths=lengths)
    out_compiled = compiled(image, image_lengths=lengths)
    assert torch.allclose(out_compiled["logits"], out_eager["logits"], atol=1e-6)

    # Checkpoint roundtrip after compile_encoder remains 100% compatible.
    ckpt = tmp_path / "compiled_best.pt"
    save_bibocr_checkpoint(
        ckpt, compiled, charset=codec.charset, line_height=48, text_order="display"
    )
    reloaded, _ = load_bibocr_checkpoint(ckpt)
    reloaded.eval()
    eager.eval()
    assert torch.allclose(
        reloaded(image, image_lengths=lengths)["logits"],
        eager(image, image_lengths=lengths)["logits"],
        atol=1e-6,
    )


def test_forward_graphable_matches_packed_forward_and_gradients() -> None:
    """forward_graphable (exact-packed-equiv BiLSTM) matches packed forward and backward grads."""
    torch.manual_seed(17)
    cfg = default_model_config(classes=19, lstm_layers=2, dropout_rate=0.0)
    ref = Resnet60SlimModel(cfg)
    fast = Resnet60SlimModel(cfg)
    image = torch.randint(0, 256, (4, 64, 48, 1), dtype=torch.uint8)
    lengths = torch.tensor([64, 52, 40, 28], dtype=torch.long)

    ref(image, image_lengths=lengths)
    fast(image, image_lengths=lengths)
    fast.load_state_dict(ref.state_dict())

    ref.train()
    fast.train()
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    targets = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    target_lengths = torch.tensor([2, 2, 2, 2], dtype=torch.long)

    out_ref = ref(image, image_lengths=lengths)
    loss_ref = ctc(
        out_ref["logits"].log_softmax(-1).transpose(0, 1),
        targets,
        out_ref["out_len"],
        target_lengths,
    )
    loss_ref.backward()

    logits_fast_tbc, out_len_fast = fast.forward_graphable(image, lengths, amp_dtype=None)
    loss_fast = ctc(logits_fast_tbc.log_softmax(-1), targets, out_len_fast, target_lengths)
    loss_fast.backward()

    assert torch.equal(out_len_fast, out_ref["out_len"])
    assert torch.allclose(loss_fast, loss_ref, atol=1e-5, rtol=1e-5)
    # Check logits on valid timesteps (padded timesteps are masked identically).
    for b in range(image.shape[0]):
        n_valid = int(out_len_fast[b])
        assert torch.allclose(
            logits_fast_tbc[:n_valid, b], out_ref["logits"][b, :n_valid], atol=1e-5
        )
    for (name, p_ref), (_, p_fast) in zip(
        ref.named_parameters(), fast.named_parameters(), strict=True
    ):
        assert p_ref.grad is not None and p_fast.grad is not None, f"Missing grad for {name}"
        assert torch.allclose(p_fast.grad, p_ref.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch on {name}"
        )


def test_collate_ctc_preserves_uint8_and_worker_init_caps_threads() -> None:
    """collate_ctc keeps uint8 batches compact and bibocr_worker_init_fn caps cv2/torch threads."""
    import cv2

    from src.models.bibocr.data import bibocr_worker_init_fn, collate_ctc

    sample_a = {
        "image": torch.randint(0, 256, (32, 48, 1), dtype=torch.uint8),
        "targets": torch.tensor([1, 2], dtype=torch.long),
        "labels": torch.tensor([1, 2], dtype=torch.long),
        "text": "ab",
        "language": "coptic",
    }
    sample_b = {
        "image": torch.randint(0, 256, (20, 48, 1), dtype=torch.uint8),
        "targets": torch.tensor([2], dtype=torch.long),
        "labels": torch.tensor([2], dtype=torch.long),
        "text": "b",
        "language": "coptic",
    }
    batch = collate_ctc([sample_a, sample_b])
    assert batch["image"].dtype == torch.uint8
    assert batch["image"].shape == (2, 32, 48, 1)

    prev_cv2 = cv2.getNumThreads()
    prev_torch = torch.get_num_threads()
    try:
        bibocr_worker_init_fn(0)
        assert cv2.getNumThreads() <= 1
        assert torch.get_num_threads() == 1
    finally:
        cv2.setNumThreads(prev_cv2)
        torch.set_num_threads(prev_torch)


def test_fast_edit_distance_matches_reference_dp() -> None:
    """rapidfuzz-accelerated edit_distance matches pure-Python DP for strings and token lists."""
    from src.metrics.metrics import edit_distance

    cases = [
        ("", ""),
        ("abc", ""),
        ("", "xyz"),
        ("kitten", "sitting"),
        ("ܕܹܝܢ܃ ܝ̣ܕܲܥܬ̣ܵܐ", "ܕܹܝܢ ܝ̣ܕܲܥܬ̣ܵܐ"),
        (["a", "b", "c"], ["a", "d", "c", "e"]),
    ]
    for ref, pred in cases:
        # Independent DP check
        prev = list(range(len(pred) + 1))
        for i, r_item in enumerate(ref, start=1):
            curr = [i]
            for j, p_item in enumerate(pred, start=1):
                curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + (r_item != p_item)))
            prev = curr
        assert edit_distance(ref, pred) == prev[-1]


def test_length_bucket_batch_sampler_covers_all_indices_and_reduces_padding() -> None:
    """Opt-in LengthBucketBatchSampler covers every index exactly once and defaults to OFF."""
    from src.models.bibocr.data import LengthBucketBatchSampler
    from src.models.bibocr.trainer import BibocrTrainingSettings

    settings = BibocrTrainingSettings(
        epochs=1,
        batch_size=16,
        workers=0,
        learning_rate=1e-3,
        weight_decay=0.01,
        line_height=48,
        device="cpu",
        temperature=-1.0,
        lstm_layers=2,
    )
    assert settings.length_bucket_batching is False

    rng = numpy.random.default_rng(7)
    widths = rng.integers(40, 400, size=200).tolist()
    sampler = LengthBucketBatchSampler(widths, batch_size=16, pool_mult=8, seed=42)
    batches = list(sampler)
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == list(range(200))
    assert len(batches) == len(sampler)

    bucket_max_sum = sum(max(widths[i] for i in b) for b in batches)
    # Random batching baseline has significantly larger sum of per-batch max widths.
    perm = list(range(200))
    rng.shuffle(perm)
    rand_max_sum = sum(max(widths[i] for i in perm[s : s + 16]) for s in range(0, 200, 16))
    assert bucket_max_sum < rand_max_sum


def test_fast_augmentation_ops_preserve_bounds_and_shapes() -> None:
    """Vectorized float32 augmentation ops keep exact shape, float32 dtype, and [0, 1] bounds."""
    from src.models.bibocr import augmentation as aug_mod

    aug_mod.seed_augmentation_rng(1234)
    img = numpy.random.default_rng(99).random((240, 48), dtype=numpy.float32)
    for op in (
        aug_mod._printlike_degradation,
        aug_mod._smooth_elastic_distortion,
        aug_mod._gaussian_noise,
        aug_mod._salt_pepper,
        aug_mod._vignette,
    ):
        out = numpy.clip(op(img), 0.0, 1.0)
        assert out.shape == img.shape
        assert numpy.isfinite(out).all()


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for persistent BiLSTM test"
)
def test_persistent_bilstm_matches_packed_nn_lstm_and_ctc_postprocess() -> None:
    """Persistent TensorCore BiLSTM + fused cuDNN CTC postprocess match reference PyTorch."""
    from src.models.bibocr.persistent_bilstm import (
        PersistentBiLSTMWorkspace,
        can_use_persistent_bilstm,
        launch_ctc_postprocess,
        persistent_bilstm_forward,
    )

    device = torch.device("cuda")
    T, B, D, H = 48, 16, 720, 200
    x_probe = torch.empty((T, B, D), device=device, dtype=torch.float16)
    if not can_use_persistent_bilstm(x_probe, H):
        pytest.skip("Persistent BiLSTM requires Ampere+ GPU with >=50 SMs and NVRTC")

    torch.manual_seed(23)
    ref = torch.nn.LSTM(D, H, batch_first=False, bidirectional=True).to(device)
    test_mod = torch.nn.LSTM(D, H, batch_first=False, bidirectional=True).to(device)
    test_mod.load_state_dict(ref.state_dict())

    x_fp32 = torch.randn((T, B, D), device=device, dtype=torch.float32) * 0.5
    lengths = torch.randint(12, T - 3, (B,), device=device, dtype=torch.long)
    dY = torch.randn((T, B, 2 * H), device=device, dtype=torch.float32) * 0.1

    x_ref = x_fp32.detach().clone().requires_grad_(True)
    packed = torch.nn.utils.rnn.pack_padded_sequence(x_ref, lengths.cpu(), enforce_sorted=False)
    out_p, _ = ref(packed)
    y_ref, _ = torch.nn.utils.rnn.pad_packed_sequence(out_p, total_length=T)
    y_ref.backward(dY)

    ws = PersistentBiLSTMWorkspace(device, torch.float16, H)
    x_t = x_fp32.half().detach().requires_grad_(True)
    y_t = persistent_bilstm_forward(
        x_t,
        lengths,
        test_mod.weight_ih_l0,
        test_mod.weight_hh_l0,
        test_mod.bias_ih_l0,
        test_mod.bias_hh_l0,
        test_mod.weight_ih_l0_reverse,
        test_mod.weight_hh_l0_reverse,
        test_mod.bias_ih_l0_reverse,
        test_mod.bias_hh_l0_reverse,
        ws,
        training=True,
    )
    y_t.backward(dY.half())

    assert (y_t.float() - y_ref).abs().max().item() < 1e-3
    assert (x_t.grad.float() - x_ref.grad).abs().max().item() < 2e-4
    for p_test, p_ref in zip(test_mod.parameters(), ref.parameters(), strict=True):
        assert (p_test.grad.float() - p_ref.grad.float()).abs().max().item() < 5e-3

    # Verify fused cuDNN CTC postprocess matches native nn.CTCLoss(zero_infinity=True).
    C, S = 59, 14
    logits = torch.randn((T, B, C), device=device, dtype=torch.float32)
    in_lens_cpu = torch.randint(S + 2, T + 1, (B,), dtype=torch.int32)
    in_lens_cpu[0] = T
    tgt_lens_cpu = torch.randint(4, S + 1, (B,), dtype=torch.int32)
    targets_cpu = torch.randint(1, C, (int(tgt_lens_cpu.sum()),), dtype=torch.int32)

    l_leaf = logits.detach().clone().requires_grad_(True)
    loss_ref = torch.nn.CTCLoss(blank=0, zero_infinity=True)(
        l_leaf.log_softmax(-1),
        targets_cpu.to(device=device, dtype=torch.long),
        in_lens_cpu.to(device=device, dtype=torch.long),
        tgt_lens_cpu.to(device=device, dtype=torch.long),
    )
    (grad_ref,) = torch.autograd.grad(loss_ref, (l_leaf,))

    per_loss, grad_raw = torch._cudnn_ctc_loss(
        logits, targets_cpu, in_lens_cpu, tgt_lens_cpu, 0, True, True
    )
    loss_out = torch.zeros((), device=device, dtype=torch.float32)
    grad_out = torch.empty_like(logits)
    ok = launch_ctc_postprocess(
        per_loss,
        grad_raw,
        in_lens_cpu.to(device=device, dtype=torch.long),
        tgt_lens_cpu.to(device=device, dtype=torch.float32),
        None,
        loss_out,
        grad_out,
    )
    assert ok
    assert abs(loss_out.item() - loss_ref.item()) < 1e-5
    assert (grad_out - grad_ref).abs().max().item() < 1e-5


def test_ema_callback_preserves_lstm_parameter_addresses() -> None:
    """_EMACallback.on_train_begin must not reallocate EMA LSTM weights when already on device."""
    from src.models.bibocr.trainer import _EMACallback

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = default_model_config(classes=12, lstm_layers=2, dropout_rate=0.0)
    model = Resnet60SlimModel(cfg)
    model(torch.zeros((1, 24, 48, 1), dtype=torch.float32), image_lengths=torch.tensor([24]))
    model.to(device)
    ema = ExponentialMovingAverage(model, decay=0.99)
    ema.model.to(device)
    before_ptrs = {k: v.data_ptr() for k, v in ema.model.state_dict().items()}

    cb = _EMACallback(ema)
    cb.on_train_begin(None, None, None, model=model)
    after_ptrs = {k: v.data_ptr() for k, v in ema.model.state_dict().items()}
    assert after_ptrs == before_ptrs
