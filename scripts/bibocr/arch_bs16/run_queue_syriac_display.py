#!/usr/bin/env python
"""Schedule the Syriac reruns of the BibOCR slim/base batch-16 study with display-order
CTC targets (data.text_order=display, the default since 2026-12-29).

Six jobs: West Syriac pretraining for both encoders, then the West and East Syriac
finetunes that start from those pretrains. Results go to a separate folder and W&B group
so the earlier logical-order Syriac runs are kept.

Sixteen jobs: for each arch, three pretrains, four finetunes that start from those
pretrains, and one single-stage Coptic run. A GPU takes a new job only when it has a
free training slot and enough free memory; trainings started by other launchers count.

    .venv/bin/python scripts/bibocr/arch_bs16/run_queue_syriac_display.py --dry-run
    .venv/bin/python scripts/bibocr/arch_bs16/run_queue_syriac_display.py

Stopping the scheduler (SIGINT, SIGTERM, SIGHUP) leaves running trainings alive.

Run this file by path and never import it as ``queue``: the name shadows the standard
library module. Only standard library modules that do not need ``queue`` are used here.
"""

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PYTHON = ".venv/bin/python"
TRAIN_MODULE = "src.train.bibocr"
GROUP = "arch_bs16_display"
OUTPUT_ROOT = "final-checkpoints/bibocr/arch_bs16_display"
LOG_ROOT = "final_model_logs/logs"
OUTPUT_DIR = REPO / OUTPUT_ROOT
STDOUT_DIR = REPO / LOG_ROOT / "arch_bs16_display_stdout"
STATE_FILE = REPO / LOG_ROOT / "arch_bs16_display_queue.json"
NVIDIA_ROOT = Path.home() / "nvidia-580.178" / "usr"

GPUS = (0, 1)
ARCHS = ("slim", "base")
POLL_SECONDS = 60
FINAL_STATUSES = {"done", "failed", "skipped"}

# (priority, name template, data config, training config, pretrain language or None).
# Lower priority numbers launch first; equal numbers are ordered slim before base.
STAGES = (
    (0, "west_syriac_{}_bs16_pretrain_display", "pretraining/west_syriac", "pretraining", None),
    (1, "west_syriac_{}_bs16_finetune_display", "finetuning/west_syriac", "finetuning", "west_syriac"),
    (1, "east_syriac_{}_bs16_finetune_display", "finetuning/east_syriac", "finetuning", "west_syriac"),
)


@dataclass
class Job:
    name: str
    arch: str
    data: str
    training: str
    priority: int
    depends_on: str | None = None
    status: str = "pending"
    gpu: int | None = None
    pid: int | None = None
    started: str | None = None
    finished: str | None = None
    exit_code: int | None = None
    process: subprocess.Popen | None = None
    launched_at: float = 0.0

    @property
    def best(self) -> Path:
        return OUTPUT_DIR / self.name / "best.pt"

    @property
    def log(self) -> Path:
        return STDOUT_DIR / f"{self.name}.log"

    def state(self) -> dict[str, object]:
        keys = ("status", "gpu", "pid", "started", "finished", "exit_code")
        return {key: getattr(self, key) for key in keys}


def build_jobs() -> list[Job]:
    """Return all jobs in launch priority order."""
    jobs = []
    for priority, template, data, training, source in STAGES:
        for arch in ARCHS:
            parent = f"{source}_{arch}_bs16_pretrain_display" if source else None
            jobs.append(Job(template.format(arch), arch, data, training, priority, parent))
    return sorted(jobs, key=lambda job: (job.priority, ARCHS.index(job.arch)))


def build_command(job: Job) -> list[str]:
    command = [
        PYTHON,
        "-m",
        TRAIN_MODULE,
        f"data={job.data}",
        f"model.arch={job.arch}",
        f"training={job.training}",
    ]
    if job.depends_on:
        command.append(f"training.checkpoint={OUTPUT_DIR / job.depends_on / 'best.pt'}")
    return [
        *command,
        "training.batch_size=16",
        "training.num_workers=6",
        "wandb.mode=online",
        f"wandb.group={GROUP}",
        f"wandb.name={job.name}",
        f"output.root={OUTPUT_ROOT}",
        f"logging.root={LOG_ROOT}",
    ]


def now() -> str:
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def training_processes() -> list[tuple[str, list[str]]]:
    """Return (CUDA_VISIBLE_DEVICES, argv) for every BibOCR training on the machine.

    DataLoader workers are forks with the same command line and environment as their
    trainer, so a match whose parent also matches is a worker and is not counted.
    """
    matches: dict[int, tuple[int, list[str]]] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if "python" not in Path(argv[0]).name or argv[1:3] != ["-m", TRAIN_MODULE]:
                continue
            # The command name in stat may contain spaces, so split after its ")".
            parent = int((entry / "stat").read_text().rpartition(")")[2].split()[1])
        except OSError:
            continue  # The process ended while it was being read.
        matches[int(entry.name)] = (parent, argv)

    found = []
    for pid, (parent, argv) in matches.items():
        if parent in matches:
            continue
        try:
            environ = Path(f"/proc/{pid}/environ").read_bytes().decode(errors="replace")
        except OSError:
            continue
        variables = dict(item.partition("=")[::2] for item in environ.split("\0") if item)
        found.append((variables.get("CUDA_VISIBLE_DEVICES", ""), argv))
    return found


def count_trainings() -> dict[int, int]:
    devices = [device for device, _ in training_processes()]
    return {gpu: devices.count(str(gpu)) for gpu in GPUS}


def free_memory() -> dict[int, int]:
    """Return free MiB per GPU, or an empty dict if nvidia-smi gives no usable answer."""
    command = [
        str(NVIDIA_ROOT / "bin" / "nvidia-smi"),
        "--query-gpu=index,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ]
    env = {**os.environ, "LD_LIBRARY_PATH": str(NVIDIA_ROOT / "lib" / "x86_64-linux-gnu")}
    try:
        result = subprocess.run(  # noqa: S603 - fixed command, no outside input
            command, env=env, capture_output=True, text=True, timeout=30, check=True
        )
        rows = [[int(cell) for cell in row.split(",")] for row in result.stdout.splitlines()]
        return {index: total - used for index, used, total in rows}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        log(f"WARNING nvidia-smi query failed, launching nothing this cycle: {error}")
        return {}


def write_state(jobs: list[Job]) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_FILE.with_suffix(".json.tmp")
    state = {job.name: job.state() for job in jobs}
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(STATE_FILE)


def launch(job: Job, gpu: int, free_mib: int) -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    job.gpu, job.started, job.launched_at = gpu, now(), time.time()
    try:
        with job.log.open("w", encoding="utf-8") as output:
            # A new session keeps Ctrl-C and a closed terminal away from the training.
            job.process = subprocess.Popen(  # noqa: S603 - command is built from constants
                build_command(job),
                cwd=REPO,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as error:
        job.status, job.finished = "failed", now()
        log(f"FAILED  {job.name}: could not start: {error}")
        return
    job.status, job.pid = "running", job.process.pid
    log(f"LAUNCH  {job.name} gpu={gpu} pid={job.pid} free={free_mib}MiB log={job.log}")


def collect_finished(jobs: list[Job]) -> None:
    for job in jobs:
        if job.status != "running" or job.process is None:
            continue
        code = job.process.poll()
        if code is None:
            continue
        job.exit_code, job.finished = code, now()
        if code == 0 and job.best.exists():
            job.status = "done"
            log(f"DONE    {job.name} gpu={job.gpu}")
        else:
            job.status = "failed"
            reason = f"exit code {code}" if code else "exit code 0 but best.pt is missing"
            log(f"FAILED  {job.name} gpu={job.gpu}: {reason}, see {job.log}")


def skip_blocked(jobs: list[Job]) -> None:
    by_name = {job.name: job for job in jobs}
    for job in jobs:
        if job.status != "pending" or job.depends_on is None:
            continue
        parent = by_name.get(job.depends_on)
        if parent is None:
            reason = "is not part of this queue"
        elif parent.status in {"failed", "skipped"}:
            reason = parent.status
        else:
            continue
        job.status, job.finished = "skipped", now()
        log(f"SKIPPED {job.name}: dependency {job.depends_on} {reason}")


def launch_ready(jobs: list[Job], slots: int, min_free_mib: int) -> None:
    """Start at most one job per GPU, on the GPU with the most free memory first."""
    done = {job.name for job in jobs if job.status == "done"}
    ready = [
        job
        for job in jobs
        if job.status == "pending" and (job.depends_on is None or job.depends_on in done)
    ]
    if not ready:
        return
    memory = free_memory()
    running = count_trainings()
    open_gpus = [
        gpu for gpu in GPUS if running[gpu] < slots and memory.get(gpu, -1) >= min_free_mib
    ]
    open_gpus.sort(key=lambda gpu: memory[gpu], reverse=True)
    for gpu, job in zip(open_gpus, ready, strict=False):
        launch(job, gpu, memory[gpu])


def test_cer(job: Job) -> str:
    """Return the test CER written by this launch; older files are ignored."""
    path = OUTPUT_DIR / job.name / "test_metrics.json"
    try:
        if path.stat().st_mtime < job.launched_at:
            return "missing"
        return f"{float(json.loads(path.read_text(encoding='utf-8'))['cer']):.4f}"
    except (OSError, ValueError, KeyError, TypeError):
        return "missing"


def print_summary(jobs: list[Job]) -> None:
    width = max(len(job.name) for job in jobs)
    print(f"\n{'job':<{width}}  {'status':<8} {'gpu':<4} test CER", flush=True)
    for job in jobs:
        gpu = "-" if job.gpu is None else job.gpu
        cer = test_cer(job) if job.status == "done" else "-"
        print(f"{job.name:<{width}}  {job.status:<8} {gpu:<4} {cer}", flush=True)


def print_plan(jobs: list[Job], slots: int, min_free_mib: int) -> None:
    print(f"Dry run: {len(jobs)} jobs, slots={slots}, min_free_mib={min_free_mib}")
    memory, running = free_memory(), count_trainings()
    for gpu in GPUS:
        print(f"GPU {gpu}: {running[gpu]} trainings, {memory.get(gpu, 'unknown')} MiB free")
    for number, job in enumerate(jobs, start=1):
        print(f"\n{number:2d}. {job.name}  (priority {job.priority})")
        print(f"    depends on: {job.depends_on or 'nothing'}")
        print(f"    log: {job.log}")
        print(f"    CUDA_VISIBLE_DEVICES=<gpu> {shlex.join(build_command(job))}")


def run(jobs: list[Job], slots: int, min_free_mib: int) -> int:
    active = {arg for _, argv in training_processes() for arg in argv}
    duplicates = [job.name for job in jobs if f"wandb.name={job.name}" in active]
    if duplicates:
        log(f"ERROR already running, refusing to start: {', '.join(duplicates)}")
        return 2
    for job in jobs:
        if job.best.exists():
            log(f"WARNING {job.name} already has a best.pt, which this run will overwrite")

    stop_signals: list[int] = []
    for name in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(name, lambda number, _frame: stop_signals.append(number))

    STDOUT_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Queue started: {len(jobs)} jobs, slots={slots}, min_free_mib={min_free_mib}")
    while not stop_signals:
        collect_finished(jobs)
        skip_blocked(jobs)
        launch_ready(jobs, slots, min_free_mib)
        write_state(jobs)
        if all(job.status in FINAL_STATUSES for job in jobs):
            print_summary(jobs)
            return 0 if all(job.status == "done" for job in jobs) else 1
        # Sleep in short steps so that a stop signal is acted on promptly.
        deadline = time.monotonic() + POLL_SECONDS
        while not stop_signals and time.monotonic() < deadline:
            time.sleep(min(1.0, POLL_SECONDS))

    collect_finished(jobs)
    write_state(jobs)
    alive = [f"{job.name} (pid {job.pid})" for job in jobs if job.status == "running"]
    log(f"Stopped by signal {stop_signals[0]}. Left running: {', '.join(alive) or 'none'}")
    return 128 + stop_signals[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Queue the BibOCR slim/base batch-16 runs.")
    parser.add_argument("--slots", type=int, default=4, help="max trainings per GPU")
    parser.add_argument("--min-free-mib", type=int, default=12000, help="free memory to launch")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, launch nothing")
    parser.add_argument("--only", default="", help="comma separated job names")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    jobs = build_jobs()
    if args.only:
        wanted = {name.strip() for name in args.only.split(",") if name.strip()}
        unknown = wanted - {job.name for job in jobs}
        if unknown or not wanted:
            print(f"--only has unknown or no job names: {sorted(unknown)}", file=sys.stderr)
            return 2
        jobs = [job for job in jobs if job.name in wanted]
    if args.dry_run:
        print_plan(jobs, args.slots, args.min_free_mib)
        return 0
    return run(jobs, args.slots, args.min_free_mib)


if __name__ == "__main__":
    sys.exit(main())
