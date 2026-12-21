"""`nomikos fetch`: download models once, so `nomikos transcribe` can run offline.

Weights go into the same **Hub cache** the claim loop reads
(`~/.nomikos/hf/cache/`, or `$HF_CACHE_ROOT`), pinned to the registry's Hub
revision and checked against its artifact SHA-256 before they count as there.
"""

from __future__ import annotations

import argparse

from rich.table import Table

from nomikos_inference.cli import console as ui


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "models",
        nargs="*",
        metavar="MODEL",
        help="Model ids to download, as `nomikos fetch --list` names them.",
    )
    parser.add_argument(
        "--api-url",
        metavar="URL",
        help="Platform to sync the model registry from. Defaults to $NOMIKOS_API_URL, then the hosted API.",
    )
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--all", action="store_true", help="Download every model in the registry.")
    which.add_argument(
        "--list",
        action="store_true",
        help="List the models and whether each is already downloaded. Downloads nothing.",
    )


def _list_models() -> int:
    from nomikos_inference.cli import local_models

    table = Table.grid(padding=(0, 2))
    for _ in range(3):
        table.add_column()
    table.add_row("[dim]model[/dim]", "[dim]task[/dim]", "[dim]downloaded[/dim]")
    for model_id, entry in local_models.registry().models.items():
        cached = "yes" if local_models.is_cached(model_id, entry) else "no"
        shown = local_models.display_name_for(model_id, entry)
        table.add_row(ui.value(shown), ui.value(entry.task.value), ui.value(cached))
    ui.out().print(table)
    return ui.EXIT_OK


def run(args: argparse.Namespace) -> int:
    # One line deep, like `run`: the CLI starts with only `rich` installed
    # (the pairing and upgrade tests install the wheel with --no-deps), so the
    # registry and its pydantic models load only when this command runs.
    from nomikos_inference.cli import local_models
    from nomikos_inference.registry.sync import activated_registry

    with activated_registry(api_url=getattr(args, "api_url", None)):
        if args.list:
            if args.models:
                ui.err().print("nomikos fetch: --list takes no model ids")
                return ui.EXIT_FAILED
            return _list_models()

        if args.all:
            if args.models:
                ui.err().print("nomikos fetch: give model ids or --all, not both")
                return ui.EXIT_FAILED
            model_ids = list(local_models.registry().models)
        else:
            model_ids = list(dict.fromkeys(args.models))
        if not model_ids:
            ui.err().print("nomikos fetch: name at least one model, or use --all or --list")
            return ui.EXIT_FAILED

        console = ui.out()
        for model_id in model_ids:
            try:
                model = local_models.resolve(model_id, offline=False)
            except (local_models.LocalModelError, ValueError, OSError) as exc:
                ui.err().print(ui.value(f"nomikos fetch: {model_id}: {exc}"), soft_wrap=True)
                return ui.EXIT_FAILED
            size = local_models.human_size(
                local_models.directory_size(local_models.cache_dir(model.registry_model_id))
            )
            label = model.display_name or model.registry_model_id
            ui.unbroken(
                console,
                f"{label}  {model.hub_revision[:12]}  {size}  {model.artifact}",
            )
        return ui.EXIT_OK


__all__ = ["add_arguments", "run"]
