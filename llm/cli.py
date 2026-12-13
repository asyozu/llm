"""Minimal interactive chat and model management."""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .cleanup import CleanupError, plan_cleanup, remove_targets
from .models import DEFAULT, MODELS, ModelError, prepare, resolve


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm", description="Local LLM runner for ASUS UX3405CA (Intel GPU)")
    parser.add_argument("--version", action="version", version=__version__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--model", choices=MODELS, help="chat model")
    actions.add_argument("--list", action="store_true", help="list supported models")
    actions.add_argument("--info", "--doctor", dest="info", action="store_true", help="check laptop and GPU")
    actions.add_argument("--pull", choices=MODELS, help="download model")
    actions.add_argument("--clear-cache", choices=MODELS, help="remove compiled GPU cache")
    actions.add_argument("--remove", choices=MODELS, help="remove model and cache")
    parser.add_argument("-y", "--yes", action="store_true", help="skip deletion confirmation")
    return parser


def _list_models() -> None:
    for alias, model in MODELS.items():
        status = "installed" if model.is_installed() else "not installed"
        default = ", default" if alias == DEFAULT else ""
        print(f"{alias:15} {model.name} [{status}{default}]")


def _paste() -> str:
    print("Paste question/code, then /end on a separate line.")
    lines = []
    while (line := input()) != "/end":
        lines.append(line)
    return "\n".join(lines)


def _chat(alias: str | None) -> None:
    from .engine import DeviceLostError, EngineError, GPUEngine
    from .hardware import format_machine_info, verify_machine
    from .terminal import Terminal

    terminal = Terminal()
    model = resolve(alias)
    machine = verify_machine()
    terminal.info(format_machine_info(machine))
    print(flush=True)
    prepare(model)
    engine = GPUEngine(model, machine.openvino_version)
    try:
        engine.load()
        terminal.status("Chat ready. /paste, /reset, /exit, /info, /models")
        while True:
            prompt = terminal.prompt()
            command = prompt.strip().lower()
            if command in {"/exit", "/quit"}:
                break
            if command == "/reset":
                engine.reset()
                terminal.status("Context reset.")
                continue
            if command == "/info":
                terminal.info(f"{format_machine_info(machine)}\nModel   : {model.name}")
                continue
            if command == "/models":
                _list_models()
                continue
            if command == "/paste":
                prompt = _paste()
            if not prompt.strip():
                continue

            try:
                terminal.reply(engine, prompt)
            except DeviceLostError:
                raise
            except EngineError as exc:
                print(f"\nGeneration error: {exc}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        engine.close()


def _cleanup(alias: str, include_model: bool, assume_yes: bool) -> None:
    targets = plan_cleanup(resolve(alias), include_model)
    if not targets:
        print("No matching local files.")
        return
    print("Remove:")
    for path, _ in targets:
        print(f"  {path}")
    if not assume_yes and input("Proceed? [y/N]: ").strip().lower() not in {"y", "yes"}:
        print("Cancelled.")
        return
    print(f"Removed {remove_targets(targets)} path(s).")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    from .engine import EngineError
    from .hardware import HardwareError, format_machine_info, verify_machine

    try:
        if args.list:
            _list_models()
        elif args.info:
            from .terminal import Terminal

            Terminal().info(format_machine_info(verify_machine()))
        elif args.pull:
            print(f"Model ready: {prepare(resolve(args.pull))}")
        elif args.clear_cache or args.remove:
            _cleanup(args.clear_cache or args.remove, bool(args.remove), args.yes)
        else:
            _chat(args.model)
    except (ModelError, HardwareError, EngineError, CleanupError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
