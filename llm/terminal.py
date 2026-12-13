"""Terminal presentation only; model output is never executed."""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

if TYPE_CHECKING:
    from .engine import GPUEngine

# Keep newlines/tabs for code, but never pass model-supplied terminal controls.
_CONTROLS = dict.fromkeys([*range(9), 11, 12, *range(13, 32), *range(127, 160)])


class Terminal:
    def __init__(self, console: Console | None = None):
        self.console = console if console is not None else Console(markup=False, highlight=False, emoji=False)
        self.styled = (self.console.is_terminal and self.console.is_interactive
                       and not self.console.is_dumb_terminal and not self.console.no_color
                       and self.console.color_system is not None)

    def info(self, message: str) -> None:
        if not self.styled:
            print(message)
            return
        text = Text()
        for i, line in enumerate(message.translate(_CONTROLS).splitlines()):
            if i:
                text.append("\n")
            label, sep, value = line.partition(":")
            text.append(label + sep, style="bold cyan" if sep else "")
            text.append(value)
        self.console.print(text)

    def status(self, message: str) -> None:
        if self.styled:
            self.console.print(Text(message.translate(_CONTROLS), style="green"))
        else:
            print(message)

    def prompt(self) -> str:
        if not self.styled:
            return input("\nyou > ")
        self.console.print(Text("\nyou > ", style="bold cyan"), end="", soft_wrap=True)
        return input()

    def reply(self, engine: GPUEngine, prompt: str) -> None:
        if not self.styled:
            print("llm > ", end="", flush=True)
            streamed = False

            def raw(chunk: str) -> bool:
                nonlocal streamed
                streamed |= bool(chunk)
                print(chunk.translate(_CONTROLS), end="", flush=True)
                return False

            answer = engine.ask(prompt, raw)
            if not streamed:
                print((answer or "[No text generated.]").translate(_CONTROLS), end="")
            print()
            return

        chunks: list[str] = []
        last_refresh = float("-inf")

        def render(text: str) -> Table:
            # Keep the prompt and Markdown in the same live renderable.
            row = Table.grid(padding=0, expand=True)
            row.add_column(width=6, no_wrap=True)
            row.add_column(ratio=1)
            row.add_row(Text("llm > ", style="bold green"), Markdown(
                text.translate(_CONTROLS), code_theme="monokai", hyperlinks=False,
            ))
            return row

        # Repaint at most ten times per second. Keep the final answer in scrollback.
        with Live(render(""), console=self.console, auto_refresh=False,
                  redirect_stdout=False, redirect_stderr=False) as live:
            def stream(chunk: str) -> bool:
                nonlocal last_refresh
                chunks.append(chunk)
                now = time.monotonic()
                if now - last_refresh >= 0.1:
                    live.update(render("".join(chunks)), refresh=True)
                    last_refresh = now
                return False

            answer = ""
            try:
                answer = engine.ask(prompt, stream)
            finally:
                # Live renders this once on exit, including after a generation error.
                live.update(render(answer or "".join(chunks) or "[No text generated.]"))
