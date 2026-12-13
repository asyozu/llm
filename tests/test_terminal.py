import contextlib
import io
import re
import unittest
from unittest.mock import Mock, patch

from rich.console import Console

from llm.engine import EngineError
from llm.terminal import Terminal


class TerminalTests(unittest.TestCase):
    def make_terminal(self, *, no_color=False, height=24, force_terminal=True):
        output = io.StringIO()
        console = Console(file=output, force_terminal=force_terminal,
                          force_interactive=force_terminal, color_system="standard",
                          no_color=no_color, width=72, height=height)
        return Terminal(console), output

    def engine(self, *chunks, answer=None, error=None):
        engine = Mock()

        def ask(prompt, stream):
            for chunk in chunks:
                self.assertFalse(stream(chunk))
            if error:
                raise error
            return "".join(chunks) if answer is None else answer

        engine.ask.side_effect = ask
        return engine

    def test_streaming_markdown_bold_code_and_lists(self):
        terminal, output = self.make_terminal()
        engine = self.engine("Use **pri", "nt** in Python.\n\n```python\n",
                             'print("Hello, World!")\n```\n\n- First\n- Second')
        with patch("llm.terminal.time.monotonic", return_value=1.0):
            terminal.reply(engine, "example")
        rendered = output.getvalue()
        self.assertIn("\x1b[1;32mllm >", rendered)
        self.assertIn("\x1b[1mprint\x1b[0m", rendered)
        self.assertIn("Hello, World!", rendered)
        self.assertIn("First", rendered)
        self.assertIn("Second", rendered)
        self.assertNotIn("```", rendered)
        # A half-written Markdown delimiter may appear until its closing token arrives.
        final = rendered.rsplit("\r\x1b[2K", 1)[-1]
        self.assertNotIn("**", final)
        engine.ask.assert_called_once()
        self.assertEqual(engine.ask.call_args.args[0], "example")

    def test_reply_starts_on_same_line_as_prompt(self):
        terminal, output = self.make_terminal()
        terminal.reply(self.engine("Hello! ", "**Nice** to meet you."), "hi")
        visible = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output.getvalue())
        final = visible.rsplit("\r", 1)[-1]
        self.assertTrue(final.startswith("llm > Hello! Nice to meet you."), repr(final))
        self.assertNotIn("llm > \nHello", visible)
        self.assertIn("\x1b[1mNice\x1b[0m", output.getvalue())

    def test_inline_reply_preserves_multiline_layout(self):
        terminal, output = self.make_terminal()
        terminal.reply(self.engine("Here is code:\n\n```python\n    print(1)\n```\n\nDone."), "code")
        visible = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", output.getvalue())
        # Rich may repaint the same rows; inspect the final complete render.
        final = visible[visible.rfind("llm > Here is code:"):]
        self.assertTrue(final.startswith("llm > Here is code:"))
        self.assertIn("\n           print(1)", final)
        self.assertIn("\n      Done.", final)

    def test_full_answer_after_short_live_view(self):
        terminal, output = self.make_terminal(height=5)
        engine = self.engine("Starting...", answer="\n\n".join(f"Paragraph {i:02}" for i in range(30)))
        terminal.reply(engine, "long answer")
        rendered = output.getvalue()
        for i in range(30):
            self.assertIn(f"Paragraph {i:02}", rendered)
        self.assertEqual(rendered.count("Paragraph 29"), 1)

    def test_raw_stream_when_redirected_or_no_color(self):
        for no_color, force_terminal in [(True, True), (False, False)]:
            with self.subTest(no_color=no_color, force_terminal=force_terminal):
                terminal, _ = self.make_terminal(no_color=no_color, force_terminal=force_terminal)
                self.assertFalse(terminal.styled)
                engine = self.engine("**hello**\n", "```python\n    x = 1\n```")
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    terminal.reply(engine, "example")
                self.assertEqual(output.getvalue(), "llm > **hello**\n```python\n    x = 1\n```\n")

    def test_non_streaming_and_empty_answers(self):
        terminal, _ = self.make_terminal(no_color=True)
        for answer, expected in [("plain", "plain"), ("", "[No text generated.]")]:
            with self.subTest(answer=answer), contextlib.redirect_stdout(io.StringIO()) as output:
                terminal.reply(self.engine(answer=answer), "example")
                self.assertEqual(output.getvalue(), f"llm > {expected}\n")

    def test_untrusted_controls_removed_and_unknown_code_language(self):
        terminal, output = self.make_terminal()
        engine = self.engine("\x1b[2J\x9b2J\x07\n\n```unknown_language_foo\n    x = 1")
        terminal.reply(engine, "example")
        rendered = output.getvalue()
        self.assertNotIn("\x1b[2J", rendered)
        self.assertNotIn("\x9b", rendered)
        self.assertNotIn("\x07", rendered)
        self.assertIn("x = 1", rendered)
        plain, _ = self.make_terminal(no_color=True)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            plain.reply(engine, "example")
        self.assertNotIn("\x1b", output.getvalue())
        self.assertNotIn("\x9b", output.getvalue())
        self.assertIn("    x = 1", output.getvalue())

    def test_partial_answer_and_cursor_restored_on_error(self):
        terminal, output = self.make_terminal()
        with self.assertRaisesRegex(EngineError, "failure"):
            terminal.reply(self.engine("Partial **answer**", error=EngineError("failure")), "example")
        rendered = output.getvalue()
        self.assertIn("Partial", rendered)
        self.assertIn("\x1b[?25h", rendered)

    def test_hardware_labels_and_input_are_styled(self):
        terminal, output = self.make_terminal()
        terminal.info("Laptop  : UX3405CA\nGPU     : Intel Arc 130T")
        terminal.status("Chat ready.")
        with patch("builtins.input", return_value="hello"):
            self.assertEqual(terminal.prompt(), "hello")
        rendered = output.getvalue()
        self.assertIn("\x1b[1;36mLaptop  :", rendered)
        self.assertIn("Intel Arc 130T", rendered)
        self.assertIn("\x1b[32mChat ready.", rendered)
        self.assertIn("you >", rendered)


if __name__ == "__main__":
    unittest.main()
