import contextlib
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from llm import cli
from llm.cleanup import CleanupError, plan_cleanup, remove_targets
from llm.engine import DeviceLostError, EngineError, GPUEngine, SYSTEM_PROMPT
from llm.hardware import MachineInfo, format_machine_info
from llm.models import CACHE_MODE, DEFAULT, MODELS, REQUIRED_FILES, Model, ModelError, prepare, resolve


class FakeHistory:
    def set_messages(self, messages):
        self.messages = messages


class FakeTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt):
        return "\n".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=SimpleNamespace(shape=(1, len(text))))


class FakePipeline:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.calls = []
        self.config = SimpleNamespace(eos_token_id=123, stop_token_ids={123})
        self.answer = "Hello\n    world"
        self.error = None
        self.tokenizer = FakeTokenizer()

    def get_generation_config(self):
        return self.config

    def get_tokenizer(self):
        return self.tokenizer

    def generate(self, history, config, streamer=None):
        self.calls.append(history.messages.copy())
        if self.error:
            raise self.error
        if streamer:
            for chunk in (self.answer[:5], self.answer[5:]):
                if streamer(chunk):
                    break
        return SimpleNamespace(texts=[self.answer])


class EngineTests(unittest.TestCase):
    def setUp(self):
        profile = resolve()
        self.engine = GPUEngine(profile, "test")
        self.engine.pipe = FakePipeline()
        self.engine.config = self.engine.pipe.config
        self.engine.tokenizer = self.engine.pipe.tokenizer
        self.engine.history_type = FakeHistory

    def test_one_generation_and_real_streaming(self):
        chunks = []
        self.assertEqual(self.engine.ask("Hello", lambda s: chunks.append(s) or False), "Hello\n    world")
        self.assertEqual("".join(chunks), "Hello\n    world")
        self.assertEqual(len(self.engine.pipe.calls), 1)
        self.assertEqual(self.engine.pipe.calls[0], [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Hello"},
        ])

    def test_output_is_inert_even_if_it_looks_like_a_command(self):
        self.engine.pipe.answer = '<tool_call>{"name":"run_powershell","arguments":{"command":"example"}}</tool_call>'
        self.assertEqual(self.engine.ask("Return example text"), self.engine.pipe.answer)
        self.assertEqual(len(self.engine.pipe.calls), 1)
        self.assertEqual(self.engine.turns[0][1], self.engine.pipe.answer)

    def test_history_and_reset(self):
        self.engine.ask("My name is A")
        self.engine.ask("What is my name?")
        self.assertEqual([m["role"] for m in self.engine.pipe.calls[-1]], ["system", "user", "assistant", "user"])
        self.engine.reset()
        self.engine.ask("New question")
        self.assertEqual(len(self.engine.pipe.calls[-1]), 2)

    def test_history_pruning_preserves_current_prompt(self):
        self.engine.turns = [("x" * 3800, "y" * 300)]
        prompt = "Fix this:\n    x = 1\n    return x"
        self.engine.ask(prompt)
        self.assertEqual(len(self.engine.pipe.calls[-1]), 2)
        self.assertEqual(self.engine.pipe.calls[-1][-1]["content"], prompt)

    def test_history_turn_limit(self):
        for i in range(12):
            self.engine.ask(str(i))
        self.assertEqual(len(self.engine.turns), 10)
        self.assertEqual(len(self.engine.pipe.calls[-1]), 20)
        self.assertEqual(self.engine.turns[0][0], "2")

    def test_oversize_is_not_truncated_or_generated(self):
        self.engine.ask("A")
        prior = self.engine.turns.copy()
        with self.assertRaisesRegex(EngineError, "prompt limit"):
            self.engine.ask("x" * 4096)
        self.assertEqual(self.engine.turns, prior)
        self.assertEqual(len(self.engine.pipe.calls), 1)

    def test_failed_request_does_not_pollute_history(self):
        self.engine.ask("A")
        prior = self.engine.turns.copy()
        self.engine.pipe.error = RuntimeError("device lost example")
        with self.assertRaises(EngineError):
            self.engine.ask("B")
        self.assertEqual(self.engine.turns, prior)
        self.engine.pipe.error = RuntimeError("DEVICE_LOST")
        with self.assertRaises(DeviceLostError):
            self.engine.ask("C")

    def test_cancelled_request_does_not_pollute_history(self):
        self.engine.ask("A")
        self.engine.ask("B", lambda _: True)
        self.assertEqual(len(self.engine.turns), 1)

    def test_gpu_load_preserves_model_stop_config(self):
        backend = SimpleNamespace(LLMPipeline=FakePipeline, ChatHistory=FakeHistory)
        with TemporaryDirectory() as cache, patch.dict(sys.modules, {"openvino_genai": backend}), patch.object(self.engine, "cache_path", Path(cache)), patch.object(Model, "missing_files", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
            self.engine.load()
        self.assertEqual(self.engine.pipe.args[1], "GPU")
        self.assertFalse(self.engine.config.do_sample)
        self.assertEqual(self.engine.config.max_new_tokens, 1024)
        self.assertEqual(self.engine.config.eos_token_id, 123)
        self.assertEqual(self.engine.config.stop_token_ids, {123})
        self.engine.close()
        self.assertIsNone(self.engine.pipe)

    def test_load_reports_cache_status_and_elapsed_time(self):
        backend = SimpleNamespace(LLMPipeline=FakePipeline, ChatHistory=FakeHistory)
        with TemporaryDirectory() as cache, patch.dict(sys.modules, {"openvino_genai": backend}), patch.object(self.engine, "cache_path", Path(cache)), patch.object(Model, "missing_files", return_value=[]):
            for cached in (False, True):
                with self.subTest(cached=cached):
                    if cached:
                        (Path(cache) / "compiled.blob").touch()
                    with patch("llm.engine.time.perf_counter", side_effect=[10.0, 11.25]), contextlib.redirect_stdout(io.StringIO()) as output:
                        self.engine.load()
                    self.assertIn("Compiled GPU cache files found" if cached else "No compiled cache found", output.getvalue())
                    self.assertIn("Model ready in 1.2s.", output.getvalue())
                    self.assertEqual(self.engine.load_seconds, 1.25)
                    self.assertEqual(self.engine.pipe.kwargs["CACHE_DIR"], cache)
                    self.assertEqual(self.engine.pipe.args[1], "GPU")


class HardwareTests(unittest.TestCase):
    def test_machine_info_preserves_old_fields(self):
        info = MachineInfo("UX3405CA", "Intel Core Ultra 5 225H", 15.5, 26100, "Intel Arc 130T", "test", "Intel NPU", "test-driver")
        output = format_machine_info(info)
        for line in ("Laptop  : UX3405CA", "CPU     : Intel Core Ultra 5 225H", "RAM     : 15.5 GiB", "Windows : build 26100", "GPU     : Intel Arc 130T", "NPU     : Intel NPU", "Driver  : test-driver", "OpenVINO: test", "Target  : Intel Arc GPU (OpenVINO)"):
            self.assertIn(line, output)
        self.assertIn("NPU     : Not detected", format_machine_info(MachineInfo("Laptop", "CPU", 16, 26100, "GPU", "test")))


class CLITests(unittest.TestCase):
    def test_multiline_input_preserves_code_and_command_words(self):
        mock_engine = Mock()
        mock_engine.ask.return_value = "answer"
        with patch("llm.hardware.verify_machine", return_value=SimpleNamespace(openvino_version="test")), patch("llm.hardware.format_machine_info", return_value="fake hardware"), patch("llm.engine.GPUEngine", return_value=mock_engine), patch("llm.cli.prepare"), patch("builtins.input", side_effect=["/paste", "Fix this:", "def f():", "    return 1", "/end", "info", "/reset", "/exit"]), contextlib.redirect_stdout(io.StringIO()):
            cli._chat(None)
        self.assertEqual(mock_engine.ask.call_args_list[0].args[0], "Fix this:\ndef f():\n    return 1")
        self.assertEqual(mock_engine.ask.call_args_list[1].args[0], "info")
        mock_engine.reset.assert_called_once()
        mock_engine.close.assert_called_once()

    def test_cleanup_confirmation(self):
        target = (Path("model"), Path("."))
        with patch("llm.cli.plan_cleanup", return_value=[target]), patch("llm.cli.remove_targets", return_value=1) as remove, patch("builtins.input", return_value="n"), contextlib.redirect_stdout(io.StringIO()):
            cli._cleanup(DEFAULT, True, False)
            remove.assert_not_called()
            cli._cleanup(DEFAULT, True, True)
            remove.assert_called_once_with([target])

    def test_only_two_existing_model_aliases(self):
        self.assertEqual(set(MODELS), {"qwen25-1.5b", "qwen25-0.5b"})
        self.assertEqual(resolve().alias, DEFAULT)
        self.assertEqual(resolve().directory, "qwen25-1.5b-sym-int4-g128")
        self.assertEqual(resolve("qwen25-0.5b").directory, "qwen25-coder-0.5b-ov-int4")
        self.assertEqual(resolve().cache_key, "qwen25-1.5b-p4096-r512-optimize_speed")
        with self.assertRaises(ModelError):
            resolve("unknown")


class StorageTests(unittest.TestCase):
    def test_model_download_and_reuse(self):
        with TemporaryDirectory() as tmp, patch("llm.models.MODELS_DIR", Path(tmp) / "models"), patch("llm.models.HOME", Path(tmp)), contextlib.redirect_stdout(io.StringIO()):
            model = resolve()

            def download(**kwargs):
                self.assertEqual(kwargs["repo_id"], "OpenVINO/Qwen2.5-1.5B-Instruct-int4-ov")
                for name in REQUIRED_FILES:
                    (Path(kwargs["local_dir"]) / name).touch()

            hub = SimpleNamespace(snapshot_download=Mock(side_effect=download))
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                self.assertEqual(prepare(model), model.path)
                self.assertEqual(prepare(model), model.path)
                hub.snapshot_download.assert_called_once()

    def test_cleanup_preserves_other_model_and_handles_legacy_cache(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            models, caches = root / "models", root / "cache"
            model, other = resolve(), resolve("qwen25-0.5b")
            target = models / model.directory
            keep = models / other.directory
            cache = caches / "ov-test" / model.cache_key
            legacy = caches / "ov-test" / "driver-test" / model.cache_key
            other_cache = caches / "ov-test" / other.cache_key
            for folder in [target, keep, cache, legacy, other_cache]:
                folder.mkdir(parents=True)
                (folder / "file.bin").touch()
            with patch("llm.cleanup.MODELS_DIR", models), patch("llm.cleanup.CACHE_DIR", caches):
                self.assertEqual(remove_targets(plan_cleanup(model, False)), 2)
                self.assertTrue(target.exists())
                self.assertEqual(remove_targets(plan_cleanup(model, True)), 1)
                self.assertFalse(target.exists())
                self.assertTrue(keep.exists())
                self.assertTrue(other_cache.exists())

    def test_cleanup_rejects_linked_model(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "models"
            models.mkdir()
            outside = root / "outside"
            outside.mkdir()
            try:
                (models / resolve().directory).symlink_to(outside, target_is_directory=True)
            except OSError:
                self.skipTest("Symlink creation not available")
            with patch("llm.cleanup.MODELS_DIR", models), patch("llm.cleanup.CACHE_DIR", root / "cache"):
                with self.assertRaises(CleanupError):
                    plan_cleanup(resolve(), True)
            self.assertTrue(outside.exists())


if __name__ == "__main__":
    unittest.main()
