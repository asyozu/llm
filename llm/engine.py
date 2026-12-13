"""One GPU generation per user message. Output is always inert text."""
from __future__ import annotations

import re
import time
from typing import Callable

from .models import CACHE_DIR, CACHE_MODE, PROMPT_LIMIT, Model

SYSTEM_PROMPT = (
    "You are a local text assistant. Answer in the user's language. "
    "Be accurate, direct, and clear. If you are uncertain or lack information, "
    "say so instead of inventing facts. For code, preserve the requested language "
    "and behavior, explain the bug briefly, and provide corrected code. "
    "Never claim to have run code, accessed files, or verified external information."
)


class EngineError(RuntimeError):
    pass


class DeviceLostError(EngineError):
    pass


class GPUEngine:
    MAX_HISTORY_TURNS = 10

    def __init__(self, model: Model, openvino_version: str):
        self.model = model
        version = re.sub(r"[^a-zA-Z0-9._-]+", "_", openvino_version).strip("._") or "unknown"
        self.cache_path = CACHE_DIR / f"ov-{version}" / model.cache_key
        self.pipe = self.config = self.tokenizer = self.history_type = None
        self.turns: list[tuple[str, str]] = []
        self.load_seconds = 0.0

    def load(self) -> None:
        self.load_seconds = 0.0
        if self.model.missing_files():
            raise EngineError(f"Model missing or incomplete. Run: llm --pull {self.model.alias}")
        try:
            import openvino_genai as genai

            self.cache_path.mkdir(parents=True, exist_ok=True)
            cache_ready = any(path.is_file() for path in self.cache_path.rglob("*"))
            print(f"Loading {self.model.name} on GPU...", flush=True)
            if cache_ready:
                print("Compiled GPU cache files found; loading model.", flush=True)
            else:
                print("No compiled cache found. Starting first compile on GPU.", flush=True)
            started = time.perf_counter()
            self.pipe = genai.LLMPipeline(
                str(self.model.path), "GPU", CACHE_DIR=str(self.cache_path), CACHE_MODE=CACHE_MODE,
            )
            # Preserve model-specific EOS and stop tokens from the exported config.
            self.config = self.pipe.get_generation_config()
            self.config.max_new_tokens = self.model.max_new_tokens
            self.config.do_sample = False
            self.config.num_beams = 1
            self.config.repetition_penalty = 1.0
            self.tokenizer = self.pipe.get_tokenizer()
            self.history_type = genai.ChatHistory
            self.reset()
            self.load_seconds = time.perf_counter() - started
            print(f"Model ready in {self.load_seconds:.1f}s.", flush=True)
        except Exception as exc:
            self.close()
            raise EngineError(f"GPU initialization failed: {exc}") from exc

    def reset(self) -> None:
        self.turns.clear()

    def _fit_context(self, prompt: str):
        turns = self.turns[-(self.MAX_HISTORY_TURNS - 1):]
        while True:
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for question, answer in turns:
                messages.extend([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ])
            messages.append({"role": "user", "content": prompt})
            formatted = self.tokenizer.apply_chat_template(messages, True)
            count = self.tokenizer.encode(formatted, add_special_tokens=False).input_ids.shape[-1]
            if count <= PROMPT_LIMIT:
                return turns, messages
            if not turns:
                raise EngineError(f"Input exceeds the {PROMPT_LIMIT}-token prompt limit ({count} tokens). Shorten the question or code.")
            turns = turns[1:]

    def ask(self, prompt: str, streamer: Callable[[str], bool] | None = None) -> str:
        if self.pipe is None:
            raise EngineError("Engine is not loaded.")
        if not prompt.strip():
            raise EngineError("Input is empty.")

        chunks = []
        cancelled = False

        def stream(chunk: str) -> bool:
            nonlocal cancelled
            chunks.append(chunk)
            cancelled = bool(streamer(chunk))
            return cancelled

        try:
            turns, messages = self._fit_context(prompt)
            history = self.history_type()
            history.set_messages(messages)
            output = self.pipe.generate(history, self.config, streamer=stream if streamer else None)
            if isinstance(output, str):
                text = output
            else:
                texts = getattr(output, "texts", None)
                if texts is not None:
                    text = str(texts[0]) if len(texts) else ""
                else:
                    text = "" if output is None else str(output)
            text = text.strip() or "".join(chunks).strip()
            if text and not cancelled:
                self.turns = turns + [(prompt, text)]
            return text
        except EngineError:
            raise
        except Exception as exc:
            message = str(exc)
            if "device_lost" in message.lower() or "device hung" in message.lower():
                raise DeviceLostError(f"Intel GPU driver reset: {message}") from exc
            raise EngineError(f"Generation failed: {message}") from exc

    def close(self) -> None:
        self.reset()
        self.pipe = self.config = self.tokenizer = self.history_type = None
