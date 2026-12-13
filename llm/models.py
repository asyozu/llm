"""Fixed model catalog and local storage."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else None
HOME = Path(os.environ.get("LLM_HOME", "").strip() or (
    Path(_base or os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "llm"
)).expanduser().resolve()
MODELS_DIR = HOME / "models"
CACHE_DIR = HOME / "cache"
PROMPT_LIMIT = 4096
CACHE_MODE = "OPTIMIZE_SPEED"
REQUIRED_FILES = (
    "openvino_model.xml", "openvino_model.bin", "openvino_tokenizer.xml",
    "openvino_detokenizer.xml", "config.json", "tokenizer_config.json",
)


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class Model:
    alias: str
    name: str
    directory: str
    max_new_tokens: int

    @property
    def repo(self) -> str:
        return f"OpenVINO/{self.name}-int4-ov"

    @property
    def path(self) -> Path:
        root = MODELS_DIR.resolve()
        path = (root / self.directory).resolve()
        if root not in path.parents:
            raise ModelError(f"Unsafe model directory: {path}")
        return path

    @property
    def cache_key(self) -> str:
        # Keep the existing compiled cache directory layout.
        return f"{self.alias}-p{PROMPT_LIMIT}-r512-{CACHE_MODE.lower()}"

    def missing_files(self) -> list[str]:
        return [name for name in REQUIRED_FILES if not (self.path / name).is_file()]

    def is_installed(self) -> bool:
        return not self.missing_files()


DEFAULT = "qwen25-1.5b"
MODELS = {model.alias: model for model in (
    Model(DEFAULT, "Qwen2.5-1.5B-Instruct", "qwen25-1.5b-sym-int4-g128", 1024),
    Model("qwen25-0.5b", "Qwen2.5-Coder-0.5B-Instruct", "qwen25-coder-0.5b-ov-int4", 512),
)}


def resolve(alias: str | None = None) -> Model:
    try:
        return MODELS[alias or DEFAULT]
    except KeyError:
        raise ModelError(f"Unknown model {alias!r}. Available: {', '.join(MODELS)}") from None


def prepare(model: Model) -> Path:
    if model.is_installed():
        return model.path

    # Keep interrupted downloads in place so the Hub can resume them.
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    try:
        from huggingface_hub import snapshot_download
        model.path.mkdir(parents=True, exist_ok=True)
        token = os.environ.get("HF_TOKEN", "").strip()
        token_file = HOME / "hf-token.txt"
        if not token and token_file.is_file():
            token = token_file.read_text(encoding="utf-8-sig").strip()
        try:
            workers = max(1, min(8, int(os.environ.get("UX3405CA_HF_WORKERS", "1"))))
        except ValueError:
            workers = 1
        for attempt in range(1, 6):
            try:
                print(f"Downloading {model.repo} ({attempt}/5)...", flush=True)
                snapshot_download(
                    repo_id=model.repo, local_dir=str(model.path),
                    allow_patterns=["*.bin", "*.json", "*.jinja", "*.model", "*.tiktoken", "*.txt", "*.xml"],
                    max_workers=workers, token=token or None,
                )
                break
            except Exception as exc:
                if attempt == 5:
                    raise
                print(f"Download interrupted; retrying: {exc}")
    except Exception as exc:
        raise ModelError(f"Model download failed: {exc}") from exc
    missing = model.missing_files()
    if missing:
        raise ModelError("Incomplete model download: " + ", ".join(missing))
    return model.path
