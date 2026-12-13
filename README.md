# llm

Minimal local LLM chat for ASUS Zenbook 14 OLED UX3405CA-ST628W. Runs on the Intel Arc 130T integrated GPU using OpenVINO GenAI. Ask questions, paste code, and get streamed text replies. No autonomous actions or external information during inference.

## Requirements

- Core Ultra 5 225H, Intel Arc 130T, at least 15 GiB detected RAM
- Windows 11 24H2 or later, Intel Graphics driver
- Python 3.13.15 or later, below 3.15
- Internet for installation and initial model download

## Install and run

```bat
py -m pip install --upgrade .
llm
```

The first launch downloads the model and compiles it on the GPU. Later launches reuse local model files and compiled caches. Startup displays detected hardware, whether compiled GPU cache files are present, and the measured model initialization time. The NPU is reported for information only. Cache-file presence does not guarantee a cache hit. Existing model and cache directory names from the minimal version are unchanged.

## Models

| Alias | Model | Use |
| --- | --- | --- |
| `qwen25-1.5b` (default) | Qwen2.5-1.5B-Instruct INT4 | General questions and short code |
| `qwen25-0.5b` | Qwen2.5-Coder-0.5B-Instruct INT4 | Small code snippets |

```bat
llm --list
llm --model qwen25-0.5b
llm --info
```

Both models are small and may produce incorrect or incomplete answers. Greedy decoding makes generation more consistent, not necessarily more accurate. Verify important answers and test generated code yourself.

## Chat

Interactive terminals render streamed Markdown with bold text, headings, lists, tables and syntax-highlighted code blocks. User and assistant labels are colored. The complete reply stays in terminal scrollback. Use Windows Terminal for the best display. Redirected output, dumb terminals, or `NO_COLOR=1` use plain streamed text instead. Formatting is display-only and does not change prompts, context, generation settings, or GPU caches.

Enter a question directly, or use `/paste` for multiline input:

```text
/paste
Fix this Python function:
def add(a, b):
    return a - b
/end
```

`/reset` clears context; `/exit` quits. `/info` and `/models` show local information. The runner keeps up to ten turns, drops old turns to fit a 4096-token input budget, and rejects oversized input without truncation. Responses are limited to 1024 new tokens (512 for the 0.5B model).

## Local files

```bat
llm --pull qwen25-1.5b
llm --clear-cache qwen25-1.5b
llm --remove qwen25-1.5b
```

These commands are run explicitly by the user. Files are stored under `%LOCALAPPDATA%\llm` (or `LLM_HOME`). Models are downloaded from OpenVINO's Hugging Face repositories.

## Tests

```bat
py -m unittest discover -s tests -v
```

Tests use a fake inference backend. Actual quality, latency, memory usage, and GPU compatibility require testing on the laptop.
