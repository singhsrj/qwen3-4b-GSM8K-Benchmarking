# Qwen3-4B on GSM8K

A local Python benchmark for measuring how Qwen3-4B’s thinking mode affects math accuracy, response time and GPU memory. Ollama runs the model on your machine. Each question is asked twice, and the runner saves both responses so you can inspect exactly how each one was scored.

**Five-question pilot on an RTX 4050 laptop:** Both modes answered all five correctly in the final run and averaged about 20 seconds per response. The difference was when the answer started appearing. The first visible text arrived after **0.13 seconds** with thinking off and **16.88 seconds** with thinking on.

## Quick start

Install [Ollama](https://ollama.com/download) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Open a terminal in the directory containing `benchmark.py`.

| Platform | Start Ollama | Optional GPU monitoring |
|---|---|---|
| Windows | Launch the Ollama app, then open PowerShell. | On NVIDIA systems, run `uv pip install nvidia-ml-py` after creating the environment. |
| macOS | Open Ollama from Applications, then open Terminal. | NVIDIA memory readings are unavailable on Apple silicon. |
| Linux | Start the Ollama service, or run `ollama serve` in a separate terminal. | On NVIDIA systems, verify the driver with `nvidia-smi` and install `nvidia-ml-py` in the environment. |

The same commands work across all three platforms. The first run downloads the model and the public GSM8K dataset.

```sh
ollama pull qwen3:4b
uv venv --python 3.11
uv pip install datasets
uv run --no-sync python benchmark.py --limit 5
```

To extend the run, change `--limit 5` to `--limit 100`. The runner reuses completed question-and-mode pairs. If you interrupt a request, rerunning the command repeats only unfinished work. **Choose a fresh output directory when changing decoding settings or the parser** so cached scores belong to the intended experiment.

## How the benchmark works

1. Shuffle the GSM8K test split with seed 42 and select the first N questions. Both modes receive identical questions and the same zero-shot prompt.
2. Warm up the model. Send one streaming request at a time to the local Ollama server. Alternate which mode goes first on each question.
3. Extract the final marked number from the visible answer and compare it with the reference value. An unparsed answer counts as a miss. The solver never receives the reference.
4. Save each response and its metrics. Record truncations separately so a token-limit failure can be distinguished from a wrong number.

## Pilot results

Measured on Windows 11 with an **RTX 4050 Laptop GPU, 6 GB VRAM and 16 GB system RAM**. All rows use the same five development questions. Each score is the number correct out of five.

| Experiment | Generation cap | Thinking off | Thinking on | Truncations (off / on) |
|---|---:|---:|---:|---:|
| Greedy decoding | 2,048 | 4/5 | 4/5 | 1 / 1 |
| Mode-specific sampling | 2,048 | 4/5 | 4/5 | 1 / 1 |
| Sampling + repetition penalty | 2,048 | 3/5 | 4/5 | 2 / 1 |
| Sampling, longer generation | 4,096 | 5/5 | 4/5 | 0 / 0 |
| Same settings, newline-aware parser | 4,096 | 5/5 | 5/5 | 0 / 0 |

The baseline used temperature 0, which selects the highest-probability next token. We then tried Qwen’s recommended sampling settings: temperature **0.6** and top-p **0.95** with thinking on, and **0.7** and **0.8** with thinking off. Both used top-k 20 and min-p 0. Adding a repetition penalty of 1.1 over the previous 128 tokens increased average response length in both modes on this sample. We removed those overrides and raised the generation cap to 4,096. The context window stayed at 8,192 tokens. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)

### Where the fifth point went

One question asked how many of Tim’s shoeboxes remained. The model calculated four blue boxes and six red boxes. At 2,048 tokens, it ran out of space while considering how to present the result. Given the larger budget, the thinking-enabled run finished in 2,439 tokens with this ending:

```text
####
10
```

The scorer expected `#### 10` on one line. Accepting whitespace between the marker and the final number recovered the point. This example motivated saving raw answers alongside predictions.

### Final run on the laptop

| Metric | Thinking off | Thinking on |
|---|---:|---:|
| Mean time to first visible answer text | 0.13 s | 16.88 s |
| Mean time to complete response | 20.07 s | 19.81 s |
| Mean generated tokens | 1,172 | 1,162 |
| Mean generation speed | 59.79 tokens/s | 59.78 tokens/s |
| Peak observed GPU memory | 4,267 MiB | 4,267 MiB |

GPU memory covers all device allocations. The five questions guided configuration and parser changes, so these figures describe the pilot. A larger evaluation should report previously unseen questions separately. The mode comparison also includes the sampling settings used for each mode.

## Inspect a run

| File in the run directory | Contents |
|---|---|
| `predictions-5.csv` | Questions, visible answers, extracted numbers, reference numbers, correctness and timings |
| `metrics-5.csv` | Accuracy, unparsed responses, truncations and aggregate performance per mode |
| `<question-id>-True.json` / `<question-id>-False.json` | Individual checkpoints used for resume and rescoring |
| `config.json` | Base request settings and model metadata. In the pilot script, per-mode overrides were applied when sending each request. |

The CSV suffix follows the requested question count. For the dataset and full setup walkthrough, see [GSM8K](https://huggingface.co/datasets/openai/gsm8k) and the [experiment guide](qwen3-gsm8k-guide.md).

## Planned experiment: a 1B answer extractor

For responses the numeric parser cannot read, we plan to test a local model of roughly one billion parameters. Its task is to extract an explicitly stated final answer from the visible response, with the reference answer withheld. It should abstain when a response is truncated mid-calculation or leaves multiple answers unresolved. We’ll measure recovered answers, incorrect extractions and added latency against manually labeled examples. All pilot scores above used rule-based extraction.
