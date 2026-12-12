# Benchmarking Qwen3-4B locally on GSM8K

We ran Qwen3-4B on the same five math problems with thinking enabled and disabled. One shoebox problem exposed two different ways to lose a point. At a 2,048-token generation limit, the model ran out of tokens. With 4,096 available, it finished with the correct answer, but our scorer missed it because of a line break.

## 1. Set up the local benchmark

Our measured runs used Windows 11, PowerShell, an HP Victus with an RTX 4050 Laptop GPU (6 GB VRAM) and 16 GB system RAM. The macOS and Linux instructions reproduce the software setup. All reported timings come from the Windows laptop.

Start with the [original benchmark.py](https://chatgpt.com/library?file_id=libfile_fde3_f-8f5965283ebc8191b796425a4ccc5f18_f8025153973081919211d44fab13368a&account_id=personal). Save it in the project folder created below. That version runs the greedy baseline. The later settings are documented in sections 3 and 4.

### Windows · PowerShell

Install and launch [Ollama for Windows](https://ollama.com/download/windows). If you need uv, install it with the first command and reopen PowerShell. Our project lived at `E:\LLM Benchmarking\slm-benchmark`. Any writable folder works.

```powershell
winget install --id astral-sh.uv -e
```

```powershell
New-Item -ItemType Directory -Force slm-benchmark
Set-Location slm-benchmark
uv venv --python 3.11
uv pip install datasets nvidia-ml-py
.\.venv\Scripts\python.exe benchmark.py --help
```

### macOS · Terminal

Install [Ollama for macOS](https://ollama.com/download/mac), move the app to Applications and open it. Apple silicon supports GPU inference. Intel Macs use CPU inference. Install uv if needed, then reopen Terminal.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
mkdir -p slm-benchmark
cd slm-benchmark
uv venv --python 3.11
uv pip install datasets
.venv/bin/python benchmark.py --help
```

The script treats NVIDIA monitoring as optional. Its GPU memory column will be blank on a Mac. [Ollama macOS requirements](https://docs.ollama.com/macos)

### Linux · Terminal

Install Ollama and uv. Open a new shell after installation so the uv executable is on your path.

```bash
curl -fsSL https://ollama.com/install.sh | sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
mkdir -p slm-benchmark
cd slm-benchmark
uv venv --python 3.11
uv pip install datasets
.venv/bin/python benchmark.py --help
```

For an NVIDIA system, verify the driver with `nvidia-smi` and install `uv pip install nvidia-ml-py` for memory measurements. If Ollama is installed but the service is stopped, run `ollama serve` in another terminal. [Linux install guide](https://docs.ollama.com/linux) · [uv installation](https://docs.astral.sh/uv/getting-started/installation/)

### Run on any platform

1. Run `ollama pull qwen3:4b`, then `ollama list` to verify the local model.
2. From the project directory, run `uv run --no-sync python benchmark.py --limit 5`. The Python script downloads the public GSM8K dataset on first use and sends questions to Ollama at `127.0.0.1:11434`. Run `ollama ps` during inference to inspect device placement.
3. Open the generated `predictions-5.csv` for individual responses and `metrics-5.csv` for mode averages. A JSON checkpoint stores each completed question and mode. Repeating the command reuses completed checkpoints.
4. To extend a configuration to 100 questions, use `uv run --no-sync python benchmark.py --limit 100`. Give each new experiment its own output directory. The original checkpoint key includes model and dataset identifiers but omits decoding settings and parser version.

## 2. How we measured

We shuffled the 1,319 GSM8K test indices with seed 42 and took the first five. We used zero-shot prompting, a warm-up request and the same five questions in both modes. The script alternated which mode went first. It supplied the question and an instruction to finish with `####` followed by a number. The reference answer was used only for scoring. [GSM8K dataset](https://huggingface.co/datasets/openai/gsm8k)

Accuracy counted exact numeric matches across all five questions, including unparsed responses in the denominator. We logged elapsed seconds, generated tokens, decoding throughput, time to first streamed output, time to first visible answer text and whether generation hit its cap. Thinking output contributes to the generation budget. The script counted thinking **characters** separately. NVIDIA memory measurements covered the whole GPU.

## 3. What changed, in order

| Run | Decoding and scoring | Accuracy OFF / ON | Truncated OFF / ON | Mean generated tokens OFF / ON | Mean seconds OFF / ON |
|---|---|---|---|---|---|
| A | Greedy, 2,048-token cap | 4/5 · 4/5 | 1 · 1 | 1,174 · 1,108 | 20.14 · 19.03 |
| B | Mode-specific sampling, 2,048 cap | 4/5 · 4/5 | 1 · 1 | 1,020 · 1,083 | 18.44 · 19.78 |
| C | B plus explicit repetition settings | 3/5 · 4/5 | 2 · 1 | 1,530 · 1,577 | 27.24 · 28.13 |
| D | B with 4,096 cap, original parser | 5/5 · 4/5 | 0 · 0 | 1,172 · 1,162 | 20.07 · 19.79 |
| D, parser fixed | Same decoding, newline accepted | 5/5 · 5/5 | 0 · 0 | 1,172 · 1,162 | 20.07 · 19.81 |

**A. Establish a greedy baseline.** At temperature 0, the decoder selects the highest-probability next token at each step. Both modes hit 2,048 tokens on Tim’s shoebox problem. The visible thinking-OFF response computed four blue and six red boxes, then repeatedly reconsidered whether to give both counts or their total.

**B. Switch to sampling.** We changed thinking ON from temperature 0 to **0.6** with top-p **0.95**, and thinking OFF from 0 to **0.7** with top-p **0.8**. Both used top-k 20 and min-p 0. These are Qwen’s recommended settings. Sampling gives other plausible continuations a chance. Both modes still exhausted the budget on the shoebox question. Since both temperature and filtering changed, the run measures the combined settings. [Qwen3-4B model card](https://huggingface.co/Qwen/Qwen3-4B)

**C. Try a repetition penalty.** We explicitly set `repeat_penalty=1.1` and `repeat_last_n=128`. Mean output length rose in both modes and thinking OFF incurred a second truncation. A penalty acts on recent tokens. A model can still repeat the same idea in different words, and math explanations often reuse the same numbers legitimately.

**D. Drop the explicit penalty and double the generation allowance.** We removed both repetition overrides, restored B’s sampling configuration and raised `num_predict` from **2,048 to 4,096**. The **context window was 8,192 throughout**. Comparing B with D isolates the budget change in the request settings. Neither mode truncated. Thinking OFF returned 10. Thinking ON used 2,439 tokens and also returned 10. The original parser scored the latter as missing.

**E. Repair scoring.** After accepting the line break, each mode scored 5/5. Both generated about 60 tokens/s. The first visible answer text arrived after 0.13 s on average with thinking OFF and 16.88 s with thinking ON, even though total response time was about 20 s for both. These were five development questions used to tune the run. A larger evaluation should report the remaining unseen questions separately.

## 4. What each hyperparameter controls

| Setting | What changing it does |
|---|---|
| Temperature | A positive temperature scales the logits before sampling. Lower values concentrate probability on likely tokens. Higher values give less likely choices a larger chance. Temperature 0 selects greedily. |
| Top-k | Limits the candidate pool to the k most probable tokens before sampling. Increasing k admits additional candidates if the other filters allow them. |
| Top-p | Keeps the most likely tokens whose cumulative probability reaches p. Raising p can admit more alternatives, especially when several tokens have similar probabilities. |
| Min-p | Filters tokens relative to the most probable token. Increasing it removes relatively unlikely candidates. Zero disables this filter. |
| Repeat penalty | Values above 1 discourage recently used tokens. A larger penalty may reduce verbatim repetition and can also discourage useful repeated digits or terms. |
| Repeat last n | Sets how many recent tokens the repetition penalty considers. A longer window extends its reach further back in the answer. |
| num_predict | Upper bound on newly generated tokens per request. Increasing it can let a long response finish and raises worst-case latency. A model may stop well before the cap. |
| num_ctx | Context capacity for the input and generated sequence. A larger window accommodates longer sequences and can raise memory usage. We used 8,192 in every run. |
| Seed | Controls the random sequence for sampling. Changing it can change a sampled answer. We fixed it at 42 and separately used 42 to shuffle the dataset. |
| think | Toggles Qwen’s thinking mode. With streaming enabled, the script times the first thinking or answer chunk separately from the first visible answer text. |

[Ollama parameter reference](https://docs.ollama.com/modelfile) · [Ollama thinking modes](https://docs.ollama.com/capabilities/thinking)

To recreate D from the original script, insert the following inside `predict()` immediately before `start=time.perf_counter()`. Set the output directory to a fresh name such as `results_budget_4096_fixed_parser`. Save the effective request options for both modes with your results. The original script writes only the base configuration to `config.json`.

```python
    body["options"] = {
        **config["options"],
        "temperature": 0.6 if mode else 0.7,
        "top_p": 0.95 if mode else 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "num_predict": 4096,
    }
```

## 5. The parser that cost a point, and the planned 1B-model experiment

The scorer inspected the last line and expected it to begin with `####`. The model’s final two lines were:

```text
####
10
```

Reading the final line alone discarded the marker. We replaced the two lines that assigned `final` and `pred` with the following extraction rule. It accepts whitespace between the marker and the number and anchors the match to the end of the answer.

```python
    match = re.search(r'####\s*([+-]?[\d,]+(?:\.\d+)?)\s*$', answer.strip())
    pred = number(match.group(1)) if match else None
```

That scoring change accounted for one item, or 20 percentage points on this five-question pilot. It is possible to rescore saved answers without spending GPU time on generation again.

**Next experiment.** We plan to try a local language model of roughly **one billion parameters** as a fallback for answers the deterministic parser cannot read. It will receive only the visible response and extract the number the solver explicitly committed to. If the response ends mid-calculation or offers competing answers without choosing one, the extractor should abstain. It will have no access to the gold answer.

We will test extraction on manually labeled saved responses, including blank, truncated, ambiguous and unusually formatted answers. We will report strict-parser accuracy, accuracy with the fallback, incorrect extractions and added latency. This will show whether the extra model recovers genuine formatting failures without awarding credit for guesses. The 1B fallback is planned work. All scores above came from rule-based extraction.
