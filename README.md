# RefuteRL

RefuteRL is a benchmark and RL environment for finding counterexamples to math claims.

A model gets a claim, such as "every n with property P also has property Q", and tries to break it. It can run Python in a sandbox to search, then submits a candidate. A checker decides whether the candidate really breaks the claim, and that decides the reward.

The project is at an early stage. You can run a model against the claims and get scored results. The claim set is still tiny and the claim generators are not written yet.

## How it works

- Each claim is a Python file with a statement, a `check(candidate)` function, and some metadata.
- The model has two tools: `run_python` to run code in a Docker sandbox, and `submit` to give its answer.
- Tool use has a budget, so a good claim is one where naive search will not find the counterexample in time.
- Claims come from famous false conjectures, changed versions of them, templated families, and LLM-proposed claims that a person reviews.

v1 covers number theory. Graph theory comes later.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv sync
docker build -t refuterl-sandbox sandbox/
```

Run the tests and linter:

```bash
uv run pytest
uv run ruff check .
```

The sandbox tests are skipped if Docker is not running or the image is not built. Docker Desktop's Resource Saver pauses its VM when idle; `docker image inspect` can then wrongly say the image is missing, but `docker run` wakes it.

## Running an eval

Copy `.env.example` to `.env` and add your DeepSeek API key. Then:

```bash
uv run refuterl-eval --profile quick --limit 1
```

Useful options:

- `--model deepseek-v4-pro` to use the larger model (default is `deepseek-flash`)
- `--profile standard` for the full budget (10 code runs, 30 seconds each)
- `--no-tools` to test reasoning alone, without code
- `--claim <id>` to run one claim
- `--provider claude --model <name>` to run Claude instead (needs `ANTHROPIC_API_KEY`)
- `--provider deepseek-openai` to use DeepSeek through its OpenAI-format endpoint (same key)
- `--provider openrouter --model <name>` for small open models on OpenRouter (needs `OPENROUTER_API_KEY`)

- `--repeat 5` to run each claim several times

Each run writes one JSON line per attempt to `results/`, including the full transcript (tool calls, outputs, why each turn stopped), and prints a summary.

## Generating claims

```bash
uv run refuterl-generate --v1
uv run refuterl-generate --family modpow2 --tier hard --count 3 --dry-run
```

The same seed always produces the same claims, and existing files are never overwritten.

## Measuring difficulty

How hard a claim is depends on the model and budget, so difficulty is measured, not assigned. Run each claim several times, then calibrate:

```bash
uv run refuterl-eval --repeat 5
uv run refuterl-calibrate results/<that run>.jsonl
```

This writes `calibration/<provider>-<model>-<profile>.json` with each claim's solve rate. A claim solved 80% of the time or more counts as easy, 20 to 79% as medium, and under 20% as hard. The `DIFFICULTY` in each claim file is the tier the generator intended, and the calibration file shows what was measured.

## Layout

```
claims/            claim files (number_theory/, pending/ for review)
refuterl/          the package: claims, verification, sandbox, providers, generator
sandbox/           Dockerfile for the code sandbox
results/           eval outputs
tests/
```

## Providers

There are two adapters:

- **Anthropic format** (`providers/anthropic.py`): DeepSeek's Anthropic-compatible API by default, and Claude.
- **OpenAI format** (`providers/openai_compat.py`): any OpenAI-compatible endpoint. Presets for DeepSeek and OpenRouter; a vLLM server for small models works the same way with its own URL.

Both send the model's reasoning back on every turn, which DeepSeek requires in thinking mode. Tool calls with invalid arguments are sent back to the model as errors and counted as `malformed_tool_calls`, so formatting mistakes are not confused with failing the math.
