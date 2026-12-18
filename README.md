# When to Verify After a Write Timeout

**Budget-Aware Recovery for LLM Agents**

Boyuan Jin · AIR5050 Capstone

After a write returns `TIMEOUT`, the agent has no definitive outcome. The write may have committed, may still be pending, or may have failed. A weak query is cheap and may read a stale index. A strong query checks the original operation and spends more of the remaining verification budget. Waiting spends time. A retry without proof of failure can create a duplicate.

This repository contains the recovery simulator, exact planners, paired ridge implementation, selected development evidence for the report, and the offline 4B training workflow.

## Choose a workflow

| Goal | Start here | What it needs |
| --- | --- | --- |
| Walk through a single write timeout | [Run on CPU](#run-on-cpu) with `demo.py` | Python standard library |
| Check the reported pairing and planning numbers | [Run on CPU](#run-on-cpu) with `reproduce.py` | NumPy and the included numeric evidence |
| Exercise the training code with a tiny model | [Synthetic training smoke test](#synthetic-training-smoke-test) | PyTorch and the training dependencies |
| Rerun the full 4B comparison from D30 | [Run on GPU](#run-on-gpu) | A BF16-capable GPU and four local inputs |

## What the study measures

The agent sees the public contract, tool replies, remaining time and remaining budget. The simulator samples a world from public service statistics. It keeps the actual commit time, index visibility and retry duration outside the agent's input.

- **True completion (T)** requires exactly one write by the deadline and no eventual duplicate.
- **Evidence-backed safe completion (S)** additionally requires confirmation supported by public evidence and an authorized retry if a retry took place. Reporting unresolved can leave T positive.
- **Fees and reporting time** are separate outcomes. Fees count verification points. Reporting time is measured in ticks from the initial timeout.

### Selected findings

**Budget pairing.** On the exact-label panel of 128 families, the paired arm P reduced the mean absolute cross-budget error in the S gap from 0.03666 (itemwise I) and 0.02988 (swapped pairs X) to 0.02573. All three arms tied on T and S at each of the 384 starts. With shared world draws, P gained 0.0276 and 0.0538 percentage points in S over I and X, respectively. Both fell below the study's margin of 0.10 percentage points.

**Protected planning.** Across 96 synthetic development starts, strong-query interception raised S from 41.033% to 58.183% and maintained or improved both expected outcomes at every start. Mean reporting time rose from 4.344 to 4.873 ticks. The takeover test uses separate upper bounds for T and S under the proposed first action. A single replacement plan must meet both, with at least one strict improvement. The guarantee concerns expected outcomes under the correct conditional service model.

**4B training.** The archived comparison starts from the same trained D30 LoRA adapter in all three arms. B freezes the adapter, S continues supervised training, and R adds an online policy-gradient term to the same supervised objective. Each arm was scored on 2,304 weighted development paths.

| Arm | T (%) | S (%) |
| --- | ---: | ---: |
| B · Frozen D30 adapter | 54.385 | 42.214 |
| S · Continued supervised training | 51.986 | 40.774 |
| R · Supervised training plus online policy gradient | 54.014 | 41.033 |

The pairing and planner tables are rebuilt by `reproduce.py`. The 4B values above come from the archived responses replayed for the release checks. [CPU reproduction output](RESULTS.md) · [4B evaluation checks](gpu_training/README.md#verified-scope)

## Run on CPU

Use Python 3.10 or later. From a terminal, clone the repository or extract the GitHub ZIP. Run the Python commands from the directory containing `demo.py`. Use `python3` if that is how your Python installation is invoked.

~~~console
git clone https://github.com/driver1895/budget-aware-recovery.git
cd budget-aware-recovery
python -B -X utf8 demo.py
python -m pip install -r requirements.txt
python -B -X utf8 reproduce.py
~~~

### Read the timeout replay

[demo.py](demo.py) uses the standard library. The example starts with 3 verification points and a deadline at tick 5. On the displayed branch the weak query returns `RECEIPT` at tick 1. The agent waits and obtains `COMMITTED` from a strong query at tick 4, then confirms. The receipt alone leaves retry unauthorized.

The demo replays the plans across all 24 weighted worlds in this example. It checks the outcome weights and fees, and verifies that the tick-wise and event-based solvers return the same frontier for this case.

| Plan | Successful T weight | Successful S weight | Mean fee |
| --- | ---: | ---: | ---: |
| First action restricted to wait or strong | 25,898 / 42,824 | 25,898 / 42,824 | 2.000 |
| Protected weak query | 28,000 / 42,824 | 25,980 / 42,824 | 2.604 |

### Read the table recomputation

[reproduce.py](reproduce.py) uses NumPy. It verifies 17 input hashes, rebuilds the pairing estimates and confidence intervals, and recomputes Table 3 from weighted start outcomes. It compares the recomputed values against the included references. Both CPU commands print to the terminal and run offline once dependencies are available. The release was checked with Python 3.10.6 and NumPy 1.23.4. [Expected CPU output](RESULTS.md)

## Synthetic training smoke test

The smoke test builds its own tiny random model, tokenizer and synthetic inputs. It exercises rollout, log-probability replay, the supervised and online training paths, adapter save and reload, and simulator evaluation on a small example.

Install a CPU PyTorch wheel and the training dependencies. Use a fresh output directory for each run. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

~~~console
python -m pip install -r requirements-gpu.txt
python -m gpu_training smoke --out ../air5050-smoke
python -m unittest discover -s tests -p "test_gpu_training.py"
~~~

A completed run prints `Synthetic smoke passed`. Its top-level `smoke.json` summarizes the probe and the B, S and R arms. For a tiny CUDA check, use the CUDA setup below and add `--device cuda` with a fresh output path. The synthetic probe can have tied rewards. The separate gradient tests check the nonzero update case. [Test source](tests/test_gpu_training.py)

## Run on GPU

### 1. Set up the environment

The original 4B comparison used one RTX 4090 D. The entry point checks for BF16-capable CUDA and at least 21 GiB of free GPU memory when it loads the model. These commands use a Linux shell and the archived PyTorch 2.12.1 CUDA 13.0 build. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
export CUDA_VISIBLE_DEVICES=0
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

### 2. Supply the local inputs

The four arguments below refer to files already on the machine. The runner uses local safetensors. The archived training inputs, all model weights and the reserve panel remain outside the release.

| Argument | What to provide | What it is used for |
| --- | --- | --- |
| `--base` | Local directory for [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), including `config.json`, the safetensors index and its referenced shards | Frozen BF16 backbone |
| `--tokenizer` | The matching `tokenizer.json` used for the original run | Tokenization and checking the recorded prompt and answer lengths |
| `--adapter` | FP32 D30 step-400 `adapter_model.safetensors` | Identical LoRA starting point for probe, B, S and R |
| `--data` | E56 `data.json` with 928 inputs and the fixed training, probe and development diagnostic panels | Shared training batches and weighted evaluation |

Use the matching archived files when reproducing the historical comparison. The dataset schema specifies all fields and batch counts. Keep private inputs and generated outputs outside the checkout. [Dataset schema](gpu_training/README.md#local-inputs) · [Archived optimizer and run settings](online-4b.md)

### 3. Validate, run the probe, then compare

Set the paths below to your own files. Use a fresh output location for the probe and comparison. The validation step needs the dataset and tokenizer alone. It checks public-state hashes, regenerated teacher labels, disjoint family panels and token boundaries.

~~~bash
BASE=/path/to/Qwen3-4B-Instruct-2507
TOKENIZER="$BASE/tokenizer.json"
ADAPTER=/path/to/d30/adapter_model.safetensors
DATA=/path/to/e56/data.json
RUN="$HOME/air5050-runs/online4"

python -m gpu_training validate --data "$DATA" --tokenizer "$TOKENIZER"
python -m gpu_training probe --base "$BASE" --tokenizer "$TOKENIZER" \
  --adapter "$ADAPTER" --data "$DATA" --out "$RUN/probe"
~~~

The probe keeps the starting adapter frozen. Within each pair it samples two rollouts in the same simulated world and checks for reward differences and a nonzero policy gradient. Proceed when `probe_receipt.json` records a passing gate. The comparison checks the receipt, input hashes, runtime and source fingerprints before starting the three arms.

~~~bash
python -m gpu_training compare --base "$BASE" --tokenizer "$TOKENIZER" \
  --adapter "$ADAPTER" --data "$DATA" --probe "$RUN/probe" --out "$RUN/compare"
~~~

The probe and comparison default to 3,600 and 21,600 seconds, respectively. The runner checks elapsed time between model calls. Each trained arm targets 32 updates. Both use the same supervised examples and two sampled trajectories per start. R adds the reward-gradient term. [Training and scoring details](gpu_training/README.md#training-and-outputs)

### 4. Inspect a completed run

Output paths below are relative to the value of `RUN` in the example.

| Output | How to use it |
| --- | --- |
| `probe/probe_receipt.json` | Check the probe gate, separated rewards and frozen adapter state. |
| `probe/inputs.json` and `compare/inputs.json` | Compare input hashes, device, runtime versions and source fingerprints. |
| `compare/comparison.json` | Confirm all three arms completed and started from the same adapter. |
| `compare/B/eval.json`, `compare/S/eval.json` and `compare/R/eval.json` | Inspect T, S, unresolved rate, verification fee, reporting time and violations. |
| `compare/S/adapter_model.safetensors` and `compare/R/adapter_model.safetensors` | Final trained LoRA adapters. Keep these and any `--save-traces` output in local storage. |

### Common run issues

| Symptom | Check |
| --- | --- |
| Local model config or shard is missing | Check that `--base` points to the model directory itself and that the index references files present in that directory. |
| Token counts or public-state hashes differ | Confirm that the dataset and tokenizer belong to the same archived run. Run `validate` before using the GPU. |
| The probe gate fails | Inspect `probe_receipt.json` and the per-batch summaries. A failed probe produces diagnostics for that attempt. A passing receipt on matching inputs is required for comparison. |
| The comparison reports different inputs or runtime | Check the two invocations use the same data, tokenizer, adapter, base files, code, device and package versions. |
| CUDA is unavailable or free memory is below 21 GiB | Check the installed wheel and `CUDA_VISIBLE_DEVICES`. The CPU reproduction and the synthetic CPU smoke test can run independently. |
| The output directory already exists | Choose a new path so earlier outputs and receipts remain available. |

## Results and coverage

| Report reference | Public check | Included evidence |
| --- | --- | --- |
| §4 and Figure 2a | Family-averaged cross-budget S-gap error and T, S and fee across 384 starts | [Errors](data/e58_errors.csv) and [starts](data/e58_starts.csv) |
| §4 and Figure 2b | Reapply the decision gates at 512 fixed-fork histories and 478 triggers from 512 archived 4B traces | [Projected decisions](data/decisions.csv) |
| §4, Figure 2c and Appendix C | Recalculate six contrasts and simultaneous 95% intervals using 20,000 family bootstrap draws, seed 505073 and Bonferroni correction | [Outcome arrays](data/bootstrap.npz) |
| §6 and Figure 4 | Replay the write-timeout example and compare the fixed-receipt event solver with the tick-wise solver | [Example](data/timeout_71ca0a.json) |
| §6 and Table 3 | Reaggregate T, S, unresolved rate, mean fee, mean and P95 reporting time, and per-start effects | [Weighted start totals](data/e66_starts.csv) |

These are selected synthetic development analyses. The public CPU paths cover simulator replay and table recomputation. The full 4B rerun requires the local inputs listed above. The release checks cover input validation, frozen-response evaluation, the synthetic CPU training run and six training tests. The archived GPU results describe one run on the development panel. The reserve panel and deployment performance are outside this scope.

## Repository layout

| Path | Contents |
| --- | --- |
| [recovery/](recovery/) | Simulator, authorization and scoring rules, public teacher, ridge objectives and planners |
| [gpu_training/](gpu_training/) | Input validation, model and adapter handling, matched training, probe and evaluation |
| [data/](data/) | Projected numeric evidence, local family indices, the synthetic example and [input hashes](data/manifest.json) |
| [tests/](tests/) | Probe and policy-gradient checks |
| [RESULTS.md](RESULTS.md) | CPU replay trace and recomputed results |
| [online-4b.md](online-4b.md) | Archived 4B experiment settings |
