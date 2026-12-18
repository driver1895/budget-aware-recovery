# When to Verify After a Write Timeout

**Budget-Aware Recovery for LLM Agents**

Boyuan Jin · AIR5050 Capstone

Reproduction code and synthetic development evidence for evaluating recovery after a non-idempotent write times out. The simulator separates true completion (T) from evidence-backed safe completion (S) and tracks verification fees and reporting time.

## Run on CPU

With Python 3.10 or later, run the following commands.

```console
git clone https://github.com/driver1895/budget-aware-recovery.git
cd budget-aware-recovery
python -B -X utf8 demo.py
python -m pip install -r requirements.txt
python -B -X utf8 reproduce.py
```

If you downloaded the ZIP, open its extracted directory and start with the first Python command. [demo.py](demo.py) uses the standard library. [reproduce.py](reproduce.py) uses NumPy. Both commands run offline once dependencies are installed and print their results to standard output. Tested with Python 3.10.6 and NumPy 1.23.4.

## Run on GPU

The [training code](gpu_training/) runs offline with one BF16-capable NVIDIA GPU. The archived 4B run used an RTX 4090 D with 21 GiB or more free at startup. Use Python 3.10 or later and install the archived CUDA build in a fresh environment. [PyTorch wheel instructions](https://pytorch.org/get-started/previous-versions/)

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-gpu.txt
export CUDA_VISIBLE_DEVICES=0
~~~

For the historical comparison, supply the following files locally. Keep the input and output directories outside the checkout.

| Argument | Required local input |
| --- | --- |
| `--base` | The [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) directory with its model config, safetensors shard index and weights. |
| `--tokenizer` | The original matching `tokenizer.json`. |
| `--adapter` | The FP32 D30 step-400 LoRA `adapter_model.safetensors`. |
| `--data` | The original E56 `data.json` with the training, probe and development diagnostic panels. |

Use a new output directory for each stage. Run the comparison after the probe reports a passing gate.

~~~bash
BASE=/path/to/Qwen3-4B-Instruct-2507
TOKENIZER="$BASE/tokenizer.json"
ADAPTER=/path/to/d30/adapter_model.safetensors
DATA=/path/to/e56/data.json
RUN="$HOME/air5050-runs/online4"

python -m gpu_training validate --data "$DATA" --tokenizer "$TOKENIZER"
python -m gpu_training probe --base "$BASE" --tokenizer "$TOKENIZER" \
  --adapter "$ADAPTER" --data "$DATA" --out "$RUN/probe"
python -m gpu_training compare --base "$BASE" --tokenizer "$TOKENIZER" \
  --adapter "$ADAPTER" --data "$DATA" --probe "$RUN/probe" --out "$RUN/compare"
~~~

The public smoke test creates its own tiny model, tokenizer and synthetic inputs. It can run on CPU after installing a CPU PyTorch wheel and the same training dependencies.

~~~bash
python -m gpu_training smoke --out ../air5050-smoke
~~~

See the [input schema, outputs and checks](gpu_training/README.md) and [archived 4B configuration](online-4b.md). The original training inputs, model weights, D30 adapter and reserve data remain outside the release.

## Results and coverage

See the [CPU output](RESULTS.md) for the replay trace, pairing checks, and all five policies in Table 3.

| Report | What the package calculates | Input |
| --- | --- | --- |
| §4 and Figure 2a | Family-averaged cross-budget S-gap error and T, S and fee across 384 starts. The three exact-label arms tie on T and S at all 384 starts. | [Errors](data/e58_errors.csv) and [starts](data/e58_starts.csv) |
| §4 and Figure 2b | Reapply the decision gates and count action changes at 512 fixed-fork histories and 478 triggers from 512 archived 4B traces. | [Projected decisions](data/decisions.csv) |
| §4, Figure 2c and Appendix C | Recalculate six contrasts and simultaneous 95% intervals from frozen out-of-fold scores. The family bootstrap uses 20,000 draws, seed 505073 and a six-contrast Bonferroni correction. | [Outcome arrays](data/bootstrap.npz) |
| §6 and Figure 4 | Replay one synthetic timeout case across 24 weighted worlds and compare the fixed-receipt event solver with the tick-wise solver on that case. | [Example](data/timeout_71ca0a.json) |
| §6 and Table 3 | Reaggregate T, S, unresolved rate, mean fee, mean reporting tick and weighted P95 for five policies from the same 96 starts. Check both outcomes per start and the unguarded comparison. | [Weighted start totals](data/e66_starts.csv) |

The replay uses a three-point budget and a five-tick deadline. The weak query at tick 1 returns an intake receipt, leaving retry unauthorized. In the displayed branch a strong query returns commit evidence at tick 4, which supports confirmation. The weighted checks also cover the other observation branches.

## Code and data

- [recovery/](recovery/) contains the simulator, authorization and scoring rules, the public-information teacher, the paired ridge objectives, and the two planners used in the demo.
- [data/](data/) contains projected numeric results from the synthetic development experiments, one report example, reference values, and [input hashes](data/manifest.json). Tabulated families use package-local indices. The NumPy archive contains T and S scores only.
