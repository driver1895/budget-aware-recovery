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

## GPU training configuration

The archived 4B experiment ran on one RTX 4090 D using Qwen3-4B-Instruct-2507 and a LoRA adapter initialized from D30 step 400. The [GPU training configuration](online-4b.md) records the frozen baseline, continued supervised fine-tuning, and the arm that added an online policy gradient.

The CPU commands above reproduce the reported replay totals from archived outcomes. To rerun the GPU training experiment, the original training code, D30 adapter, and training inputs are required. These artifacts are held in the project archive.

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
