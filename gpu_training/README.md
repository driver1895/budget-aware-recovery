# GPU training workflow

This directory packages the archived E56 training objectives and simulator evaluation behind the 4B comparison. The public command line takes explicit local paths for the inputs. The [historical run configuration](../online-4b.md) records the original hardware and optimizer settings.

## Inspect and run the code

| File | Role |
| --- | --- |
| [__main__.py](__main__.py) | Validates inputs, runs the probe, and starts the three-arm comparison after checking the probe receipt. |
| [inputs.py](inputs.py) | Defines the model's public input and verifies tokenization, the teacher labels, and family assignments. |
| [probe.py](probe.py) | Recomputes the probe gate and checks its receipt against the input fingerprints and saved batches. |
| [policy.py](policy.py) | Loads offline weights, applies FP32 LoRA to the frozen BF16 base, samples without masking actions, and recomputes the probability of each generated token. |
| [training.py](training.py) | Samples two trajectories in the same world per start, measures their rewards, combines gradients, and saves evaluation and adapter outputs locally. |
| [experiment.py](experiment.py) | Applies the simulation and scoring rules, and aggregates the weighted diagnostic results. |
| [smoke.py](smoke.py) | Builds a small random Qwen3 model and a toy data panel for exercising the pipeline without archived inputs. |

Run the commands from the repository root. [Run on GPU](../README.md#run-on-gpu)

## Local inputs

Provide the model directory, tokenizer, D30 FP32 LoRA tensor file and E56 dataset as separate inputs. The LoRA rank is 16 and alpha is 32, with the seven attention and MLP projection targets selected by the code. The original base directory uses `config.json`, `generation_config.json`, `model.safetensors.index.json` and the three referenced safetensors shards. Loading uses only local safetensors. Exact reproduction requires the original versions of the base and experiment inputs.

The dataset is a JSON object with four fields.

| Field | Contents |
| --- | --- |
| `inputs` | A map from string IDs to 928 records. Each record has `x`, `fid`, `y`, `near`, `key`, `prompt` and `answer`. Here `x` is the public state, `fid` is the family ID, `y` and `near` are the teacher target and near-optimal actions, `key` is the SHA-256 of the canonical public state, and `prompt` and `answer` are token counts. |
| `train` | 32 batches across 128 families. Each batch contains `roots` with eight initial states over four families and `anchors` with the same eight followed by four supervised evidence examples. |
| `probe` | Eight batches with the same structure across 32 distinct families. The probe keeps the initial adapter frozen. |
| `evaluation` | 32 distinct family records with `fid`, six ordered `budget` IDs, eight `evidence` IDs and six `pairs`. The budget order is low, middle and high at timeout, then at the forced-wait prefix. Each pair contains two IDs, a category and a prefix stage. |

Each public state has `task`, `contract`, `remaining_budget`, `remaining_ticks`, `history`, `original_history` and `retry_history`. Events have `at`, `action` and `observation`. The original count rows contain outcome, resolution tick, visibility lag, count without a receipt and count with a receipt. Retry rows contain duration and count. The policy receives only this public state. The family ID, teacher targets and sampled world stay in the training harness.

`validate` checks 24 distinct worlds per input, the task text, regenerated teacher labels and token boundaries. Within a family the task, contract and service tables must agree. It rejects duplicate public inputs and the reuse of a service table under another family ID, including after row reordering.

Training and probe batches independently cycle through low–middle, low–high and middle–high root pairs. Each batch rehearses four histories from its first family, alternating low and high budgets by batch. The four histories cover PENDING and NOT_EXECUTED, each before and after a retry ACK. The PENDING retry is an off-policy test of whether the ACK alone supports confirmation. Evaluation contains both evidence budgets and all three pairings at each of the two prefix stages. The validator derives pair categories from the teacher's near-optimal sets. Passing these structural checks cannot establish the provenance of a different dataset.

## Training and outputs

The probe requires a +1 winner in at least two distinct families, a nonzero policy gradient in at least one batch, and premature unresolved wins on at most half of unequal-reward pairs. The comparison checks the starting adapter and the input, source and runtime fingerprints. It reads all eight step summaries, rechecks their root IDs, derives active pairs and winning families from the rewards, checks the recorded replay errors and gradients, and recomputes the gate. Keep the complete probe directory from the same code revision. These checks rely on the stored gradients and premature-report counts.

- **B** evaluates the initial D30 adapter.
- **S** performs 32 updates with the shared supervised loss. It samples and checks the same two-rollout setup as R.
- **R** performs 32 updates with the same supervised loss plus a two-rollout leave-one-out policy gradient. For each start it applies `-(r1-r2)*(logp1-logp2)/2` to the sums of generated-token log probabilities. The generated EOS token is included when present.

For example, a confirmation with no proof gets reward −1. A legal report of unresolved gets 0. A supported confirmation with exactly one on-time write gets +1. Each sampled pair shares the same simulated world. The run checks token replay error and stops on invalid gradients, elapsed time, or eight consecutive training batches with zero policy gradient.

Each arm writes `start.json`, per-batch summaries if applicable, and `done.json`. B, S and R produce `eval.json`. S and R write the final adapter and verify a reload. The parent directories contain the probe receipt or the comparison summary. The optional `--save-traces` flag adds detailed local rollout and evaluation logs. Use local storage for these outputs.

## Verified scope

The recorded experiment scored 2,304 paths per arm from 32 synthetic development families. Its archived responses were replayed through the public evaluator.

| Arm | True completion (%) | Evidence-backed safe completion (%) |
| --- | ---: | ---: |
| B | 54.385 | 42.214 |
| S | 51.986 | 40.774 |
| R | 54.014 | 41.033 |

The [CPU evidence](../data/e56_starts.csv) allows independent aggregation of the 4B outcomes without the private inputs. Local release checks also replayed the archived responses and ran a synthetic CPU smoke test. The smoke run covers model loading from a random configuration, rollout, replay, updates, adapter reload and evaluation. Run all tests with the training dependencies installed.

~~~bash
python -B -X utf8 -m unittest discover -s tests
~~~

A compatible CUDA installation also permits `python -m gpu_training smoke --device cuda --out ../air5050-cuda-smoke` for a tiny GPU check. Run the full GPU workflow with the required local inputs to obtain a new 4B training run.
