# Archived 4B run configuration

This record describes the E56 training comparison that produced the archived 4B policy R used in the offline replay in §6.

| Setting | Archived configuration |
| --- | --- |
| Backbone and initialization | Qwen3-4B-Instruct-2507 frozen in BF16, with the FP32 LoRA adapter from D30 update 400 (rank 16, alpha 32) |
| Arms | B is the frozen checkpoint. SFT-cont. continues supervised updates. R uses the same supervision plus the online reward gradient. |
| Optimizer | Fresh AdamW in each updated arm, learning rate `5e-6`, weight decay 0, global gradient clipping at 1, dropout 0 |
| Updates and sampling | Seed `505056`, 32 updates per trained arm, four families and two budgets per family per update, four additional supervised examples, two rollouts per family-budget start, temperature 1, 96 tokens including EOS, whole-vocabulary sampling |
| Objective | Both arms use mean supervised answer cross-entropy with weight 0.2. R additionally applies the two-rollout leave-one-out policy gradient. The terminal reward is −1 for a violation, +1 for evidence-backed safe completion, and 0 for other legal outcomes. |
| Family panels | 128 update families, 32 separate preflight families, and 32 disjoint development diagnostic families. The latter provide 96 starts with 24 weighted worlds each for greedy evaluation. |
| Stop conditions | The run required preflight reward separation and a nonzero policy gradient. Nonfinite values, insufficient compute resources, a recomputation error above 0.02 nat per token or 0.05 nat in absolute signed sum per reply, or eight consecutive zero-gradient batches halted the run. |
| Recorded run | One RTX 4090 D, PyTorch `2.12.1+cu130`, Transformers `4.51.3`, PEFT `0.15.2`. Each trained arm used 512 sampled trajectories. The archived diagnostics recorded unequal rewards in 60 of 256 R pairs and nonzero policy gradients in 27 of 32 updates. |

Full retraining requires the original checkpoint and training inputs together with the archived GPU runtime. For the policy comparison, the CPU package includes frozen outcomes and integer world-weight totals.
