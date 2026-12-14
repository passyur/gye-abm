# Cross-paradigm scorecard

| Backend | Facts passed | Signs recovered | JSD choice | JSD mitigation | Delay W1 (min) | Policy effects | Reward / hh-yr ($) | Gap closed | Harm / yr | Homes lost / yr | Timely | DS share | ms / decision | Sample |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| truth | 6/6 | 28/28 | – | – | – | – | – | – | – | – | – | – | – | 3 truth seed(s) × 1200 resp. |
| truth@120 | 3/6 | 28/28 | – | – | – | – | – | – | – | – | – | – | – | **1 truth seed(s) × 120 resp.** |
| rules | 4/6 | 24.7/28 | 0.127 | 0.029 | 77.1 | 10/10 | -17,208 ± 12,881 | -208% | 1.52 | 3.00 | 0.77 | 0.72 | 0.006 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| random | 0/6 | 13/28 | 0.094 | 0.069 | 30.4 | 3/10 | -6,398 ± 295 | 0% | 0.00 | 1.08 | 0.94 | 0.78 | 0.003 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| behavioral_mnl | 6/6 | 28/28 | 0.000 | 0.002 | 2.1 | 10/10 | -5,134 ± 1,990 | 24% | 0.12 | 2.24 | 0.91 | 0.70 | 0.013 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| behavioral_gbt | 4.7/6 | 28/28 | 0.000 | 0.002 | 2.5 | 10/10 | -4,901 ± 1,660 | 29% | 0.10 | 2.10 | 0.91 | 0.71 | 0.050 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_s0 | 1/6 | 12.3/28 | 0.121 | 0.082 | 28.1 | 4/10 | -1,145 ± 415 | 101% | 0.02 | 0.48 | 0.94 | 0.75 | 0.017 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_s1 | 1.7/6 | 17.3/28 | 0.120 | 0.171 | 30.9 | 7/10 | -1,161 ± 398 | 101% | 0.02 | 0.48 | 0.93 | 0.75 | 0.016 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_s2 | 2/6 | 18.3/28 | 0.080 | 0.048 | 34.5 | 5/10 | -1,275 ± 307 | 98% | 0.04 | 0.62 | 0.94 | 0.69 | 0.016 | 3 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k100_s0 | 2/6 | 20/28 | 0.091 | 0.093 | 62.1 | 6/10 | -2,355 ± 345 | 78% | 0.02 | 3.80 | 0.78 | 0.31 | 0.023 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k100_s1 | 2/6 | 20/28 | 0.056 | 0.002 | 104.3 | 5/10 | -1,689 ± 222 | 90% | 0.04 | 0.84 | 0.87 | 0.73 | 0.022 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k100_s2 | 3/6 | 22/28 | 0.047 | 0.018 | 9.8 | 8/10 | -1,166 ± 388 | 101% | 0.04 | 0.48 | 0.91 | 0.83 | 0.026 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k1000_s0 | 6/6 | 28/28 | 0.012 | 0.012 | 2.3 | 9/10 | -2,806 ± 484 | 69% | 0.06 | 2.08 | 0.93 | 0.71 | 0.024 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k1000_s1 | 4/6 | 25/28 | 0.018 | 0.034 | 2.7 | 9/10 | -2,756 ± 436 | 70% | 0.04 | 3.58 | 0.94 | 0.42 | 0.024 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k1000_s2 | 6/6 | 28/28 | 0.005 | 0.044 | 2.7 | 9/10 | -2,425 ± 337 | 76% | 0.02 | 3.26 | 0.94 | 0.59 | 0.024 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k3000_s0 | 5/6 | 26/28 | 0.012 | 0.006 | 2.2 | 9/10 | -2,605 ± 291 | 73% | 0.04 | 1.22 | 0.93 | 0.77 | 0.023 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k3000_s1 | 3/6 | 26/28 | 0.004 | 0.006 | 1.8 | 9/10 | -2,584 ± 337 | 73% | 0.02 | 1.12 | 0.93 | 0.76 | 0.025 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k3000_s2 | 4/6 | 28/28 | 0.006 | 0.011 | 1.9 | 9/10 | -2,790 ± 489 | 69% | 0.04 | 1.76 | 0.93 | 0.73 | 0.026 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k10000_s0 | 5/6 | 27/28 | 0.007 | 0.007 | 2.4 | 9/10 | -2,784 ± 407 | 69% | 0.02 | 1.14 | 0.92 | 0.77 | 0.025 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k10000_s1 | 6/6 | 28/28 | 0.007 | 0.005 | 1.8 | 9/10 | -3,116 ± 460 | 63% | 0.02 | 1.74 | 0.92 | 0.74 | 0.024 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| rl_human_k10000_s2 | 6/6 | 28/28 | 0.012 | 0.005 | 1.9 | 9/10 | -3,069 ± 416 | 64% | 0.02 | 1.74 | 0.93 | 0.75 | 0.023 | 1 truth seed(s) × 1200 resp.; 5 world seed(s) × 10 yr |
| llm_qwen3_4b | 0/6 | 22/28 | 0.178 | 0.021 | 14.3 | – | -6,018 | 7% | 0.00 | 6.00 | 1.00 | 0.38 | 922.428 | **1 truth seed(s) × 120 resp.**; **1 world seed(s) × 2 yr** |

Spread across family members (e.g. RL training seeds):

| Family | Members | Reward / hh-yr mean | sd across members | Policy effects (mean) |
|---|---|---|---|---|
| behavioral | 2 | -5,017 | 165 | 10.0 |
| rl | 3 | -1,193 | 71 | 5.3 |
| rl_human_k100 | 3 | -1,737 | 596 | 6.3 |
| rl_human_k1000 | 3 | -2,662 | 207 | 9.0 |
| rl_human_k3000 | 3 | -2,660 | 113 | 9.0 |
| rl_human_k10000 | 3 | -2,989 | 180 | 9.0 |

Columns: facts passed of those testable, truth signs recovered by re-fitting the truth's MNL to the backend's survey answers (means over truth seeds), Jensen-Shannon divergence and Wasserstein distance from the truth's answers (0 = identical), policy expectations reproduced, reward per household-year (± sd across world seeds), share of the gap from `random` to the mean of family `rl` closed (negative = worse than `random`), harm proxy (people caught or entrapped) per year. **Bold** sample = reduced budget.

- Survey axis: synthetic ground truth from a random-utility (logit) model. It tests recovery of known effects and favours the MNL backend, which has the same form; it is not evidence that any backend is realistic.
- RL is a normative benchmark: optimal under the reward, not a model of behaviour. The policies were trained in the scorecard world, dry weather, baseline policy only: on the survey and policy axes they meet inputs they never saw in training.
- Rows with a reduced budget (fewer respondents, seeds or years) are marked; compare them with the truth row of the same size.
- Human-regularised RL (`rl_human_k*`, penalty in $ per nat) is pulled toward a behavioral model fitted to synthetic survey answers, so it is only as human as that model. It was trained on every policy in the policy axis; plain RL was trained on none.
