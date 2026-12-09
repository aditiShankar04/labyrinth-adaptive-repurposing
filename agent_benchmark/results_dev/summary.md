# Agent benchmark results

Accuracy = final GO/NO-GO matches the hidden truth. Cost and experiments are
averaged over all cases in the group. `noise=0` uses perfect assays;
`noise=1` adds wrong, inconclusive, and QC-failed results.

Splits: `dev` = propranolol cases used only to tune the agent prompt (excluded
from `all` and the noise rows); `in_dist` = other propranolol cases;
`out_dist` = sildenafil + xanomeline, never seen while tuning.

| Policy | Cases | n | Accuracy | Missed GO | False GO | Mean cost | Mean experiments | Early stops |
|---|---|---|---|---|---|---|---|---|
| labyrinth_rules | split=dev | 8 | 100% | 0% | 0% | 16.5 | 4.5 | 0% |
| llm_agent | split=dev | 8 | 100% | 0% | 0% | 14.6 | 4.2 | 0% |
