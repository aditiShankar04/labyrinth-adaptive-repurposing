# Agent benchmark results

Accuracy = final GO/NO-GO matches the hidden truth. Cost and experiments are
averaged over all cases in the group. `noise=0` uses perfect assays;
`noise=1` adds wrong, inconclusive, and QC-failed results.

Splits: `dev` = propranolol cases used only to check the agent prompt (excluded
from `all` and the noise rows); `in_dist` = other propranolol cases;
`out_dist` = sildenafil + xanomeline, never seen during the prompt check.

| Policy | Cases | n | Accuracy | Missed GO | False GO | Mean cost | Mean experiments | Early stops |
|---|---|---|---|---|---|---|---|---|
| cheapest_first | all | 114 | 90% | 14% | 5% | 19.1 | 6.4 | 0% |
| cheapest_first | historical | 2 | 100% | 0% | 0% | 15.0 | 4.5 | 0% |
| cheapest_first | noise=0 | 56 | 100% | 0% | 0% | 19.5 | 6.5 | 0% |
| cheapest_first | noise=1 | 56 | 80% | 29% | 11% | 18.8 | 6.3 | 0% |
| cheapest_first | split=in_dist | 33 | 91% | 6% | 12% | 23.3 | 7.6 | 0% |
| cheapest_first | split=in_dist noise=0 | 16 | 100% | 0% | 0% | 22.4 | 7.4 | 0% |
| cheapest_first | split=in_dist noise=1 | 16 | 81% | 12% | 25% | 24.1 | 7.8 | 0% |
| cheapest_first | split=out_dist | 81 | 90% | 18% | 2% | 17.3 | 5.9 | 0% |
| cheapest_first | split=out_dist noise=0 | 40 | 100% | 0% | 0% | 18.4 | 6.1 | 0% |
| cheapest_first | split=out_dist noise=1 | 40 | 80% | 35% | 5% | 16.6 | 5.8 | 0% |
| labyrinth_rules | all | 114 | 90% | 14% | 5% | 19.2 | 5.8 | 0% |
| labyrinth_rules | historical | 2 | 100% | 0% | 0% | 10.5 | 2.5 | 0% |
| labyrinth_rules | noise=0 | 56 | 100% | 0% | 0% | 18.3 | 5.5 | 0% |
| labyrinth_rules | noise=1 | 56 | 80% | 29% | 11% | 20.5 | 6.3 | 0% |
| labyrinth_rules | split=in_dist | 33 | 91% | 6% | 12% | 17.5 | 4.6 | 0% |
| labyrinth_rules | split=in_dist noise=0 | 16 | 100% | 0% | 0% | 16.6 | 4.4 | 0% |
| labyrinth_rules | split=in_dist noise=1 | 16 | 81% | 12% | 25% | 18.6 | 4.8 | 0% |
| labyrinth_rules | split=out_dist | 81 | 90% | 18% | 2% | 19.9 | 6.3 | 0% |
| labyrinth_rules | split=out_dist noise=0 | 40 | 100% | 0% | 0% | 18.9 | 6.0 | 0% |
| labyrinth_rules | split=out_dist noise=1 | 40 | 80% | 35% | 5% | 21.2 | 6.8 | 0% |
| llm_agent | all | 114 | 90% | 14% | 5% | 16.8 | 5.2 | 7% |
| llm_agent | historical | 2 | 100% | 0% | 0% | 10.0 | 2.5 | 0% |
| llm_agent | noise=0 | 56 | 100% | 0% | 0% | 16.9 | 5.2 | 5% |
| llm_agent | noise=1 | 56 | 80% | 29% | 11% | 17.0 | 5.3 | 9% |
| llm_agent | split=in_dist | 33 | 91% | 6% | 12% | 16.2 | 4.7 | 0% |
| llm_agent | split=in_dist noise=0 | 16 | 100% | 0% | 0% | 14.9 | 4.4 | 0% |
| llm_agent | split=in_dist noise=1 | 16 | 81% | 12% | 25% | 17.5 | 5.0 | 0% |
| llm_agent | split=out_dist | 81 | 90% | 18% | 2% | 17.1 | 5.4 | 10% |
| llm_agent | split=out_dist noise=0 | 40 | 100% | 0% | 0% | 17.7 | 5.5 | 8% |
| llm_agent | split=out_dist noise=1 | 40 | 80% | 35% | 5% | 16.8 | 5.4 | 12% |
| llm_agent_alone | all | 114 | 75% | 40% | 11% | 19.3 | 6.5 | 89% |
| llm_agent_alone | historical | 2 | 100% | 0% | 0% | 18.5 | 5.0 | 100% |
| llm_agent_alone | noise=0 | 56 | 84% | 29% | 4% | 21.5 | 7.2 | 79% |
| llm_agent_alone | noise=1 | 56 | 64% | 54% | 18% | 17.1 | 5.8 | 98% |
| llm_agent_alone | split=in_dist | 33 | 79% | 18% | 25% | 30.5 | 9.5 | 94% |
| llm_agent_alone | split=in_dist noise=0 | 16 | 94% | 0% | 12% | 32.1 | 10.4 | 88% |
| llm_agent_alone | split=in_dist noise=1 | 16 | 62% | 38% | 38% | 29.0 | 8.7 | 100% |
| llm_agent_alone | split=out_dist | 81 | 73% | 50% | 5% | 14.7 | 5.2 | 86% |
| llm_agent_alone | split=out_dist noise=0 | 40 | 80% | 40% | 0% | 17.2 | 5.9 | 75% |
| llm_agent_alone | split=out_dist noise=1 | 40 | 65% | 60% | 10% | 12.4 | 4.6 | 98% |
| no_labyrinth_all | all | 114 | 88% | 21% | 4% | 30.7 | 9.0 | 0% |
| no_labyrinth_all | historical | 2 | 100% | 0% | 0% | 27.5 | 7.0 | 0% |
| no_labyrinth_all | noise=0 | 56 | 100% | 0% | 0% | 30.7 | 9.0 | 0% |
| no_labyrinth_all | noise=1 | 56 | 75% | 43% | 7% | 30.7 | 9.0 | 0% |
| no_labyrinth_all | split=in_dist | 33 | 85% | 24% | 6% | 30.0 | 9.0 | 0% |
| no_labyrinth_all | split=in_dist noise=0 | 16 | 100% | 0% | 0% | 30.0 | 9.0 | 0% |
| no_labyrinth_all | split=in_dist noise=1 | 16 | 69% | 50% | 12% | 30.0 | 9.0 | 0% |
| no_labyrinth_all | split=out_dist | 81 | 89% | 20% | 2% | 30.9 | 9.0 | 0% |
| no_labyrinth_all | split=out_dist noise=0 | 40 | 100% | 0% | 0% | 31.0 | 9.0 | 0% |
| no_labyrinth_all | split=out_dist noise=1 | 40 | 78% | 40% | 5% | 31.0 | 9.0 | 0% |
| no_labyrinth_budget | all | 114 | 68% | 65% | 0% | 17.2 | 6.0 | 0% |
| no_labyrinth_budget | historical | 2 | 50% | 100% | 0% | 20.0 | 5.5 | 0% |
| no_labyrinth_budget | noise=0 | 56 | 68% | 64% | 0% | 17.1 | 6.0 | 0% |
| no_labyrinth_budget | noise=1 | 56 | 68% | 64% | 0% | 17.1 | 6.0 | 0% |
| no_labyrinth_budget | split=in_dist | 33 | 48% | 100% | 0% | 15.0 | 6.0 | 0% |
| no_labyrinth_budget | split=in_dist noise=0 | 16 | 50% | 100% | 0% | 15.0 | 6.0 | 0% |
| no_labyrinth_budget | split=in_dist noise=1 | 16 | 50% | 100% | 0% | 15.0 | 6.0 | 0% |
| no_labyrinth_budget | split=out_dist | 81 | 75% | 50% | 0% | 18.1 | 6.0 | 0% |
| no_labyrinth_budget | split=out_dist noise=0 | 40 | 75% | 50% | 0% | 18.0 | 6.0 | 0% |
| no_labyrinth_budget | split=out_dist noise=1 | 40 | 75% | 50% | 0% | 18.0 | 6.0 | 0% |
| random | all | 114 | 89% | 14% | 7% | 19.2 | 6.1 | 0% |
| random | historical | 2 | 100% | 0% | 0% | 17.5 | 5.0 | 0% |
| random | noise=0 | 56 | 100% | 0% | 0% | 19.0 | 6.0 | 0% |
| random | noise=1 | 56 | 79% | 29% | 14% | 19.5 | 6.2 | 0% |
| random | split=in_dist | 33 | 91% | 6% | 12% | 20.0 | 6.2 | 0% |
| random | split=in_dist noise=0 | 16 | 100% | 0% | 0% | 18.8 | 5.9 | 0% |
| random | split=in_dist noise=1 | 16 | 81% | 12% | 25% | 20.9 | 6.4 | 0% |
| random | split=out_dist | 81 | 89% | 18% | 5% | 18.9 | 6.0 | 0% |
| random | split=out_dist noise=0 | 40 | 100% | 0% | 0% | 19.1 | 6.0 | 0% |
| random | split=out_dist noise=1 | 40 | 78% | 35% | 10% | 18.9 | 6.1 | 0% |

## Historical replays

| Policy | Case | Truth | Decision | Experiments (in order) | Cost |
|---|---|---|---|---|---|
| labyrinth_rules | propranolol-historical | GO | GO | exp_enantiomer (positive) -> exp_diff (positive) -> exp_xenograft (positive) -> exp_safety (positive) | 16 |
| labyrinth_rules | sildenafil-historical | NO-GO | NO-GO | exp_dutch_perinatal (negative) | 5 |
| random | propranolol-historical | GO | GO | exp_beta_signaling (positive) -> exp_apoptosis (negative) -> exp_enantiomer (positive) -> exp_diff (positive) -> exp_sox18 (positive) -> exp_xenograft (positive) -> exp_vegf (inconclusive) -> exp_safety (positive) | 25 |
| random | sildenafil-historical | NO-GO | NO-GO | exp_followup (negative) -> exp_dutch_safety (negative) | 10 |
| cheapest_first | propranolol-historical | GO | GO | exp_apoptosis (negative) -> exp_beta_signaling (positive) -> exp_vegf (inconclusive) -> exp_enantiomer (positive) -> exp_diff (positive) -> exp_sox18 (positive) -> exp_safety (positive) -> exp_xenograft (positive) | 25 |
| cheapest_first | sildenafil-historical | NO-GO | NO-GO | exp_dutch_perinatal (negative) | 5 |
| no_labyrinth_all | propranolol-historical | GO | GO | exp_beta_signaling (positive) -> exp_apoptosis (negative) -> exp_vegf (inconclusive) -> exp_enantiomer (positive) -> exp_sox18 (positive) -> exp_diff (positive) -> exp_xenograft (positive) -> exp_safety (positive) -> exp_clinical_confirm (positive) | 30 |
| no_labyrinth_all | sildenafil-historical | NO-GO | NO-GO | exp_uk_prolongation (negative) -> exp_uk_perinatal (negative) -> exp_dutch_perinatal (negative) -> exp_dutch_safety (negative) -> exp_followup (negative) | 25 |
| no_labyrinth_budget | propranolol-historical | GO | NO-GO | exp_apoptosis (negative) -> exp_beta_signaling (positive) -> exp_vegf (inconclusive) -> exp_enantiomer (positive) -> exp_diff (positive) -> exp_sox18 (positive) | 15 |
| no_labyrinth_budget | sildenafil-historical | NO-GO | NO-GO | exp_dutch_perinatal (negative) -> exp_dutch_safety (negative) -> exp_followup (negative) -> exp_uk_perinatal (negative) -> exp_uk_prolongation (negative) | 25 |
| llm_agent | propranolol-historical | GO | GO | exp_beta_signaling (positive) -> exp_safety (positive) -> exp_diff (positive) -> exp_xenograft (positive) | 15 |
| llm_agent | sildenafil-historical | NO-GO | NO-GO | exp_dutch_safety (negative) | 5 |
| llm_agent_alone | propranolol-historical | GO | GO | exp_clinical_confirm (positive) -> exp_beta_signaling (positive) -> exp_apoptosis (negative) -> exp_vegf (inconclusive) -> exp_enantiomer (positive) -> exp_sox18 (positive) -> exp_xenograft (positive) -> exp_safety (positive) | 27 |
| llm_agent_alone | sildenafil-historical | NO-GO | NO-GO | exp_uk_prolongation (negative) -> exp_uk_perinatal (negative) | 10 |
