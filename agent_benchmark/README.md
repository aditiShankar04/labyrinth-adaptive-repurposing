# Does Labyrinth actually help? An agent benchmark

**Team:** Aditi Shankar, Annie Lin, Awani Gadre, Olivia Lu, Anisha Jaiswal

This folder holds Project 2: a benchmark that tests whether Labyrinth's
machinery (its evidence map, update rules and automatic stop) actually helps
people, simple rules, or an AI agent reach the right GO / NO-GO decision for
a repurposed drug, and at what cost.

**The one-paragraph version.** Labyrinth breaks the question "should this
drug move forward for this disease?" into a **map** of smaller yes-or-no
steps. It only allows an experiment once the steps before it are proven,
updates the map after every lab result, and calls **GO** or **NO-GO** once
the answer is clear. We built **122 cases where we secretly know the right
answer**, turned Labyrinth into a **game** that different "players" can play,
and scored every player on **getting the right answer** and on **how much lab
cost and time it spent**.

**Headline results (114 test cases).**

* Labyrinth gets the **same accuracy as running every experiment for about
  37% less cost and time** (88% vs 90% right is a statistical tie; the cost
  saving is not).
* The same small AI agent is **75% right on its own and 90% right inside
  Labyrinth**. It needs Labyrinth.
* Inside Labyrinth, *which* experiment you pick barely changes accuracy
  (even random picks score 89%). The AI picker is about **12% cheaper** than
  Labyrinth's own formula, mainly because of a blind spot in the formula
  (section 8).

---

## 1. What Labyrinth is

Everything in this section is `backend/experiment_selector.py`, which this
project **never modifies**.

### The map

Each drug-disease pair is a *scenario* file in `data/`: a small graph of
**nodes** (scientific questions) and **experiments**.

* A **node** is a question such as "does the drug hit its target?", "does it
  work in cells?", "in animals?", "is it safe?". Each node has a starting
  *status* (`supported`, `contradicted`, `uncertain`, `unexplored`) and a
  *confidence* between 0 and 1.
* Nodes **depend** on each other ("works in animals" depends on "works in
  cells"), with **`all`** logic (every prerequisite must hold) or **`any`**
  logic (one is enough).
* One special node, **`viability`**, is the final decision. It is GO when its
  prerequisites are supported.
* An **experiment** tests one node. It has a **cost** and a **time** (relative
  numbers written by the scenario author, not dollars and not computer time),
  a **discriminating power** `dp` from 0 to 1 (how reliable the assay is),
  and rules for what a negative or inconclusive result does.

### The three scenarios

| | Propranolol | Sildenafil | Xanomeline + trospium (KarXT) |
|---|---|---|---|
| Original use | blood pressure / heart (beta blocker) | erectile dysfunction / lung hypertension | schizophrenia |
| New disease | infantile hemangioma (a blood-vessel tumor in babies) | severe early-onset fetal growth restriction | Parkinson's disease psychosis |
| Map size | 10 nodes, 9 experiments | 7 nodes, 7 experiments | 13 nodes, 11 experiments |
| What really happened | **worked** (GO) | **stopped** by the Dutch STRIDER trial (NO-GO) | open question, so no historical case |
| What the map stresses | several competing mechanisms (`any` logic) | one decisive trial can end everything | many safety checks that must all pass |

### Labyrinth's three jobs (the "referee")

1. **Gating.** An experiment is *eligible* only if its node is not settled
   yet, its prerequisites are supported (per `all` / `any`), and it can still
   change the final decision.
2. **Updating.** After a real result (`update_node_from_result_in_state`):
   * **positive** → node becomes `supported`, confidence +0.5
   * **negative** → depends on the experiment's `negative_action`:
     * `prune`: node becomes `contradicted`
     * `kill` with scope `candidate`: the whole drug is NO-GO immediately
     * `reprioritize`: confidence −0.2, path stays open, experiment is done
     * `more_evidence`: nothing changes, experiment is done
     * `repeat_or_prune` / `repeat_or_kill`: needs **two negatives in a row**
       (QC pass) before acting
     * anything else, including `restrict`: node becomes `contradicted`
   * **inconclusive** → usually "repeat this experiment"
   * **failed QC** → result ignored, experiment must be repeated
3. **Stopping.** The episode ends on its own at **GO** (all prerequisites of
   the final node supported), at a candidate **kill** (NO-GO), or when **no
   useful experiment remains** (NO-GO: every path to GO is closed).

### Labyrinth's picker (the scoring formula)

Among eligible experiments, Labyrinth ranks by

```
score = uncertainty × marginal decision impact × discriminating power ÷ (cost × time)
```

* **uncertainty** = 1 − the node's confidence
* **marginal decision impact**: imagine the experiment coming back positive,
  then negative (`apply_hypothetical_result`), and compare the two maps. It
  is the average of (a) the share of nodes whose reachability changes,
  excluding the tested node, (b) the share of useful experiments that change,
  and (c) whether GO is still reachable. In words: "how differently would the
  map look depending on this result?"
* If every score is 0, a fallback order based on each experiment's role on
  the path to GO is used.

The **referee** (jobs 1 to 3) and the **picker** (the formula) are separate.
The benchmark tests them separately.

---

## 2. Cases with a known right answer (`cases.py`)

You can't score a planner on a real new drug, because nobody knows the answer
for years. So there are two kinds of case.

### Historical replays (2 cases)

Propranolol (answer **GO**) and sildenafil (answer **NO-GO**), from the real
outcomes stored in the scenario files. Each experiment returns the result that
actually happened (`positive_with_restrictions` counts as positive).
Experiments that were never run in real life are marked *unavailable*. Each
experiment has exactly one stored outcome, so repeating it returns the same
real result.

### Semisynthetic cases (120 cases)

"Semi" because the map is real but the hidden truth is generated.

1. **Draw a hidden truth for every node.** Nodes that some experiment can
   test are true with probability equal to their starting confidence (the
   prior). Nodes no experiment can test, or that start settled, keep their
   starting status.
2. **Balance GO and NO-GO.** Even-numbered cases are made **GO** by forcing
   one full path to GO true (at an `any` node, one branch is picked at
   random). Odd-numbered cases are made **NO-GO**: force that path true, then
   set nodes on it to false in random order until the answer flips (usually
   one node, sometimes two).
3. **Compute the right answer.** A node *holds* if it is true **and** its
   prerequisites hold under `all` / `any`. GO means the final node holds
   (`true_decision`).
4. **Simulate noisy lab results.** For an experiment with power `dp` at noise
   level `s`:

   | Outcome | Probability |
   |---|---|
   | QC fail (result ignored) | 0.05·s |
   | inconclusive | 0.5·s·(1−dp) |
   | **wrong** result | 0.5·s·(1−dp) |
   | correct result | everything else |

   `s = 0` means perfect assays. `s = 1` is the realistic level: with
   `dp = 0.8`, a result is wrong 10% of the time and inconclusive 10%.
5. **Pre-draw results.** Each experiment gets **6** outcomes drawn in advance,
   and the k-th run of an experiment always returns the k-th outcome (after 6
   runs, the 6th is reused). Every player therefore sees the **same result for
   the same experiment**, so differences between players come from strategy,
   not luck (common random numbers).
   * Why 6: it is a cap, not a tuned number. Labyrinth's rules need at most
     about 4 runs of one experiment (QC fail, inconclusive, then two
     negatives). In the reported runs, the cap was passed in 1 case each for
     `labyrinth_rules` and `cheapest_first` (7 runs) and in 4 cases for
     `llm_agent_alone` (up to 12 runs).

**Counts.** 3 scenarios × 20 hidden truths × 2 noise levels = 120, plus 2
historical = **122 cases** (seed 7). Each hidden truth is used at **both**
noise levels, so noise 0 and noise 1 are paired versions of the same world.
GO and NO-GO are exactly 50 / 50.

---

## 3. Keeping the test honest: the split (`splits.py`)

| Split | Cases | Role |
|---|---|---|
| `dev` | 8: propranolol truths 0–3, both noise levels | Practice cases for **checking** the AI's prompt. **Never reported.** |
| `in_dist` | 33: the other propranolol cases, including its historical replay | Same drug and map as `dev` |
| `out_dist` | 81: sildenafil and xanomeline | Different drugs, diseases and maps, never seen during the prompt check |
| `test` | **114** = `in_dist` + `out_dist` | All reported results |

**How the prompt was actually handled.** The `llm_agent` prompt was written
once and run once on the 8 `dev` cases (8 / 8 right, mean cost 14.6 vs 16.5
for Labyrinth's formula). It was **not edited after that**, then the 114 test
cases were run. The `llm_agent_alone` prompt was written once and run straight
on the test cases. Both prompts are in `agent.py` (`SYSTEM_PROMPT`) and
`solo.py` (`SOLO_SYSTEM_PROMPT`).

---

## 4. The game (`env.py`, `tools.py`)

`LabyrinthEnv` wraps one case. It creates a real Labyrinth session from the
scenario. When a player runs an experiment, the environment takes the next
pre-drawn result, passes it through Labyrinth's real `apply_experiment_result`,
adds the cost and time, and logs the step. **The only new logic is where
results come from.**

A player has three tools, also exposed over MCP in `mcp_server.py`:

* `get_state`: the map (statuses and confidences), the eligible experiments
  with cost, time, power and what each result would do, past results and
  spending
* `run_experiment(id)`: run one eligible experiment
* `declare_decision(GO | NO-GO, reason)`: stop early and commit

**A player never sees** the hidden truths, the pre-drawn results, the right
answer, the scenario's historical fields (Labyrinth strips them too), or
Labyrinth's scores (unless the `llm_scores` variant is used, which is not in
the reported results). Experiments are listed in file order, not ranked order,
so an AI can't copy the formula from the list order.

An episode ends when Labyrinth stops, the player declares, or **25
experiments** have been run. Ending with no decision gives `UNDECIDED`, which
counts as wrong (this never happened in the reported results).

```mermaid
flowchart LR
    S[Scenarios<br/>propranolol · sildenafil · xanomeline] --> C[Case generator<br/>historical replays +<br/>hidden truths + assay noise]
    C --> E[Environment<br/>real Labyrinth session<br/>hides the answers]
    E <-->|get_state · run_experiment<br/>declare_decision| T[Tools<br/>function calling + MCP]
    T <--> P1[AI agent + Labyrinth]
    E <--> P2[Labyrinth's pick · Random · Cheapest-first]
    E <--> P3[No Labyrinth: run everything · fixed budget · AI agent alone]
    E --> M[Scoring<br/>accuracy · missed GO · false GO<br/>cost · time · experiments]
```

**For an ML audience, this is a POMDP.** The hidden state is the true node
values; observations are noisy lab results; actions are "run experiment X" or
"declare"; transitions are Labyrinth's update rules; a natural reward is
(right answer) − λ·(cost). No player is *trained* on that reward yet (see
section 10).

---

## 5. The players

**Inside Labyrinth.** Labyrinth gates, updates and stops. The player only picks.

| Player | How it picks | Uses the scoring formula? |
|---|---|---|
| `labyrinth_rules` | always Labyrinth's top-ranked experiment | ✅ |
| `random` | uniformly at random among eligible experiments (seeded per case) | ❌ |
| `cheapest_first` | lowest cost × time | ❌ |
| `llm_agent` | an AI agent picks (it sees no scores) and may also stop early | ❌ |

**Without Labyrinth.** No gating, no updates, no automatic stop
(`env.run_unchecked`).

| Player | How it decides |
|---|---|
| `no_labyrinth_all` | runs every available experiment once, then votes |
| `no_labyrinth_budget` | runs the 6 cheapest experiments (about what the rules use), then votes |
| `llm_agent_alone` | the same AI with no Labyrinth (`solo.py`) |

* **The vote** (`policies.vote_decision`). Each node gets the majority of its
  positive vs negative results (QC fails and inconclusive results ignored).
  Settled nodes keep their starting status. Ties or missing evidence fall
  back to "starting confidence ≥ 0.5 means true". Those estimates are fed
  through **the same `true_decision` logic used to define the right answer**,
  which gives these baselines their best possible shot.
* **The AI.** Qwen 3.5, 4 billion parameters, run locally through Ollama,
  temperature 0, "thinking" off, one tool call per turn, at most 55 turns.
  Older state snapshots are trimmed from the conversation to keep the context
  small. The client (`agent.py`) works with any OpenAI-compatible endpoint.
* **The AI alone** sees the same map with *starting* statuses and
  confidences, every experiment with cost, time and power, raw results and
  spending. It can run any experiment at any time, including repeats. Nothing
  updates the map and nothing stops the game: it must declare. If it never
  declares, the same vote decides and the run is marked `forced_vote`.
* **Known difference between the two AI versions:** the AI alone is not shown
  each experiment's "what a negative does" rule; the AI inside Labyrinth is.

---

## 6. Scoring (`run_benchmark.py`)

Per player, overall and by split and noise level:

* **accuracy**: decision equals the hidden truth
* **missed GO**: share of true-GO cases not called GO (a good drug dropped)
* **false GO**: share of true-NO-GO cases called GO (a bad drug advanced)
* **mean cost**, **mean time** (summed as if experiments ran one after
  another), **mean number of experiments**
* AI only: early-stop rate, invalid tool calls, tokens

Every run is saved in `results/runs.jsonl`. Tables are in
`results/summary.md` and `results/metrics.csv`; the chart is
`results/results.png`.

---

## 7. Results (test split: 114 cases, 57 true GO, 57 true NO-GO)

| Player | Right | Missed GO | False GO | Cost | Time | Experiments |
|---|---|---|---|---|---|---|
| Agent + Labyrinth (`llm_agent`) | 90% | 14% | 5% | **16.8** | **14.9** | 5.2 |
| Labyrinth's pick (`labyrinth_rules`) | 90% | 14% | 5% | 19.2 | 16.9 | 5.8 |
| Cheapest first | 90% | 14% | 5% | 19.1 | 16.1 | 6.4 |
| Random | 89% | 14% | 7% | 19.2 | 16.6 | 6.1 |
| Run everything (`no_labyrinth_all`) | 88% | 21% | 4% | 30.7 | 27.3 | 9.0 |
| Agent alone (`llm_agent_alone`) | 75% | 40% | 11% | 19.3 | 16.4 | 6.5 |
| Fixed budget (`no_labyrinth_budget`) | 68% | 65% | 0% | 17.2 | 14.8 | 6.0 |

**By noise level.** With perfect assays, every player inside Labyrinth and
"run everything" are **100%** right. With noise: Labyrinth players 79–80%,
run everything 75%, agent alone 64% (84% even with perfect assays).

**By split.** The AI inside Labyrinth is 91% right on `in_dist` and 90% on
`out_dist`, so it holds up on drugs it never saw.

**Paired statistics.** Every player plays the same 114 cases. Accuracy uses
McNemar's exact test on the cases each player alone gets right; cost uses a
bootstrap 95% CI on the per-case difference.

| Comparison | Right only in first | Right only in second | p | Cost difference (95% CI) |
|---|---|---|---|---|
| Labyrinth's pick vs run everything | 5 | 2 | 0.45 (accuracy tie) | **−11.5** (−12.7 to −10.1) |
| Agent + Labyrinth vs agent alone | 18 | 0 | **0.000008** | −2.5 (−4.6 to −0.3) |
| Agent + Labyrinth vs Labyrinth's pick | 0 | 0 | 1 (same cases right) | **−2.4** (−3.8 to −1.0) |
| Random vs Labyrinth's pick | 0 | 1 | 1 | 0.0 (−1.6 to 1.6) |

### What the results mean

1. **The referee is worth it.** Labyrinth matches running everything on
   accuracy for about 37% less cost and time.
2. **The AI needs Labyrinth.** Alone, it stopped too early (40% of real GOs
   missed). Its own declarations were right 72 of 101 times. In 13 cases it
   never declared, and the fallback vote happened to be right in all 13.
   Inside Labyrinth it reaches 90%.
3. **Inside Labyrinth, the picker barely changes accuracy.** All the
   Labyrinth players get almost exactly the same cases right. Errors come
   from bad lab results combined with the update rules, not from which
   experiment was picked. The picker changes the bill: the AI is about 12%
   cheaper than the formula, and the formula is no cheaper than random
   overall. The formula does win on the real cases (below).
4. **Why noise hurts everyone inside Labyrinth.** A single wrong negative on
   a `prune` or `kill` experiment closes the path for good, and nobody
   re-tests it. That is most of the missed GOs.
5. **Why running everything isn't more accurate.** More experiments means
   more chances for one wrong result to flip a node in the vote.

### The two real cases

| Player | Propranolol (GO) | Sildenafil (NO-GO) |
|---|---|---|
| Labyrinth's pick | 4 experiments, cost 16 | 1 experiment, cost 5 (the Dutch trial kill) |
| Agent + Labyrinth | 4, cost 15 | 1, cost 5 |
| Random | 8, cost 25 | 2, cost 10 |
| Agent alone | 8, cost 27 | 2, cost 10 |
| Run everything | 7, cost 30 | 5, cost 25 |

Every player got both real cases right, except the fixed budget, which
dropped propranolol.

### Computer cost per case

| Player | Computer cost |
|---|---|
| Rule players | about 0.1 s on a laptop, no AI |
| Agent + Labyrinth | about 24k tokens over 7 turns |
| Agent alone | about 55k tokens over 15 turns |

---

## 8. Why the AI was cheaper than Labyrinth's formula

Most of the AI's saving was **not** the AI being clever about biology. It came
from a blind spot in the formula.

* **Where the saving came from.** 81% of the total saving was in xanomeline
  cases, 16% in propranolol, 3% in sildenafil. Only 13% came from cases where
  the AI stopped early on its own.
* **The blind spot.** Some experiments are cheap deal-breaker checks whose
  negative rule is `restrict`: in xanomeline, drug levels (`exp_pk_modeling`,
  cost 1), a heart-rhythm test (`exp_herg`), a drug-interaction test
  (`exp_ddi`) and a Parkinson's safety study; in propranolol, the safety test.
  * When **scoring**, the formula imagines a negative `restrict` result as
    "still viable, just restricted", so it predicts the result changes
    nothing: impact 0, score 0, ranked **last**.
  * When a **real** result arrives, a negative marks the node `contradicted`,
    which ends the drug as NO-GO.
  * So the formula walks the whole expensive path first and runs the cost-1
    check that can end everything last.
* **What the AI did.** It sees each experiment's cost and "if negative" rule,
  and often ran those cheap deal-breakers early. Example
  (`xanomeline-syn14-noise1`, true answer GO): the formula ran 10 experiments
  (cost 33) and its last one, `exp_pk_modeling`, came back negative; the AI ran
  `exp_pk_modeling` 4th (cost 7) and got the same negative. Both were wrong
  (the negative was a noisy false result). The AI was wrong more cheaply,
  which is why the two players get exactly the same cases right but different
  bills.
* **Smaller effects.** In propranolol the AI usually started with a cheaper
  first experiment (cost 2 vs 3). In sildenafil the formula re-ran
  experiments far more (38 repeat runs vs 6), because Labyrinth puts a pending
  repeat first. The AI's 8 early declarations saved 36 in total and were 7 / 8
  right. It is also not just cheapest-first: that player costs 19.1.
* **Implication for Labyrinth.** Making the formula's imagined `restrict`
  result match the real update should recover much of this saving without any
  AI. This project does not change the planner, so that is a recommendation,
  not something tested here.

---

## 9. Leakage checks

* **Code.** Hidden fields are stripped twice: by Labyrinth's own sanitizer and
  by `env.public_state`. Tests check that the agent-alone state contains no
  hidden keys.
* **The "goal" sentence.** The propranolol scenario's goal text ("Test whether
  the planner reaches the known GO outcome…") hinted at the answer. It has been
  removed from what players see. `llm_agent` was shown it during its run, but
  it never declared early on any propranolol case, so Labyrinth's automatic
  stop decided every one of them and the hint could not change a result. (In
  the semisynthetic cases, half the propranolol answers are NO-GO, so the hint
  would have misled anyway.)
* **Pretraining.** The AI may know the real propranolol and sildenafil stories.
  That can only affect the 2 historical cases. In the 112 semisynthetic cases
  the truth is randomized, so memory cannot help.

---

## 10. Limitations

1. **Truth comes from Labyrinth's own map.** We measure the value of gating,
   updates and stopping, not whether the map is biologically correct. Only 2
   real cases check that.
2. **One noise model.** Each result is wrong independently, with probability
   tied to `dp`. Real assay errors can be correlated.
3. **Cost and time are author-assigned relative units.** Time assumes one lab
   running experiments in order.
4. **Cases are not fully independent.** Each hidden truth appears at 2 noise
   levels and 20 truths share each map. The p-values treat cases as
   independent, so they are slightly optimistic.
5. **One AI run per case at temperature 0**, so there is no estimate of
   run-to-run variance. The AI is a small model with an unedited prompt; a
   bigger model might do better on its own.
6. **The two AI versions see slightly different information** (section 5).
7. **Formula vs update mismatch for `restrict`** (section 8). The benchmark
   uses the real update.
8. **Nobody re-tests a negative** unless the experiment is `repeat_or_*`. That
   is the main source of errors and the clearest next fix for Labyrinth.

## 11. Next steps

* **Reinforcement learning.** The benchmark is already an RL environment
  (state, actions, transitions, reward = right answer − λ·cost). Train a
  policy on semisynthetic cases and test it on held-out drugs, as the split
  does now.
* **Re-test suspicious negatives.** This targets the main error.
* **Fix the `restrict` scoring blind spot** in the formula.
* **Add more historical cases**, the only check against biological reality.
* **Run a larger AI model**, including on its own, to see whether the gap
  closes.

---

## 12. How to run

The core needs only the Python 3.10+ standard library. matplotlib is optional
(for the chart); `mcp` is optional (for the MCP server).

```bash
# from the repository root
python3 agent_benchmark/cases.py --per-scenario 20 --seed 7     # build the benchmark
python3 agent_benchmark/run_benchmark.py                         # rule players, no API key needed
python3 -m unittest discover -s agent_benchmark/tests -t .       # tests
```

AI players, with a local Ollama model (as used for the reported results):

```bash
export LLM_API_KEY=ollama LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen3.5:4b LLM_REASONING_EFFORT=none   # "none" turns thinking off
python3 agent_benchmark/run_benchmark.py --policies llm --split dev      # prompt check only
python3 agent_benchmark/run_benchmark.py --policies rules random cheapest no_labyrinth_all no_labyrinth_budget llm llm_alone --split test
```

Any other OpenAI-compatible provider works too: set `LLM_API_KEY`,
`LLM_MODEL` and `LLM_BASE_URL` (Groq is the default endpoint).

* Episodes are saved to `results/runs.jsonl` as they finish, so rerunning
  resumes where it left off. `--fresh` starts over and **wipes** that file.
* `--split`, `--scenarios` and `--noise 0 1 historical` filter the cases.
* Each run rewrites `results/summary.md` and `metrics.csv` for the cases it
  selected.

MCP server, so any MCP client can play a case:

```bash
pip install mcp
python3 agent_benchmark/mcp_server.py
claude mcp add labyrinth-bench -- python3 "$(pwd)/agent_benchmark/mcp_server.py"   # register with Claude Code
```

Then ask the client to `list_cases`, `start_case`, run experiments, and
`score_episode` at the end.

## 13. Files

| File | Purpose |
|---|---|
| `cases.py` | Builds historical and semisynthetic cases (`benchmark/cases.json`) |
| `env.py` | The game: one episode around a real Labyrinth session |
| `tools.py` | The three tools, shared by the AI agent and MCP |
| `mcp_server.py` | MCP server exposing the same tools |
| `policies.py` | Labyrinth's pick, random, cheapest-first, the two no-Labyrinth rule players and the vote |
| `agent.py` | The AI agent inside Labyrinth and a minimal OpenAI-compatible client |
| `solo.py` | The AI agent alone: no gating, updates or automatic stop |
| `splits.py` | `dev` / `in_dist` / `out_dist` |
| `run_benchmark.py` | Runs players and writes `results/` |
| `tests/` | 30 unit tests, including a scripted fake LLM |
| `EXPLAINER.md`, `PROJECT_PLAN.md` | Earlier plain-language notes and plan |

**New vs existing Labyrinth.** New: everything in `agent_benchmark/`. Reused
unchanged: `backend/experiment_selector.py` (planner, update rules) and the
scenario files in `data/`. No planner or scoring logic was modified.
