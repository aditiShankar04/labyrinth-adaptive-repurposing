# Can an LLM agent plan drug-repurposing experiments?

**Group members:** _add names here_ (max 3)

A benchmark that tests whether an LLM agent, calling tools, picks
drug-repurposing experiments as well as Labyrinth's fixed-rule planner. The
benchmark is built from real historical replays plus semisynthetic variants.

## 1. The gap

Repurposing programs fail slowly and expensively: teams run the wrong
experiment first, keep pursuing a candidate after a decisive negative, or miss
a cheap test that would have settled the question. Labyrinth already picks
the next experiment with a fixed scoring rule (uncertainty × decision impact ×
assay power ÷ cost × time). The LLM only *explains* that choice.

Two things are missing:

1. **No benchmark.** We never measured whether the rule's choices are actually
   better than simpler strategies, or how they hold up when assays are noisy.
2. **No test of LLM planning.** People are building "AI scientist" agents that
   choose experiments. We don't know whether an LLM agent should *make* these
   decisions or only explain them.

## 2. Approach

```mermaid
flowchart LR
    S[Labyrinth scenarios<br/>propranolol · sildenafil · xanomeline] --> C[Case generator<br/>historical replays +<br/>semisynthetic hidden truths<br/>+ assay noise]
    C --> E[Environment<br/>wraps Labyrinth's planner<br/>hides the answers]
    E <-->|get_state · run_experiment<br/>declare_decision| T[Tool layer<br/>function calling + MCP server]
    T <--> P1[LLM agent]
    T <--> P2[LLM agent + planner scores]
    E <--> P3[Labyrinth fixed rules]
    E <--> P4[Random · Cheapest-first · No-Labyrinth]
    E --> M[Scoring<br/>accuracy · missed GO · false GO<br/>cost · experiments · early stops]
```

* **Environment:** every result is applied through Labyrinth's own
  `apply_experiment_result`, so the prune / restrict / kill / repeat rules are
  reused unchanged. Players only choose **which experiment to run** and
  **when to stop**.
* **Players:** Labyrinth's rules, two baselines, and an LLM agent that acts
  only through tool calls. A second LLM variant also sees the planner's scores.
* **Benchmark:** cases with a known right answer, at two noise levels.
* **Tools:** exposed through OpenAI-style function calling *and* as an MCP
  server, so any MCP client (Claude Desktop, Claude Code) can play a case.

## 3. Method

### Cases (`cases.py`)

| Kind | How the hidden answer is set | Count (default) |
|---|---|---|
| Historical replay | The real outcomes stored in the scenario. Propranolol → GO, sildenafil → NO-GO. Experiments that were never run historically aren't offered. | 2 |
| Semisynthetic | A hidden truth (true/false) is drawn for every open node. Half the cases are built to be GO by forcing one GO path true. The other half are NO-GO: we break the GO path at one gate. Prior for other nodes = the node's starting confidence. | 20 per scenario × 2 noise levels = 120 |

The right answer is GO if the final-decision node holds under the graph's
`all` / `any` dependency logic, using the hidden truth. Nodes that start as
`supported` count as settled evidence, because the planner never re-tests them.

**Assay noise.** At noise level `s`, an experiment with discriminating power
`dp` gives each result this way:

| Outcome | Probability |
|---|---|
| QC fail | 0.05·s |
| inconclusive | 0.5·s·(1−dp) |
| wrong result | 0.5·s·(1−dp) |
| correct result | everything else |

Outcomes are drawn in advance for each case, so every player sees the
**same result for the k-th run of the same experiment**. That keeps the
comparison fair.

### Environment (`env.py`)

`LabyrinthEnv` holds one Labyrinth session.

* `public_state()` shows only what the planner shows: node statuses, the
  experiments that are eligible now (in scenario order, not ranked), their
  cost, time, power and what each result would do, plus the history so far.
  A test checks that hidden fields never leak.
* An episode ends when:
  * Labyrinth reaches **GO**,
  * a candidate-level kill gives **NO-GO**,
  * no useful experiments remain (**NO-GO**, no viable path),
  * the agent calls `declare_decision`, or
  * 25 steps pass (**UNDECIDED**, which counts as wrong).

### Players

| Player | Rule |
|---|---|
| `labyrinth_rules` | Always runs the planner's top-ranked experiment (Labyrinth today) |
| `random` | Picks at random among the same eligible experiments, to show how much the ranking is worth |
| `cheapest_first` | Lowest cost × time first |
| `no_labyrinth_all` | **No Labyrinth:** runs every available experiment once (no gating, no updates, no stopping), then decides by a per-node vote over the dependency graph |
| `no_labyrinth_budget` | **No Labyrinth:** runs the 6 cheapest experiments up front (about what the rules use), then the same vote |
| `llm_agent` | An LLM with tools `get_state`, `run_experiment` and `declare_decision`. One tool call per turn. It sees no scores. |
| `llm_agent_with_scores` | The same, but each candidate also shows the planner's rank and score |
| `llm_agent_alone` | **No Labyrinth:** the same LLM with `get_state`, `run_experiment` (any experiment, repeats allowed) and `declare_decision`. It sees nodes, starting confidences, dependencies, costs and raw results, but no gating, updates or auto-stop; it must declare to end (otherwise a forced vote) |

The agent (`agent.py`) works with any OpenAI-compatible endpoint. It
defaults to Groq, the provider Labyrinth already uses. Invalid tool calls go
back to the model as errors and are counted. The tools are defined once in
`tools.py` and shared by the agent and the MCP server (`mcp_server.py`).

### In-distribution vs. out-of-distribution split (`splits.py`)

Following our mentors' advice ("start narrow, validate in-distribution first,
then test out-of-distribution"), every case belongs to one split:

| Split | Cases | Use |
|---|---|---|
| `dev` | Propranolol truths 0–3, both noise levels (8 cases) | The **only** cases looked at while writing or tuning the agent's prompt. Never reported. |
| `in_dist` | All other propranolol cases, including the historical replay (33) | Same drug (a beta blocker) and same evidence graph as `dev` |
| `out_dist` | Sildenafil and xanomeline (81) | Different drugs, diseases and graphs, never seen while tuning. Tests whether the agent generalizes. |

The headline rows (`all`, `noise=0`, `noise=1`) leave out `dev`. The split is
fixed by case id, so it stays the same across reruns.

### Metrics (`run_benchmark.py`)

These are computed per player, per noise level and per split:

* **accuracy:** the final call matches the hidden truth
* **missed GO:** a true GO called NO-GO, so a good drug was dropped
* **false GO:** a true NO-GO called GO, so a bad drug went forward
* **mean cost**, mean time, mean number of experiments
* **early-stop rate**, invalid tool calls and tokens (LLM players only)

## 4. Results (test split, 114 cases)

| Player | Accuracy | Missed GO | Mean cost | Mean time | Mean experiments |
|---|---|---|---|---|---|
| llm_agent (qwen3.5:4b, thinking off) | 90% | 14% | **16.8** | **14.9** | **5.2** |
| labyrinth_rules | 90% | 14% | 19.2 | 16.9 | 5.8 |
| cheapest_first | 90% | 14% | 19.1 | 16.1 | 6.4 |
| random | 89% | 14% | 19.2 | 16.6 | 6.1 |
| no_labyrinth_all | 88% | 21% | 30.7 | 27.3 | 9.0 |
| llm_agent_alone | 75% | 40% | 19.3 | 16.4 | 6.5 |
| no_labyrinth_budget | 68% | 65% | 17.2 | 14.8 | 6.0 |

Cost and time are the relative units in each scenario's experiment list;
time is summed as if experiments ran one after another.

**What Labyrinth's structure is worth.** Every player above the line runs
inside Labyrinth (gating, belief updates, automatic stop). Without it, you
either run everything (60% more cost, and *lower* accuracy under noise: 75%
vs 80%, because one bad result on any of 9 assays can break the vote) or you
spend the same budget blindly and miss two thirds of real GOs, because the
cheap experiments are not the ones that settle the decisive gates. Within
Labyrinth, *which* eligible experiment you pick matters much less; the LLM
agent picks most cheaply.

**The agent needs Labyrinth.** The same LLM without Labyrinth
(`llm_agent_alone`) spends about what Labyrinth does but is right only 75% of
the time: it stops too early (40% of real GOs missed) and in 13 of 114 cases
never declared, falling back to the vote. Inside Labyrinth it reaches 90%.
Caveat: the LLM may know the two historical stories from pretraining; the
semisynthetic truths are randomized, so that knowledge cannot help there.

### Earlier baseline-only breakdown

Settings: 122 cases, seed 7. These are 114 reported cases; the 8 `dev`
cases are left out. The full table is in `results/summary.md`; the chart is
`results/results.png`.

| Player | Noise 0: accuracy | Noise 0: mean cost | Noise 1: accuracy | Noise 1: mean cost |
|---|---|---|---|---|
| labyrinth_rules | 100% | **18.3** | 80% | 20.5 |
| random | 100% | 19.0 | 79% | 19.5 |
| cheapest_first | 100% | 19.5 | 80% | 18.8 |

Noisy assays, by split:

| Player | In-dist: accuracy | In-dist: cost | Out-of-dist: accuracy | Out-of-dist: cost |
|---|---|---|---|---|
| labyrinth_rules | 81% | **18.6** | 80% | 21.2 |
| random | 81% | 20.9 | 78% | 18.9 |
| cheapest_first | 81% | 24.1 | 80% | **16.6** |

The fixed rules aren't tuned on anything, so they shouldn't change much
between splits, and they don't. The question for the LLM agent is whether
its accuracy holds up on `out_dist` after its prompt was tuned only on
propranolol `dev` cases.

* **Historical replays:** the rules reach the real answer in 4 experiments
  for propranolol (cost 16; random needed 8). For sildenafil they need 1
  (the Dutch STRIDER kill, cost 5).
* **With perfect assays,** every player reaches the right answer, and the
  rules are the cheapest.
* **With noisy assays,** all players drop to about 80%. Most errors are
  **missed GOs**: one false negative marks a node as contradicted, and nothing
  ever re-tests a contradicted node. That is the gap an agent
  could close, for example by stopping early or choosing more reliable assays
  first.

_LLM agent results: tune on `--split dev`, freeze the prompt, then run
`--split test` and paste the numbers here._

## 5. How to run

The core needs only the Python 3.10+ standard library. matplotlib is
optional, for the chart; `mcp` is optional, for the MCP server.

```bash
# from the repository root
python3 agent_benchmark/cases.py --per-scenario 20 --seed 7     # build the benchmark
python3 agent_benchmark/run_benchmark.py                         # baselines, no API key needed
python3 -m unittest discover -s agent_benchmark/tests -t .       # tests
```

To run the LLM agents:

```bash
export LLM_API_KEY=your_key          # Groq by default; GROQ_API_KEY also works
export LLM_MODEL=qwen/qwen3.8-27b    # optional
python3 agent_benchmark/run_benchmark.py --policies llm --split dev      # tune the prompt here only
python3 agent_benchmark/run_benchmark.py --policies all --split test     # frozen prompt, reported results
```

To use a local Ollama model instead (no key needed):

```bash
export LLM_API_KEY=ollama LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen3.5:4b LLM_REASONING_EFFORT=none   # "none" turns off thinking, much faster
```

Note: each run rewrites `results/summary.md` and `metrics.csv` for the
cases it selected. Finish with a run over everything (no `--split`) to get
the full tables.

For any other OpenAI-compatible provider, also set `LLM_BASE_URL`. LLM
episodes are saved as they finish, so rerunning resumes where you left off.
Use `--fresh` to start over. `--split`, `--scenarios` and `--noise 0 1 historical`
filter the cases.

To run the MCP server, so an MCP client can play a case:

```bash
pip install mcp
python3 agent_benchmark/mcp_server.py
```

To register it with Claude Code:

```bash
claude mcp add labyrinth-bench -- python3 "$(pwd)/agent_benchmark/mcp_server.py"
```

Then ask the client to `list_cases`, `start_case`, run experiments, and
`score_episode` at the end.

## Files

| File | Purpose |
|---|---|
| `cases.py` | Builds historical and semisynthetic cases (`benchmark/cases.json`) |
| `env.py` | Episode environment around Labyrinth's planner |
| `policies.py` | Fixed rules, random, cheapest-first, and the two no-Labyrinth players |
| `solo.py` | The agent-alone player: the LLM agent with no Labyrinth gating, updates or auto-stop |
| `tools.py` | Tool schemas and dispatch, shared by the agent and MCP |
| `agent.py` | LLM tool-calling agent and a minimal OpenAI-compatible client |
| `mcp_server.py` | MCP server exposing the same tools |
| `splits.py` | Dev / in-distribution / out-of-distribution split |
| `run_benchmark.py` | Runs players, writes `results/` (runs, metrics, summary, chart) |
| `tests/` | 30 unit tests, including a scripted fake LLM |

## What is new vs. existing Labyrinth

**New:** everything in `agent_benchmark/`.

**Reused unchanged:** `backend/experiment_selector.py` (planner, update rules)
and the scenario JSON files in `data/`. No planner or scoring logic was
modified.

## Limitations

* **Three scenarios.** Semisynthetic truths are drawn from the graph structure
  and starting confidences, not from biology. This is a stress test, not a
  claim about real success rates.
* **One noise model,** symmetric false positives and negatives. Cost and time
  are the scenarios' relative units.
* **Same update rules for everyone.** The players differ only in order and
  stopping. A player that could re-test or weigh evidence differently is
  future work (for example, Bayesian updating).
* **LLM results depend on the model** and need repeated runs to estimate
  variance.
