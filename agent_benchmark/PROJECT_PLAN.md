# Project 2 Plan: Can an AI Pick Lab Tests as Well as Labyrinth?

**The question:** Labyrinth uses fixed rules to choose which experiment to run next. Can an AI agent (an LLM) make those choices as well, or better?

**Due:** Wed Dec 16. A 5-minute presentation on the last day of class.
**Code:** the `agent_benchmark/` folder, on branch `olivia/agent-benchmark`

---

## What's already done

| Piece | What it is | File |
|---|---|---|
| **Practice cases** | 122 test cases. 2 are real history (propranolol = GO, sildenafil = NO-GO). 120 are made-up variations with hidden right answers. Each made-up case is played twice: once with perfect lab tests, once with "noisy" tests that sometimes give wrong or unclear results. | `cases.py` |
| **Game board** | Lets a player run tests on a case. It uses labyrinth's real rules to update the evidence, unchanged. | `env.py` |
| **Players** | 1. Labyrinth's rules<br>2. Random picks<br>3. Cheapest test first<br>4. An AI agent that plays by calling tools ("run this test", "I decide GO") | `policies.py`, `agent.py` |
| **MCP server** | The same tools, offered so any AI app that supports MCP can play | `mcp_server.py` |
| **Scorekeeper** | Measures: Was the final answer right? Did it wrongly drop a good drug (missed GO)? Did it wrongly push a bad drug (false GO)? How much did it spend, and how many tests? Outputs a table and a chart. | `run_benchmark.py` |
| **Train/test split** | **Dev:** 8 propranolol cases, the only ones used to check the AI's instructions.<br>**In-distribution:** the other propranolol cases (same drug and graph).<br>**Out-of-distribution:** sildenafil and xanomeline (new drugs the AI never saw during the prompt check). Dev cases never count in the reported results. | `splits.py` |
| **Tests** | 24 automated checks, all passing | `tests/` |
| **README** | First draft written | `README.md` |

### Results so far (no AI yet)
- **Perfect lab tests:** every player gets 100% right. Labyrinth's rules spend the least.
- **Noisy lab tests:** every player drops to about 80% right. Most mistakes are dropping drugs that should have been GO.
- **By split:** labyrinth's rules score about the same on propranolol (81%) and on the new drugs (80%). That's expected, since they have nothing to tune. The real test is whether the AI holds up on the new drugs.

### AI agent so far
- It runs on the local model already installed (`qwen3.5:4b` in Ollama) and got both real-history cases right.
- Turning off the model's "thinking" (`LLM_REASONING_EFFORT=none`) makes it much faster: under 1 second per move instead of about 16.
- It **has not been run on all 120 cases yet.**

---

## What's left to do

1. **Adjust the AI's instructions on the dev cases only** (`--split dev`), then lock them.
2. **Run the AI on the test cases** (`--split test`), in up to 4 versions:
   - thinking on vs. off
   - with vs. without seeing labyrinth's scores
   - optionally a bigger model (Groq, or an 8B local model) for comparison
3. **Run each version about 3 times.** AI answers vary, so this shows how consistent it is.
4. **Compare propranolol vs. new drugs.** Does the AI's accuracy drop out of distribution?
5. **Look at the AI's mistakes.** For each wrong case: did it stop too early, pick bad tests, or try invalid moves?
6. **Optional extra:** let the AI re-run a test after a suspicious negative result. Labyrinth's rules can't do this, and it's why they miss good drugs.
7. **Finish the README:** final results, group names, the chart, and what's new vs. what labyrinth already had.
8. **Slides and demo:** problem → approach → demo → results → limits. Pre-record the demo as a backup.
9. **Submit:** test that it runs on a fresh computer, merge into `main`, post the link on Canvas.

---

## Who does what

| | **Person A: runs the AI** | **Person B: measures and presents** |
|---|---|---|
| **In charge of** | `agent.py`, `tools.py`, `mcp_server.py` | `run_benchmark.py`, `results/`, the README, slides |
| **Tasks** | Run every AI version; adjust the AI's instructions using only a few practice cases; set up the models (Ollama, Groq); build the optional re-test feature; record the demo | Do the repeated runs and scoring; make the charts; study the AI's mistakes; write the results and limits in the README; build the slides |
| **Gives the other person** | The raw results file (`runs.jsonl`) for each AI version | The results table and 2–3 example cases for the talk |

**Keep it fair:** only adjust the AI's instructions using the 8 dev cases, then lock them before the final runs. The code already leaves dev cases out of the reported results. Otherwise the AI looks better than it really is.

---

## The result we're aiming for

> "With noisy tests, the AI agent was X% right on propranolol and Y% on drugs it never saw during the prompt check. Labyrinth's rules were 80% right at cost 20.5."

Either outcome answers the real question: **should an AI make these decisions, or only explain them?**
