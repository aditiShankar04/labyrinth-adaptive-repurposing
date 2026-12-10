# Project 2, Explained Simply

## 1. The starting point

**Labyrinth** helps scientists decide whether an old drug is worth testing for a new disease. It has:

- an **evidence map** of the scientific questions (does the drug hit the target, is it safe, does it work in animals) and how they depend on each other
- **rules** for what a result means (a positive supports a question, a negative can prune a branch or kill the drug)
- a **formula** that picks which experiment to run next, favoring tests that are informative and cheap

**The problem:** nobody ever checked whether that formula actually makes good choices.

## 2. The question

**Can an AI agent pick experiments as well as labyrinth's formula, or better?** And should an AI *make* these decisions, or only *explain* them?

## 3. What we built: a game for testing strategies

Think of it as a board game where each player tries to reach the right GO/NO-GO answer while spending as little as possible.

**The game board.** Each case has a **hidden right answer**. A player runs experiments one at a time and sees each result. Labyrinth's own rules update the evidence after every result. The game ends when the answer is GO, the drug is killed, nothing useful is left, or the player decides to stop.

**The cases (122 total):**

- **2 real cases from history:** propranolol for infant hemangioma really worked (GO), and sildenafil for fetal growth restriction really failed (NO-GO)
- **120 made-up cases** built on the propranolol, sildenafil and xanomeline maps: half GO, half NO-GO
- Each made-up case is played twice: once with **perfect lab tests**, and once with **noisy tests** that are sometimes wrong, unclear, or fail quality control

**The players:**

1. labyrinth's formula
2. random picks
3. cheapest test first
4. an **AI agent** (an LLM) that plays by calling tools: "show me the state," "run this experiment," "I declare GO"
5. the same AI, also shown labyrinth's scores

**The scorekeeper** measures:

- Was the final answer right?
- Did it wrongly drop a good drug (missed GO)?
- Did it wrongly push a bad drug forward (false GO)?
- How much did it spend, and how many experiments did it run?

**The MCP server** offers the same tools to any AI app, so another AI system (Claude, for example) can also play.

## 4. Is the game fair? Checks we ran

- With perfect tests, every player gets every case right. So the answer key agrees with labyrinth's logic.
- On the real history, labyrinth reaches the real outcomes (GO and NO-GO).
- Players can never see the hidden answers. A test checks this.
- Every player gets the same result for the same experiment.
- 24 automated tests, all passing.

**The honest limit:** the made-up cases are a **stress test**, not real biology. The hidden truths come from the map, and the noise is a guess. The goal is to compare strategies, not to predict real drug programs.

## 5. Results so far (non-AI players)

- **Perfect tests:** everyone is 100% right. **Labyrinth spends the least** (18.3 vs. 19.0 random).
- **Noisy tests:** everyone drops to about **80%**. Labyrinth barely beats random (79%).
- **Why:** one wrong negative result marks a question as false, and **nothing ever re-tests it.** Most errors are good drugs being dropped.
- **On the real history:** labyrinth needs 4 tests for propranolol (random needed 8) and 1 for sildenafil.

## 6. The AI agent so far

- It runs on a **local model**, `qwen3.5:4b` in Ollama, with no API key needed.
- It got **both real cases right**.
- Turning off the model's "thinking" makes each move much faster: under 1 second instead of about 16.
- **It hasn't been run on all the cases yet.** That's the main thing left.

## 7. The split our mentors suggested

Our mentors said: start narrow, test on familiar cases first, then on new ones. So the cases are divided:

- **Dev (8 propranolol cases):** the only cases we can use to adjust the AI's instructions. They're never counted in the results.
- **In-distribution:** the other propranolol cases. Same drug, same map.
- **Out-of-distribution:** sildenafil and xanomeline. New drugs the AI never saw during the prompt check.

This answers a second question: **does the AI still do well on drugs it has never seen?**

## 8. How each outcome would be judged

We set the rules in advance:

1. **Accuracy comes first.** Within 5 points counts as a tie.
2. **If accuracy is tied, the cheaper player wins.**
3. **If both are tied, labyrinth wins,** because its choices are easier to explain.

Every outcome still says something useful:

- **The AI wins:** labyrinth becomes the platform an AI runs on.
- **They tie:** labyrinth's formula is validated.
- **The AI loses:** keep the AI as the explainer.
- **Only the AI with labyrinth's scores wins:** use both together.

## 9. Why labyrinth still matters

The AI only replaces **the formula**. It still uses labyrinth's map and rules, and labyrinth still records why each decision was made. In the talk, this is also **the simulator our mentors described for RL**: a place where any strategy can be trained and tested, before moving on to real lab data later.

## 10. What's left

1. Adjust the AI's instructions on the dev cases, then lock them.
2. Run the AI on the test cases (with and without thinking, with and without scores), about 3 times each.
3. Compare the AI's results on propranolol vs. the new drugs, and look at its mistakes.
4. Finish the README: results, group names, chart.
5. Make the slides and demo.
6. Commit, push, merge into `main`, and submit on Canvas by **Dec 16**.

## One-line pitch for the talk

> "Labyrinth picks experiments with a fixed formula that nobody had tested. We built a benchmark to grade any strategy against hidden right answers, then asked whether an AI agent does better, including on drugs it never saw during the prompt check."
