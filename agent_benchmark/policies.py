"""Non-LLM players: Labyrinth's fixed rules and two simple baselines.

Every policy has the same interface: `run(env)` plays one episode to the end.
Baselines never stop early; they keep running eligible experiments until
Labyrinth reaches GO, kills the candidate, runs out of useful experiments, or
the step limit is hit.
"""

import random


class RulePlanner:
    """Labyrinth as it is today: always run the planner's top-ranked experiment.

    (`candidate_experiment_ids` keeps the planner's ranking order.)
    """

    name = "labyrinth_rules"

    def run(self, env):
        while not env.is_done():
            env.run_experiment(env.candidate_experiment_ids()[0])

        return env.summary()


class RandomPolicy:
    """Pick uniformly among the experiments Labyrinth says are eligible.

    Same eligibility rules as the planner, no scoring -- this isolates how much
    the planner's ordering is worth.
    """

    name = "random"

    def __init__(self, seed=0):
        self.seed = seed

    def run(self, env):
        rng = random.Random(f"{self.seed}:{env.case['case_id']}")

        while not env.is_done():
            env.run_experiment(rng.choice(sorted(env.candidate_experiment_ids())))

        return env.summary()


class CheapestFirst:
    """Always run the eligible experiment with the lowest cost x time."""

    name = "cheapest_first"

    def run(self, env):
        while not env.is_done():
            candidates = env.candidate_experiment_ids()
            cheapest = min(
                candidates,
                key=lambda experiment_id: (
                    env.experiments[experiment_id]["cost"] * env.experiments[experiment_id]["time"],
                    experiment_id,
                ),
            )
            env.run_experiment(cheapest)

        return env.summary()


# ---------------------------------------------------------------------------
# No-Labyrinth baselines
#
# These ignore everything Labyrinth adds on top of the raw scenario: no
# eligibility gating (prerequisites need not be supported first), no belief
# updates after each result, and no automatic stop when a gate fails or GO is
# reached. They run a fixed set of experiments up front and only then decide.
#
# To give them their best shot, the final call still uses the scenario's
# dependency graph: each node is judged by a vote over its own results, and
# the decision is GO only if the voted node values give a path to GO.
# ---------------------------------------------------------------------------


def vote_decision(scenario, history):
    """GO / NO-GO from raw results, using the graph but no Labyrinth updates.

    Node value = majority of its positive vs negative results (QC failures and
    inconclusive results are ignored). Settled nodes keep their starting
    status. Nodes with no usable evidence (or a tie) fall back to their
    starting confidence (>= 0.5 means "holds").
    """
    from agent_benchmark.cases import true_decision

    votes = {}

    for entry in history:
        if entry["qc"] != "pass" or entry["result"] not in ("positive", "negative"):
            continue

        tally = votes.setdefault(entry["tests_node"], [0, 0])
        tally[0 if entry["result"] == "positive" else 1] += 1

    estimate = {}

    for node in scenario["nodes"]:
        if node["status"] == "supported":
            estimate[node["id"]] = True
        elif node["status"] == "contradicted":
            estimate[node["id"]] = False
        elif node["id"] in votes and votes[node["id"]][0] != votes[node["id"]][1]:
            estimate[node["id"]] = votes[node["id"]][0] > votes[node["id"]][1]
        else:
            estimate[node["id"]] = float(node.get("confidence", 0.5)) >= 0.5

    return true_decision(scenario, estimate)


def _finish_without_labyrinth(env, ended_by):
    summary = env.summary()
    decision = vote_decision(env.case["scenario"], env.history)
    summary.update(
        decision=decision,
        ended_by=ended_by,
        correct=decision == env.case["true_decision"],
    )
    return summary


class RunEverything:
    """No Labyrinth: run every available experiment once, then vote."""

    name = "no_labyrinth_all"

    def run(self, env):
        for experiment_id in env.experiments:
            if experiment_id not in env.unavailable:
                env.run_unchecked(experiment_id)

        return _finish_without_labyrinth(env, "ran_everything")


class FixedBudget:
    """No Labyrinth: run the k cheapest experiments (cost x time), then vote.

    k defaults to 6, about the mean number of experiments Labyrinth's rules
    run, so the two spend a similar number of experiments.
    """

    name = "no_labyrinth_budget"

    def __init__(self, budget=6):
        self.budget = budget

    def run(self, env):
        available = [
            experiment_id for experiment_id in env.experiments
            if experiment_id not in env.unavailable
        ]
        cheapest = sorted(
            available,
            key=lambda experiment_id: (
                env.experiments[experiment_id]["cost"] * env.experiments[experiment_id]["time"],
                experiment_id,
            ),
        )

        for experiment_id in cheapest[: self.budget]:
            env.run_unchecked(experiment_id)

        return _finish_without_labyrinth(env, "fixed_budget")
