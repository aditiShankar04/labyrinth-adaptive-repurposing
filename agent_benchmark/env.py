"""A step-by-step environment around Labyrinth's planner.

The environment owns the hidden truth for one benchmark case. A policy (the
fixed-rule planner, a baseline, or an LLM agent) only sees what Labyrinth's
planner would show: node statuses, eligible experiments, and the results of
experiments it has already run.

All state updates go through Labyrinth's own functions
(`apply_experiment_result`, `get_session_planner_state`), so the fixed
prune / restrict / kill rules are reused unchanged. The only new logic here is
how an experiment's *observed* result is produced for a case.
"""

from copy import deepcopy
import sys

from agent_benchmark.paths import BACKEND_DIR

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import experiment_selector as labyrinth  # noqa: E402

DECISIONS = ("GO", "NO-GO")
DEFAULT_MAX_STEPS = 25


class EpisodeOver(Exception):
    """Raised when a policy acts after the episode has ended."""


class LabyrinthEnv:
    """One episode of experiment selection on one benchmark case.

    `case` is a dict produced by `agent_benchmark.cases`:
        scenario: the full scenario dict (hidden fields included)
        observations: {experiment_id: [{"result", "qc"}, ...]} -- the k-th
            run of an experiment returns the k-th entry (the last entry is
            reused once the list runs out), so every policy sees the same
            outcome for the same run.
        true_decision: "GO" or "NO-GO"
        unavailable_experiments (optional): experiments that cannot be run in
            this case (e.g. never run historically, so a replay has no result).
    """

    def __init__(self, case, max_steps=DEFAULT_MAX_STEPS):
        self.case = case
        self.max_steps = max_steps
        scenario_state = deepcopy(case["scenario"])
        self.session = labyrinth.create_session_state(case["case_id"], scenario_state)
        self.experiments = {
            experiment["id"]: experiment for experiment in scenario_state["experiments"]
        }
        self.run_counts = {}
        self.history = []
        self.total_cost = 0.0
        self.total_time = 0.0
        self.declared_decision = None
        self.declared_reason = None
        self.step_limit_hit = False
        self.unavailable = set(case.get("unavailable_experiments") or [])

    # ------------------------------------------------------------------ views

    def planner_state(self):
        return labyrinth.get_session_planner_state(self.session)

    def candidate_experiment_ids(self):
        """Experiments Labyrinth considers eligible right now (planner order)."""
        if self.is_done():
            return []

        return [
            ranked["experiment"]["id"]
            for ranked in self.planner_state()["ranked_experiments"]
            if ranked["experiment"]["id"] not in self.unavailable
        ]

    def public_state(self, include_planner_scores=False):
        """What a policy is allowed to see. Never includes hidden results."""
        state = self.planner_state()
        scenario = state["scenario"]
        candidates = []
        ranked_by_id = {
            ranked["experiment"]["id"]: ranked for ranked in state["ranked_experiments"]
        }

        # Present candidates in the scenario's own order, not the planner's
        # ranking, so an agent cannot copy the planner by reading list order.
        for experiment in scenario["experiments"]:
            ranked = ranked_by_id.get(experiment["id"])

            if ranked is None or self.is_done() or experiment["id"] in self.unavailable:
                continue

            candidate = {
                "id": experiment["id"],
                "name": experiment["name"],
                "tests_node": experiment["tests_node"],
                "cost": experiment["cost"],
                "time": experiment["time"],
                "discriminating_power": experiment["discriminating_power"],
                "if_positive": experiment.get("positive_action", "advance"),
                "if_negative": experiment.get("negative_action", ""),
                "negative_scope": experiment.get("negative_scope", ""),
                "if_inconclusive": experiment.get("inconclusive_action", ""),
                "times_run": self.run_counts.get(experiment["id"], 0),
            }

            if include_planner_scores:
                candidate["planner_rank"] = ranked["rank"]
                candidate["planner_score"] = round(ranked["metrics"]["score"], 4)

            candidates.append(candidate)

        return {
            "drug": scenario["drug"],
            "disease": scenario["disease"],
            "goal": scenario.get("goal"),
            "nodes": [
                {
                    "id": node["id"],
                    "name": node["name"],
                    "question": node.get("question"),
                    "node_type": node.get("node_type"),
                    "status": node["status"],
                    "confidence": node["confidence"],
                    "depends_on": node.get("depends_on", []),
                    "dependency_logic": node.get("dependency_logic", "all"),
                }
                for node in scenario["nodes"]
            ],
            "candidate_experiments": candidates,
            "history": deepcopy(self.history),
            "spent": {"cost": self.total_cost, "time": self.total_time},
            "steps_used": len(self.history),
            "max_steps": self.max_steps,
            "status": self.status(),
        }

    # ------------------------------------------------------------- dynamics

    def run_experiment(self, experiment_id):
        """Run one experiment and apply its observed result through Labyrinth."""
        if self.is_done():
            raise EpisodeOver("Episode is over: " + self.status())

        if experiment_id not in self.candidate_experiment_ids():
            raise ValueError(
                "Experiment is not currently eligible: " + str(experiment_id)
            )

        experiment = self.experiments[experiment_id]
        observation = self._next_observation(experiment_id)
        transition = labyrinth.apply_experiment_result(
            self.session,
            experiment_id,
            observation["result"],
            observation["qc"],
        )
        details = transition["update_details"]
        self.total_cost += experiment["cost"]
        self.total_time += experiment["time"]
        entry = {
            "step": len(self.history) + 1,
            "experiment_id": experiment_id,
            "tests_node": experiment["tests_node"],
            "result": observation["result"],
            "qc": observation["qc"],
            "action": details.get("action") or details.get("recommended_action") or "",
            "node_status_after": transition["node_after_update"]["status"],
            "node_confidence_after": transition["node_after_update"]["confidence"],
        }
        self.history.append(entry)

        if len(self.history) >= self.max_steps and not self.is_done():
            self.step_limit_hit = True

        return {**entry, "status": self.status()}

    def run_unchecked(self, experiment_id):
        """Run an experiment WITHOUT Labyrinth: no eligibility check, no update.

        Used only by the no-Labyrinth baselines. The observation is drawn from
        the same pre-drawn sequence, and cost/time are charged as usual, but
        the planner's session is left untouched (no prune, restrict, or kill).
        """
        if experiment_id in self.unavailable:
            raise ValueError("Experiment is unavailable in this case: " + str(experiment_id))

        experiment = self.experiments[experiment_id]
        observation = self._next_observation(experiment_id)
        self.total_cost += experiment["cost"]
        self.total_time += experiment["time"]
        entry = {
            "step": len(self.history) + 1,
            "experiment_id": experiment_id,
            "tests_node": experiment["tests_node"],
            "result": observation["result"],
            "qc": observation["qc"],
            "action": "",
        }
        self.history.append(entry)
        return entry

    def declare(self, decision, reason=""):
        """Let a policy stop early and commit to GO or NO-GO."""
        if decision not in DECISIONS:
            raise ValueError("Decision must be GO or NO-GO")

        if self.is_done():
            raise EpisodeOver("Episode is over: " + self.status())

        self.declared_decision = decision
        self.declared_reason = reason

    def _next_observation(self, experiment_id):
        run_index = self.run_counts.get(experiment_id, 0)
        self.run_counts[experiment_id] = run_index + 1
        sequence = self.case["observations"][experiment_id]
        return sequence[min(run_index, len(sequence) - 1)]

    # -------------------------------------------------------------- outcome

    def status(self):
        if self.declared_decision is not None:
            return "declared"

        if self.step_limit_hit:
            return "step_limit"

        planner = labyrinth.get_session_planner_state(self.session)
        planner_status = planner["planner"]["status"]

        if planner_status == "ok" and self.unavailable and all(
            ranked["experiment"]["id"] in self.unavailable
            for ranked in planner["ranked_experiments"]
        ):
            return "no_useful_experiments"

        return planner_status

    def is_done(self):
        return self.status() != "ok"

    def final_decision(self):
        """GO / NO-GO / UNDECIDED, plus how the episode ended."""
        status = self.status()

        if status == "declared":
            return self.declared_decision, "agent_declared"

        if status == "final_decision_reached":
            return "GO", "planner_go"

        if status == "terminated":
            return self.session["final_decision"] or "NO-GO", "candidate_killed"

        if status in ("dead_end_more_evidence", "no_useful_experiments"):
            # Every remaining path to GO has been closed off.
            return "NO-GO", "no_viable_path"

        return "UNDECIDED", status

    def summary(self):
        decision, ended_by = self.final_decision()
        return {
            "case_id": self.case["case_id"],
            "scenario_key": self.case["scenario_key"],
            "true_decision": self.case["true_decision"],
            "decision": decision,
            "ended_by": ended_by,
            "correct": decision == self.case["true_decision"],
            "experiments_run": len(self.history),
            "cost": self.total_cost,
            "time": self.total_time,
            "history": deepcopy(self.history),
            "declared_reason": self.declared_reason,
        }
