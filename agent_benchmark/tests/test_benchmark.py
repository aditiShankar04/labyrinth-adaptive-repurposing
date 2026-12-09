import json
import random
import unittest

from agent_benchmark.agent import LLMAgent
from agent_benchmark.cases import build_benchmark, load_scenario, true_decision
from agent_benchmark.env import LabyrinthEnv
from agent_benchmark.mcp_server import BenchmarkSession
from agent_benchmark.policies import (
    CheapestFirst, FixedBudget, RandomPolicy, RulePlanner, RunEverything,
)
from agent_benchmark.run_benchmark import compute_metrics
from agent_benchmark.solo import SoloAgent, solo_state
from agent_benchmark.splits import select_split, split_of
from agent_benchmark.tools import call_tool


def attach_scenarios(cases):
    scenarios = {}

    for case in cases:
        key = case["scenario_key"]
        scenarios.setdefault(key, load_scenario(key))
        case["scenario"] = scenarios[key]

    return cases


def small_benchmark(per_scenario=6, noise=(0.0, 1.0), seed=3):
    benchmark = build_benchmark(["propranolol", "sildenafil", "xanomeline"], per_scenario, noise, seed)
    return attach_scenarios(benchmark["cases"])


def historical(case_id):
    return next(case for case in small_benchmark() if case["case_id"] == case_id)


class FakeClient:
    """Replays scripted assistant messages instead of calling an LLM."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def complete(self, messages, tools):
        self.calls += 1
        step = self.script.pop(0) if self.script else ("declare", "NO-GO")
        message = {"role": "assistant", "content": ""}

        if step == "no_tool":
            message["content"] = "Thinking about it."
        elif step[0] == "run":
            message["tool_calls"] = [self._call("run_experiment", {"experiment_id": step[1]})]
        elif step[0] == "declare":
            message["tool_calls"] = [self._call("declare_decision", {"decision": step[1], "reason": "test"})]

        return message, {"prompt_tokens": 10, "completion_tokens": 2}

    def _call(self, name, arguments):
        return {"id": f"call{self.calls}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}


class CaseGenerationTests(unittest.TestCase):
    def test_same_seed_gives_same_benchmark(self):
        first = build_benchmark(["propranolol"], 4, [1.0], seed=11)
        second = build_benchmark(["propranolol"], 4, [1.0], seed=11)
        self.assertEqual(first, second)

    def test_semisynthetic_cases_are_balanced(self):
        cases = [case for case in small_benchmark(per_scenario=6, noise=(1.0,)) if case["kind"] == "semisynthetic"]
        decisions = [case["true_decision"] for case in cases]
        self.assertEqual(decisions.count("GO"), decisions.count("NO-GO"))

    def test_zero_noise_observations_match_hidden_truth(self):
        for case in small_benchmark(noise=(0.0,)):
            if case["kind"] != "semisynthetic":
                continue

            for experiment in case["scenario"]["experiments"]:
                expected = "positive" if case["hidden_truth"][experiment["tests_node"]] else "negative"

                for outcome in case["observations"][experiment["id"]]:
                    self.assertEqual(outcome, {"result": expected, "qc": "pass"})

    def test_true_decision_follows_dependency_logic(self):
        scenario = load_scenario("propranolol")
        truth = {node["id"]: True for node in scenario["nodes"]}
        self.assertEqual(true_decision(scenario, truth), "GO")

        # cellular_effect is "any" over the mechanism branches: one branch is enough.
        for branch in ["beta_mechanism", "apoptosis_mechanism", "vegf_mechanism", "sox18"]:
            truth[branch] = False
        self.assertEqual(true_decision(scenario, truth), "GO")

        truth["beta_independent"] = False
        self.assertEqual(true_decision(scenario, truth), "NO-GO")

    def test_settled_nodes_are_never_drawn_false(self):
        # clinical_signal starts "supported", so the planner never re-tests it.
        for case in small_benchmark(per_scenario=10, noise=(0.0,)):
            if case["scenario_key"] == "propranolol" and case["kind"] == "semisynthetic":
                self.assertTrue(case["hidden_truth"]["clinical_signal"])


class EnvironmentTests(unittest.TestCase):
    def test_rules_reproduce_propranolol_history(self):
        summary = RulePlanner().run(LabyrinthEnv(historical("propranolol-historical")))
        self.assertEqual(summary["decision"], "GO")
        self.assertTrue(summary["correct"])
        self.assertEqual(summary["cost"], 16)

    def test_rules_reproduce_sildenafil_history(self):
        summary = RulePlanner().run(LabyrinthEnv(historical("sildenafil-historical")))
        self.assertEqual(summary["decision"], "NO-GO")
        self.assertEqual(summary["ended_by"], "candidate_killed")

    def test_public_state_hides_results(self):
        env = LabyrinthEnv(historical("propranolol-historical"))
        text = json.dumps(env.public_state(include_planner_scores=True))

        for hidden in ["historical_result", "known_final_outcome", "historical_ground_truth",
                       "observations", "hidden_truth", "true_decision"]:
            self.assertNotIn(hidden, text)

    def test_never_run_experiments_are_not_offered(self):
        env = LabyrinthEnv(historical("sildenafil-historical"))
        offered = {candidate["id"] for candidate in env.public_state()["candidate_experiments"]}
        self.assertNotIn("exp_perfusion", offered)
        self.assertNotIn("exp_perfusion", env.candidate_experiment_ids())

    def test_ineligible_experiment_is_rejected(self):
        env = LabyrinthEnv(historical("propranolol-historical"))
        with self.assertRaises(ValueError):
            env.run_experiment("exp_xenograft")  # needs cellular_effect first

    def test_declare_ends_episode(self):
        env = LabyrinthEnv(historical("propranolol-historical"))
        env.declare("NO-GO", "too risky")
        self.assertTrue(env.is_done())
        self.assertEqual(env.final_decision(), ("NO-GO", "agent_declared"))
        self.assertFalse(env.summary()["correct"])

    def test_every_policy_is_perfect_without_noise(self):
        cases = [case for case in small_benchmark(noise=(0.0,)) if case["kind"] == "semisynthetic"]

        for policy in [RulePlanner(), RandomPolicy(), CheapestFirst()]:
            for case in cases:
                summary = policy.run(LabyrinthEnv(case))
                self.assertTrue(summary["correct"], (policy.name, case["case_id"], summary["history"]))

    def test_same_run_gives_same_result_for_every_policy(self):
        case = next(case for case in small_benchmark(noise=(1.0,)) if case["kind"] == "semisynthetic")
        first = LabyrinthEnv(case)
        second = LabyrinthEnv(case)
        experiment_id = first.candidate_experiment_ids()[0]
        self.assertEqual(first.run_experiment(experiment_id)["result"],
                         second.run_experiment(experiment_id)["result"])


class NoLabyrinthTests(unittest.TestCase):
    def test_run_everything_runs_each_available_experiment_once(self):
        case = small_benchmark()[0]
        env = LabyrinthEnv(case)
        summary = RunEverything().run(env)
        available = [e["id"] for e in case["scenario"]["experiments"]
                     if e["id"] not in set(case.get("unavailable_experiments") or [])]
        self.assertEqual([h["experiment_id"] for h in summary["history"]], available)
        self.assertEqual(summary["cost"], sum(env.experiments[e]["cost"] for e in available))
        # Labyrinth's session is never updated.
        self.assertEqual(env.status(), "ok")

    def test_no_labyrinth_is_perfect_without_noise_when_everything_is_run(self):
        for case in small_benchmark():
            if case["noise"] == 0:
                self.assertTrue(RunEverything().run(LabyrinthEnv(case))["correct"], case["case_id"])

    def test_fixed_budget_runs_k_cheapest(self):
        case = small_benchmark()[0]
        summary = FixedBudget(budget=3).run(LabyrinthEnv(case))
        self.assertEqual(summary["experiments_run"], 3)
        self.assertIn(summary["decision"], ("GO", "NO-GO"))


class AgentTests(unittest.TestCase):
    def test_agent_runs_experiments_and_can_stop_early(self):
        case = historical("propranolol-historical")
        client = FakeClient([("run", "exp_enantiomer"), ("declare", "GO")])
        summary = LLMAgent(client).run(LabyrinthEnv(case))
        self.assertEqual([step["experiment_id"] for step in summary["history"]], ["exp_enantiomer"])
        self.assertEqual(summary["ended_by"], "agent_declared")
        self.assertTrue(summary["correct"])
        self.assertEqual(summary["agent_trace"]["prompt_tokens"], 20)

    def test_invalid_actions_and_missing_tool_calls_are_counted(self):
        case = historical("propranolol-historical")
        client = FakeClient(["no_tool", ("run", "exp_does_not_exist"), ("declare", "GO")])
        summary = LLMAgent(client).run(LabyrinthEnv(case))
        trace = summary["agent_trace"]
        self.assertEqual(trace["no_tool_turns"], 1)
        self.assertEqual(trace["invalid_actions"], 1)
        self.assertEqual(summary["decision"], "GO")

    def test_agent_that_never_stops_hits_turn_limit(self):
        case = historical("propranolol-historical")
        client = FakeClient(["no_tool"] * 100)
        summary = LLMAgent(client, max_turns=3).run(LabyrinthEnv(case))
        self.assertEqual(summary["decision"], "UNDECIDED")
        self.assertEqual(client.calls, 3)

    def test_only_latest_state_is_kept_in_context(self):
        case = historical("propranolol-historical")
        seen = []

        class RecordingClient(FakeClient):
            def complete(self, messages, tools):
                seen.append(sum('"candidate_experiments"' in m["content"] for m in messages))
                return super().complete(messages, tools)

        client = RecordingClient([("run", "exp_enantiomer"), ("run", "exp_diff"), ("declare", "GO")])
        LLMAgent(client).run(LabyrinthEnv(case))
        self.assertEqual(seen, [1, 1, 1])

    def test_planner_scores_only_when_requested(self):
        env = LabyrinthEnv(historical("propranolol-historical"))
        plain = call_tool(env, "get_state", {})
        scored = call_tool(env, "get_state", {}, include_planner_scores=True)
        self.assertNotIn("planner_score", plain["candidate_experiments"][0])
        self.assertIn("planner_score", scored["candidate_experiments"][0])


class AgentAloneTests(unittest.TestCase):
    def test_agent_alone_skips_gating_and_can_repeat(self):
        case = historical("propranolol-historical")
        env = LabyrinthEnv(case)
        client = FakeClient([("run", "exp_xenograft"), ("run", "exp_xenograft"), ("declare", "GO")])
        summary = SoloAgent(client).run(env)
        self.assertEqual([s["experiment_id"] for s in summary["history"]], ["exp_xenograft"] * 2)
        self.assertEqual(summary["ended_by"], "agent_declared")
        self.assertTrue(summary["correct"])
        self.assertEqual(summary["agent_trace"]["invalid_actions"], 0)
        # Labyrinth's map is never updated.
        self.assertTrue(all(n["status"] == m["status"] for n, m in
                            zip(env.planner_state()["scenario"]["nodes"], case["scenario"]["nodes"])))

    def test_agent_alone_state_hides_truth_and_labyrinth_actions(self):
        text = json.dumps(solo_state(LabyrinthEnv(small_benchmark()[0])))
        for hidden in ("hidden_truth", "observations", "true_decision", "if_negative", "planner"):
            self.assertNotIn(hidden, text)

    def test_agent_alone_that_never_declares_falls_back_to_vote(self):
        case = small_benchmark()[0]
        summary = SoloAgent(FakeClient(["no_tool"] * 5), max_turns=3).run(LabyrinthEnv(case))
        self.assertEqual(summary["ended_by"], "forced_vote")
        self.assertIn(summary["decision"], ("GO", "NO-GO"))


class McpSessionTests(unittest.TestCase):
    def test_session_hides_score_until_episode_ends(self):
        session = BenchmarkSession([historical("sildenafil-historical")])
        state = session.start_case("sildenafil-historical")
        self.assertIn("candidate_experiments", state)
        self.assertIn("error", session.score())
        session.act("run_experiment", {"experiment_id": "exp_dutch_perinatal"})
        self.assertEqual(session.score()["decision"], "NO-GO")


class MetricsTests(unittest.TestCase):
    def test_metrics_count_missed_and_false_go(self):
        base = {"policy": "p", "kind": "semisynthetic", "noise": 1.0, "experiments_run": 2,
                "time": 1, "ended_by": "planner_go", "scenario_key": "sildenafil",
                "case_id": "sildenafil-syn10-noise1"}
        runs = [
            {**base, "true_decision": "GO", "decision": "GO", "correct": True, "cost": 4},
            {**base, "true_decision": "GO", "decision": "NO-GO", "correct": False, "cost": 6},
            {**base, "true_decision": "NO-GO", "decision": "GO", "correct": False, "cost": 8},
            {**base, "true_decision": "NO-GO", "decision": "NO-GO", "correct": True, "cost": 2},
        ]
        row = next(row for row in compute_metrics(runs) if row["cases"] == "noise=1")
        self.assertEqual(row["accuracy"], 0.5)
        self.assertEqual(row["missed_go_rate"], 0.5)
        self.assertEqual(row["false_go_rate"], 0.5)
        self.assertEqual(row["mean_cost"], 5)
        self.assertEqual(row["mean_cost_when_correct"], 3)

    def test_dev_cases_are_left_out_of_reported_results(self):
        base = {"policy": "p", "kind": "semisynthetic", "noise": 1.0, "experiments_run": 1, "time": 1,
                "ended_by": "planner_go", "scenario_key": "propranolol", "true_decision": "GO",
                "decision": "GO", "cost": 1}
        runs = [
            {**base, "case_id": "propranolol-syn00-noise1", "correct": False},  # dev
            {**base, "case_id": "propranolol-syn09-noise1", "correct": True},   # in_dist
        ]
        rows = {row["cases"]: row for row in compute_metrics(runs)}
        self.assertEqual(rows["all"]["n"], 1)
        self.assertEqual(rows["all"]["accuracy"], 1.0)
        self.assertEqual(rows["split=dev"]["n"], 1)
        self.assertEqual(rows["split=in_dist noise=1"]["n"], 1)


class SplitTests(unittest.TestCase):
    def test_split_assignment(self):
        self.assertEqual(split_of("propranolol", "propranolol-syn03-noise0"), "dev")
        self.assertEqual(split_of("propranolol", "propranolol-syn04-noise1"), "in_dist")
        self.assertEqual(split_of("propranolol", "propranolol-historical"), "in_dist")
        self.assertEqual(split_of("sildenafil", "sildenafil-syn00-noise0"), "out_dist")
        self.assertEqual(split_of("xanomeline", "xanomeline-syn02-noise1"), "out_dist")

    def test_dev_and_test_never_overlap_and_cover_everything(self):
        cases = small_benchmark()
        dev = {case["case_id"] for case in select_split(cases, "dev")}
        test = {case["case_id"] for case in select_split(cases, "test")}
        self.assertTrue(dev)
        self.assertFalse(dev & test)
        self.assertEqual(dev | test, {case["case_id"] for case in cases})

    def test_both_noise_levels_of_a_dev_truth_stay_in_dev(self):
        cases = small_benchmark(noise=(0.0, 1.0))
        dev = {case["case_id"] for case in select_split(cases, "dev")}
        self.assertIn("propranolol-syn01-noise0", dev)
        self.assertIn("propranolol-syn01-noise1", dev)


if __name__ == "__main__":
    random.seed(0)
    unittest.main()
