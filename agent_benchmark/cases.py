"""Build the benchmark: historical replays plus semisynthetic variants.

Two kinds of case:

* historical -- every experiment returns the result that really happened
  (from the scenario's hidden `historical_result`). The right answer is the
  real outcome (propranolol GO, sildenafil NO-GO).

* semisynthetic -- we draw a hidden truth for every testable node (is this
  gate actually true for this drug?), compute the right GO / NO-GO answer from
  the graph, then simulate noisy assays on top of that truth. Half the cases
  are built to be GO and half NO-GO. NO-GO cases fail at exactly one gate on
  the path to GO, so a policy has to find the failing gate.

Noise model for one run of an experiment with discriminating power `dp`, at
noise level `s` (0 = perfect assays, 1 = default):
    P(QC fail)        = 0.05 * s
    P(inconclusive)   = 0.5 * s * (1 - dp)
    P(wrong result)   = 0.5 * s * (1 - dp)
    otherwise the result matches the hidden truth.
Each experiment gets a pre-drawn list of outcomes, so every policy sees the
same result for the k-th run of the same experiment.

Usage:
    python3 agent_benchmark/cases.py --per-scenario 20 --seed 7
"""

import argparse
import json
import random
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_benchmark.paths import BENCHMARK_FILE, SCENARIOS  # noqa: E402

RUNS_PER_EXPERIMENT = 6
HISTORICAL_TO_RESULT = {
    "positive": "positive",
    "positive_with_restrictions": "positive",
    "negative": "negative",
    "inconclusive": "inconclusive",
}


def load_scenario(scenario_key):
    with open(SCENARIOS[scenario_key]) as file:
        return json.load(file)


def dependency_logic(node):
    logic = node.get("dependency_logic")

    if logic is None:
        logic = "all" if node.get("depends_on") else "none"

    return logic


def final_decision_node(scenario):
    finals = [node for node in scenario["nodes"] if node.get("node_type") == "final_decision"]

    if len(finals) != 1:
        raise ValueError("Benchmark needs exactly one final_decision node")

    return finals[0]


def testable_node_ids(scenario):
    """Nodes whose truth an experiment can still reveal.

    Nodes that start as supported or contradicted are settled evidence: the
    planner never re-tests them, so their hidden truth is fixed to their
    starting status.
    """
    open_nodes = {
        node["id"]
        for node in scenario["nodes"]
        if node["status"] not in ("supported", "contradicted")
    }
    return {
        experiment["tests_node"]
        for experiment in scenario["experiments"]
        if experiment["tests_node"] in open_nodes
    }


def node_holds(scenario, truth, node_id, visiting=None):
    """True if the node is really true AND its prerequisites really hold."""
    visiting = visiting or set()

    if node_id in visiting:
        return False

    nodes = {node["id"]: node for node in scenario["nodes"]}
    node = nodes[node_id]

    if node.get("node_type") != "final_decision" and not truth[node_id]:
        return False

    logic = dependency_logic(node)
    deps = node.get("depends_on", [])
    child_visiting = visiting | {node_id}

    if logic == "none":
        return True

    if logic == "all":
        return all(node_holds(scenario, truth, dep, child_visiting) for dep in deps)

    if logic == "any":
        return any(node_holds(scenario, truth, dep, child_visiting) for dep in deps)

    raise ValueError("Unknown dependency_logic: " + logic)


def true_decision(scenario, truth):
    final = final_decision_node(scenario)
    return "GO" if node_holds(scenario, truth, final["id"]) else "NO-GO"


def base_truth(scenario, rng):
    """Untestable nodes keep their starting status; testable nodes use the
    node's starting confidence as the prior probability of being true."""
    testable = testable_node_ids(scenario)
    truth = {}

    for node in scenario["nodes"]:
        if node.get("node_type") == "final_decision":
            truth[node["id"]] = True
        elif node["id"] in testable:
            truth[node["id"]] = rng.random() < node["confidence"]
        else:
            truth[node["id"]] = node["status"] == "supported"

    return truth


def force_go_path(scenario, truth, node_id, rng, path):
    """Make one GO path true; record the testable nodes it relies on."""
    nodes = {node["id"]: node for node in scenario["nodes"]}
    node = nodes[node_id]
    testable = testable_node_ids(scenario)

    if node.get("node_type") != "final_decision":
        if node_id not in testable and not truth[node_id]:
            raise ValueError("GO is impossible: untestable node is false: " + node_id)

        truth[node_id] = True

        if node_id in testable:
            path.add(node_id)

    logic = dependency_logic(node)
    deps = node.get("depends_on", [])

    if logic == "all":
        for dep in deps:
            force_go_path(scenario, truth, dep, rng, path)
    elif logic == "any" and deps:
        force_go_path(scenario, truth, rng.choice(deps), rng, path)


def draw_truth(scenario, target, rng):
    truth = base_truth(scenario, rng)
    path = set()
    force_go_path(scenario, truth, final_decision_node(scenario)["id"], rng, path)

    if target == "GO":
        return truth, None

    # Break the GO path at one gate. If an "any" alternative still rescues the
    # decision, keep breaking gates until the answer is NO-GO.
    failing = []

    for node_id in rng.sample(sorted(path), len(path)):
        truth[node_id] = False
        failing.append(node_id)

        if true_decision(scenario, truth) == "NO-GO":
            return truth, failing

    raise ValueError("Could not construct a NO-GO case")


def draw_observations(experiment, node_truth, noise, rng):
    dp = experiment["discriminating_power"]
    p_qc_fail = 0.05 * noise
    p_inconclusive = 0.5 * noise * (1 - dp)
    p_wrong = 0.5 * noise * (1 - dp)
    outcomes = []

    for _ in range(RUNS_PER_EXPERIMENT):
        roll = rng.random()
        truthful = "positive" if node_truth else "negative"
        wrong = "negative" if node_truth else "positive"

        if roll < p_qc_fail:
            outcomes.append({"result": truthful, "qc": "fail"})
        elif roll < p_qc_fail + p_inconclusive:
            outcomes.append({"result": "inconclusive", "qc": "pass"})
        elif roll < p_qc_fail + p_inconclusive + p_wrong:
            outcomes.append({"result": wrong, "qc": "pass"})
        else:
            outcomes.append({"result": truthful, "qc": "pass"})

    return outcomes


def historical_case(scenario_key, scenario):
    replay = scenario.get("replay") or {}
    known = replay.get("known_final_outcome")

    if scenario.get("scenario_type") != "historical_replay" or known not in ("GO", "NO-GO"):
        return None

    observations = {}
    unavailable = []

    for experiment in scenario["experiments"]:
        historical = experiment.get("historical_result")

        if historical is None:
            # Never run historically, so a replay has no result to reveal.
            unavailable.append(experiment["id"])
            continue

        result = HISTORICAL_TO_RESULT[historical["planner_outcome"]]
        observations[experiment["id"]] = [
            {"result": result, "qc": historical.get("qc", "pass")}
        ]

    return {
        "case_id": scenario_key + "-historical",
        "scenario_key": scenario_key,
        "kind": "historical",
        "noise": None,
        "true_decision": known,
        "hidden_truth": None,
        "failing_nodes": None,
        "unavailable_experiments": unavailable,
        "observations": observations,
    }


def semisynthetic_cases(scenario_key, scenario, count, noise_levels, rng):
    cases = []

    for index in range(count):
        target = "GO" if index % 2 == 0 else "NO-GO"
        truth, failing = draw_truth(scenario, target, rng)

        for noise in noise_levels:
            noise_rng = random.Random(rng.random())
            observations = {
                experiment["id"]: draw_observations(
                    experiment,
                    truth[experiment["tests_node"]],
                    noise,
                    noise_rng,
                )
                for experiment in scenario["experiments"]
            }
            cases.append(
                {
                    "case_id": f"{scenario_key}-syn{index:02d}-noise{noise:g}",
                    "scenario_key": scenario_key,
                    "kind": "semisynthetic",
                    "noise": noise,
                    "true_decision": true_decision(scenario, truth),
                    "hidden_truth": truth,
                    "failing_nodes": failing,
                    "observations": observations,
                }
            )

    return cases


def build_benchmark(scenario_keys, per_scenario, noise_levels, seed):
    rng = random.Random(seed)
    cases = []

    for scenario_key in scenario_keys:
        scenario = load_scenario(scenario_key)
        historical = historical_case(scenario_key, scenario)

        if historical is not None:
            cases.append(historical)

        cases.extend(semisynthetic_cases(scenario_key, scenario, per_scenario, noise_levels, rng))

    return {
        "seed": seed,
        "per_scenario": per_scenario,
        "noise_levels": list(noise_levels),
        "runs_per_experiment": RUNS_PER_EXPERIMENT,
        "cases": cases,
    }


def load_cases(path=BENCHMARK_FILE):
    """Load the benchmark and attach each case's full scenario."""
    with open(path) as file:
        benchmark = json.load(file)

    scenarios = {}

    for case in benchmark["cases"]:
        key = case["scenario_key"]

        if key not in scenarios:
            scenarios[key] = load_scenario(key)

        case["scenario"] = scenarios[key]

    return benchmark["cases"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scenarios", nargs="+", default=["propranolol", "sildenafil", "xanomeline"],
                        choices=sorted(SCENARIOS))
    parser.add_argument("--per-scenario", type=int, default=20,
                        help="semisynthetic truths per scenario (half GO, half NO-GO)")
    parser.add_argument("--noise", nargs="+", type=float, default=[0.0, 1.0],
                        help="noise levels; each truth is simulated at every level")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(BENCHMARK_FILE))
    args = parser.parse_args()

    benchmark = build_benchmark(args.scenarios, args.per_scenario, args.noise, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(benchmark, indent=1))

    counts = {}

    for case in benchmark["cases"]:
        label = (case["scenario_key"], case["kind"], case["true_decision"])
        counts[label] = counts.get(label, 0) + 1

    print(f"Wrote {len(benchmark['cases'])} cases to {out}")

    for (scenario_key, kind, decision), n in sorted(counts.items()):
        print(f"  {scenario_key:12s} {kind:14s} {decision:6s} {n}")


if __name__ == "__main__":
    main()
