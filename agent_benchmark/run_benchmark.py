"""Run every policy on every benchmark case and score them.

    python3 agent_benchmark/run_benchmark.py                       # baselines only
    python3 agent_benchmark/run_benchmark.py --policies all        # + LLM agents (needs LLM_API_KEY)
    python3 agent_benchmark/run_benchmark.py --policies llm --limit 10
    python3 agent_benchmark/run_benchmark.py --policies llm --split dev   # prompt check only
    python3 agent_benchmark/run_benchmark.py --policies all --split test  # reported results

Splits (see splits.py): dev = a few propranolol cases for checking the prompt,
in_dist = the other propranolol cases, out_dist = sildenafil + xanomeline.
Headline numbers ("all", noise=...) never include dev cases.

Outputs (in agent_benchmark/results/ by default):
    runs.jsonl   one line per (policy, case) episode, including the full history
    metrics.csv  per policy x noise level and per policy x split
    summary.md   readable results table
    results.png  accuracy vs cost chart (if matplotlib is installed)

LLM episodes are appended to runs.jsonl as they finish and skipped on rerun,
so an interrupted run (rate limits, network) can simply be restarted.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_benchmark.cases import load_cases  # noqa: E402
from agent_benchmark.env import LabyrinthEnv  # noqa: E402
from agent_benchmark.paths import BENCHMARK_FILE, RESULTS_DIR  # noqa: E402
from agent_benchmark.policies import (  # noqa: E402
    CheapestFirst, FixedBudget, RandomPolicy, RulePlanner, RunEverything,
)
from agent_benchmark.splits import SPLITS, select_split, split_of  # noqa: E402

BASELINES = ["rules", "random", "cheapest", "no_labyrinth_all", "no_labyrinth_budget"]
LLM_POLICIES = ["llm", "llm_scores", "llm_alone"]


def make_policies(names, client_factory=None):
    policies = []

    for name in names:
        if name == "rules":
            policies.append(RulePlanner())
        elif name == "random":
            policies.append(RandomPolicy(seed=0))
        elif name == "cheapest":
            policies.append(CheapestFirst())
        elif name == "no_labyrinth_all":
            policies.append(RunEverything())
        elif name == "no_labyrinth_budget":
            policies.append(FixedBudget())
        elif name == "llm_alone":
            from agent_benchmark.agent import ChatClient
            from agent_benchmark.solo import SoloAgent

            policies.append(SoloAgent(client_factory() if client_factory else ChatClient()))
        elif name in LLM_POLICIES:
            from agent_benchmark.agent import ChatClient, LLMAgent

            client = client_factory() if client_factory else ChatClient()
            policies.append(LLMAgent(client, include_planner_scores=(name == "llm_scores")))
        else:
            raise ValueError("Unknown policy: " + name)

    return policies


def select_cases(cases, scenarios=None, noise=None, limit=None, split=None):
    if split:
        cases = select_split(cases, split)

    selected = [
        case for case in cases
        if (not scenarios or case["scenario_key"] in scenarios)
        and (noise is None or case["noise"] in noise or (case["noise"] is None and "historical" in noise))
    ]
    return selected[:limit] if limit else selected


def load_finished(runs_file):
    finished = {}

    if runs_file.exists():
        for line in runs_file.read_text().splitlines():
            if line.strip():
                run = json.loads(line)
                finished[(run["policy"], run["case_id"])] = run

    return finished


def run_all(policies, cases, runs_file, resume=True):
    finished = load_finished(runs_file) if resume else {}
    runs = []
    runs_file.parent.mkdir(parents=True, exist_ok=True)

    with open(runs_file, "a" if resume else "w") as out:
        for policy in policies:
            for index, case in enumerate(cases, start=1):
                key = (policy.name, case["case_id"])

                if key in finished:
                    runs.append(finished[key])
                    continue

                summary = policy.run(LabyrinthEnv(case))
                summary["policy"] = policy.name
                summary["kind"] = case["kind"]
                summary["noise"] = case["noise"]
                runs.append(summary)
                out.write(json.dumps(summary) + "\n")
                out.flush()

                if "agent_trace" in summary:
                    print(f"  {policy.name} {index}/{len(cases)} {case['case_id']}: "
                          f"{summary['decision']} ({'right' if summary['correct'] else 'wrong'}), "
                          f"cost {summary['cost']:g}")

    return runs


def noise_label(run):
    return "historical" if run["kind"] == "historical" else f"noise={run['noise']:g}"


def compute_metrics(runs):
    groups = defaultdict(list)

    for run in runs:
        split = split_of(run["scenario_key"], run["case_id"])
        groups[(run["policy"], "split=" + split)].append(run)

        if split == "dev":
            continue  # prompt-check cases never count toward reported results

        groups[(run["policy"], noise_label(run))].append(run)
        groups[(run["policy"], "all")].append(run)

        if run["kind"] != "historical":
            groups[(run["policy"], f"split={split} {noise_label(run)}")].append(run)

    rows = []

    for (policy, label), group in sorted(groups.items()):
        n = len(group)
        true_go = [run for run in group if run["true_decision"] == "GO"]
        true_nogo = [run for run in group if run["true_decision"] == "NO-GO"]
        correct = [run for run in group if run["correct"]]
        traces = [run["agent_trace"] for run in group if "agent_trace" in run]
        rows.append(
            {
                "policy": policy,
                "cases": label,
                "n": n,
                "accuracy": len(correct) / n,
                "missed_go_rate": (sum(run["decision"] != "GO" for run in true_go) / len(true_go)) if true_go else "",
                "false_go_rate": (sum(run["decision"] == "GO" for run in true_nogo) / len(true_nogo)) if true_nogo else "",
                "mean_cost": sum(run["cost"] for run in group) / n,
                "mean_time": sum(run["time"] for run in group) / n,
                "mean_experiments": sum(run["experiments_run"] for run in group) / n,
                "mean_cost_when_correct": (sum(run["cost"] for run in correct) / len(correct)) if correct else "",
                "early_stop_rate": sum(run["ended_by"] == "agent_declared" for run in group) / n,
                "undecided": sum(run["decision"] == "UNDECIDED" for run in group),
                "invalid_actions": sum(trace["invalid_actions"] for trace in traces) if traces else "",
                "llm_errors": sum(1 for trace in traces if trace.get("error")) if traces else "",
                "tokens": sum(trace["prompt_tokens"] + trace["completion_tokens"] for trace in traces) if traces else "",
            }
        )

    return rows


def write_metrics(rows, out_dir):
    with open(out_dir / "metrics.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, pct=False):
    if value == "":
        return "-"

    return f"{value:.0%}" if pct else f"{value:.1f}"


def write_summary(rows, runs, out_dir):
    lines = [
        "# Agent benchmark results",
        "",
        "Accuracy = final GO/NO-GO matches the hidden truth. Cost and experiments are",
        "averaged over all cases in the group. `noise=0` uses perfect assays;",
        "`noise=1` adds wrong, inconclusive, and QC-failed results.",
        "",
        "Splits: `dev` = propranolol cases used only to check the agent prompt (excluded",
        "from `all` and the noise rows); `in_dist` = other propranolol cases;",
        "`out_dist` = sildenafil + xanomeline, never seen during the prompt check.",
        "",
        "| Policy | Cases | n | Accuracy | Missed GO | False GO | Mean cost | Mean experiments | Early stops |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for row in rows:
        lines.append(
            f"| {row['policy']} | {row['cases']} | {row['n']} | {fmt(row['accuracy'], True)} | "
            f"{fmt(row['missed_go_rate'], True)} | {fmt(row['false_go_rate'], True)} | "
            f"{fmt(row['mean_cost'])} | {fmt(row['mean_experiments'])} | {fmt(row['early_stop_rate'], True)} |"
        )

    historical = [run for run in runs if run["kind"] == "historical"]

    if historical:
        lines += ["", "## Historical replays", "", "| Policy | Case | Truth | Decision | Experiments (in order) | Cost |",
                  "|---|---|---|---|---|---|"]

        for run in historical:
            order = " -> ".join(f"{step['experiment_id']} ({step['result']})" for step in run["history"])
            lines.append(f"| {run['policy']} | {run['case_id']} | {run['true_decision']} | "
                         f"{run['decision']} | {order} | {run['cost']:g} |")

    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def write_plot(rows, out_dir):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    labels = [label for label in ("noise=0", "noise=1") if any(row["cases"] == label for row in rows)]
    policies = sorted({row["policy"] for row in rows})

    if not labels:
        return False

    fig, axes = plt.subplots(1, len(labels), figsize=(5.5 * len(labels), 4.2), squeeze=False)

    for axis, label in zip(axes[0], labels):
        for policy in policies:
            match = [row for row in rows if row["policy"] == policy and row["cases"] == label]

            if match:
                axis.scatter(match[0]["mean_cost"], match[0]["accuracy"] * 100, s=70)
                axis.annotate(policy, (match[0]["mean_cost"], match[0]["accuracy"] * 100),
                              textcoords="offset points", xytext=(6, 4), fontsize=9)

        axis.set_title(f"Semisynthetic cases, {label}")
        axis.set_xlabel("Mean cost per case (lower is better)")
        axis.set_ylabel("Correct GO/NO-GO (%)")
        axis.set_ylim(0, 105)
        axis.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "results.png", dpi=150)
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Score experiment-selection policies on the benchmark.")
    parser.add_argument("--policies", nargs="+", default=BASELINES,
                        help="rules random cheapest no_labyrinth_all no_labyrinth_budget llm llm_scores llm_alone, or 'all'")
    parser.add_argument("--cases", default=str(BENCHMARK_FILE))
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--noise", nargs="+", help="e.g. 0 1 historical")
    parser.add_argument("--split", choices=list(SPLITS) + ["test"],
                        help="dev (prompt check), in_dist, out_dist, or test (in_dist + out_dist)")
    parser.add_argument("--limit", type=int, help="only the first N matching cases")
    parser.add_argument("--out", default=str(RESULTS_DIR))
    parser.add_argument("--fresh", action="store_true", help="ignore earlier runs.jsonl and start over")
    args = parser.parse_args()

    names = BASELINES + LLM_POLICIES if args.policies == ["all"] else args.policies
    noise = None

    if args.noise:
        noise = [value if value == "historical" else float(value) for value in args.noise]

    cases = select_cases(load_cases(args.cases), args.scenarios, noise, args.limit, args.split)
    out_dir = Path(args.out)
    print(f"{len(cases)} cases, policies: {', '.join(names)}")
    runs = run_all(make_policies(names), cases, out_dir / "runs.jsonl", resume=not args.fresh)

    selected_ids = {case["case_id"] for case in cases}
    runs = [run for run in runs if run["case_id"] in selected_ids]
    rows = compute_metrics(runs)
    write_metrics(rows, out_dir)
    write_summary(rows, runs, out_dir)
    plotted = write_plot(rows, out_dir)
    print((out_dir / "summary.md").read_text())
    print("Wrote", out_dir / "metrics.csv", "and", out_dir / "summary.md",
          "and results.png" if plotted else "(install matplotlib for the chart)")


if __name__ == "__main__":
    main()
