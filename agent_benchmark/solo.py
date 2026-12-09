"""The LLM agent WITHOUT Labyrinth ("agent alone").

Same model, same cases, same hidden results as `llm_agent`, but none of
Labyrinth's machinery:

- no gating: every available experiment can be run at any time, and repeated;
- no updates: node statuses stay at their starting values, the agent only
  sees the raw list of results so far;
- no automatic stop: the episode ends only when the agent declares GO or
  NO-GO (or runs out of steps, in which case the same vote the other
  no-Labyrinth players use decides, and the run is flagged).

The agent still gets the scenario's map (questions and which depend on which)
and each experiment's cost, time and reliability, so it has the same scientific
description Labyrinth starts from. This answers "why not just use an LLM?".
"""

from copy import deepcopy

from agent_benchmark.agent import LLMAgent
from agent_benchmark.env import EpisodeOver
from agent_benchmark.policies import vote_decision

SOLO_SYSTEM_PROMPT = """
You are planning experiments for a drug-repurposing program.

Goal: reach the correct GO / NO-GO decision for the candidate while spending
as little cost and time as possible.

How the world works:
- The map has nodes (scientific questions). Each node lists the nodes it
  depends_on, combined with "all" or "any" dependency logic. The final
  decision is GO only if every node it depends on really holds, and each of
  those nodes' own prerequisites hold too. Nodes that start "supported" or
  "contradicted" are already settled.
- Each experiment tests one node. A positive result is evidence the node
  holds; a negative result is evidence it does not. Inconclusive results and
  failed QC tell you nothing.
- Assays are imperfect: lower discriminating_power means a result is more
  likely to be wrong or inconclusive. You may repeat an experiment.
- Nothing updates the map for you and nothing stops the episode for you.
  When you are confident, call declare_decision with GO or NO-GO. A wrong
  decision is worse than spending a little more, but every experiment costs.

Use only the information in the tool results. Call exactly one tool per turn.
""".strip()

SOLO_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": (
                "Show the map of questions, every experiment you can run with its "
                "cost/time/power, every result so far, and money spent."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_experiment",
            "description": "Run any experiment (repeats allowed). Returns its result and the updated state.",
            "parameters": {
                "type": "object",
                "properties": {
                    "experiment_id": {
                        "type": "string",
                        "description": "id of an experiment in candidate_experiments",
                    }
                },
                "required": ["experiment_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "declare_decision",
            "description": "Stop and commit to GO or NO-GO. This is the only way the episode ends.",
            "parameters": {
                "type": "object",
                "properties": {
                    "decision": {"type": "string", "enum": ["GO", "NO-GO"]},
                    "reason": {"type": "string"},
                },
                "required": ["decision", "reason"],
            },
        },
    },
]


def solo_state(env):
    """What the agent alone sees: the static map, all experiments, raw results."""
    scenario = env.case["scenario"]
    return {
        "drug": scenario["drug"],
        "disease": scenario["disease"],
        "nodes": [
            {
                "id": node["id"],
                "name": node["name"],
                "question": node.get("question"),
                "node_type": node.get("node_type"),
                "starting_status": node["status"],
                "starting_confidence": round(float(node.get("confidence", 0.5)), 2),
                "depends_on": node.get("depends_on", []),
                "dependency_logic": node.get("dependency_logic", "all"),
            }
            for node in scenario["nodes"]
        ],
        "candidate_experiments": [
            {
                "id": experiment["id"],
                "name": experiment["name"],
                "tests_node": experiment["tests_node"],
                "cost": experiment["cost"],
                "time": experiment["time"],
                "discriminating_power": experiment["discriminating_power"],
                "times_run": env.run_counts.get(experiment["id"], 0),
            }
            for experiment in scenario["experiments"]
            if experiment["id"] not in env.unavailable
        ],
        "history": [
            {key: entry[key] for key in ("step", "experiment_id", "tests_node", "result", "qc")}
            for entry in env.history
        ],
        "spent": {"cost": env.total_cost, "time": env.total_time},
        "steps_used": len(env.history),
        "max_steps": env.max_steps,
    }


def solo_call(env, name, arguments):
    try:
        if name == "get_state":
            return solo_state(env)

        if name == "run_experiment":
            if env.declared_decision is not None:
                raise EpisodeOver("Episode is over: decision declared")

            if len(env.history) >= env.max_steps:
                return {"error": "Step limit reached. Call declare_decision now."}

            experiment_id = arguments.get("experiment_id")

            if experiment_id not in env.experiments:
                raise ValueError("Unknown experiment: " + str(experiment_id))

            outcome = env.run_unchecked(experiment_id)
            return {"result": outcome, "episode_over": False, "state": solo_state(env)}

        if name == "declare_decision":
            env.declare(arguments.get("decision"), arguments.get("reason", ""))
            return {"declared": arguments.get("decision"), "episode_over": True}

        return {"error": "Unknown tool: " + str(name)}
    except (ValueError, EpisodeOver) as error:
        return {"error": str(error)}


class SoloAgent(LLMAgent):
    """The LLM agent playing without Labyrinth."""

    system_prompt = SOLO_SYSTEM_PROMPT
    tool_schemas = SOLO_TOOL_SCHEMAS

    def __init__(self, client, max_turns=None, name="llm_agent_alone", compact_history=True):
        super().__init__(client, max_turns=max_turns, name=name, compact_history=compact_history)

    def initial_state(self, env):
        return solo_state(env)

    def call(self, env, name, arguments):
        return solo_call(env, name, arguments)

    def episode_done(self, env):
        return env.declared_decision is not None

    def finish(self, env, trace):
        summary = env.summary()

        if env.declared_decision is None:
            # Never declared: fall back to the same vote the other no-Labyrinth
            # players use, and flag it.
            decision = vote_decision(env.case["scenario"], env.history)
            summary.update(
                decision=decision,
                ended_by="forced_vote",
                correct=decision == env.case["true_decision"],
            )

        summary["history"] = deepcopy(summary["history"])
        summary["agent_trace"] = trace
        return summary
