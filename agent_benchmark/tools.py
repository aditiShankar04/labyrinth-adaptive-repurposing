"""The tools an agent uses to play one episode.

Shared by the LLM agent loop (`agent.py`, OpenAI-style function calling) and
the MCP server (`mcp_server.py`), so both see exactly the same interface.
"""

import json

from agent_benchmark.env import EpisodeOver

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": (
                "Show the current evidence graph (node statuses and confidence), "
                "the experiments you can run now, their cost/time/power and what "
                "each result would do, plus every result so far."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_experiment",
            "description": (
                "Run one currently eligible experiment. Returns its result "
                "(positive / negative / inconclusive, plus QC) and the updated "
                "state. Labyrinth applies its fixed rules to update the graph."
            ),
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
            "description": (
                "Stop now and commit to GO or NO-GO for this drug-disease pair. "
                "Use this only if you are confident further experiments would not "
                "change the answer. The episode also ends on its own when Labyrinth "
                "reaches GO, kills the candidate, or runs out of useful experiments."
            ),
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


def compact_state(env, include_planner_scores=False):
    """Public state with the bulky fields trimmed for an LLM context window."""
    state = env.public_state(include_planner_scores=include_planner_scores)

    for node in state["nodes"]:
        node["confidence"] = round(node["confidence"], 2)

    return state


def call_tool(env, name, arguments, include_planner_scores=False):
    """Execute one tool call. Always returns a JSON-serializable dict; errors
    are returned to the agent as {"error": ...} instead of raised."""
    try:
        if name == "get_state":
            return compact_state(env, include_planner_scores)

        if name == "run_experiment":
            outcome = env.run_experiment(arguments.get("experiment_id"))
            return {
                "result": outcome,
                "episode_over": env.is_done(),
                "state": compact_state(env, include_planner_scores),
            }

        if name == "declare_decision":
            env.declare(arguments.get("decision"), arguments.get("reason", ""))
            return {"declared": arguments.get("decision"), "episode_over": True}

        return {"error": "Unknown tool: " + str(name)}
    except (ValueError, EpisodeOver) as error:
        return {"error": str(error)}


def to_json(value):
    return json.dumps(value, separators=(",", ":"))
