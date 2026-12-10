"""Expose the benchmark as an MCP server, so any MCP client (Claude Desktop,
Claude Code, an agent framework) can play a case through tool calls.

Install the optional dependency first:
    pip install mcp

Run (stdio transport):
    python3 agent_benchmark/mcp_server.py

Example Claude Code registration:
    claude mcp add labyrinth-bench -- python3 /path/to/repo/agent_benchmark/mcp_server.py

Hidden truth is only revealed by `score_episode` after the episode is over.
"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_benchmark.cases import load_cases  # noqa: E402
from agent_benchmark.env import LabyrinthEnv  # noqa: E402
from agent_benchmark.tools import call_tool  # noqa: E402

try:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # pragma: no cover - optional dependency
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        FastMCP = None


class BenchmarkSession:
    """Holds the one episode an MCP client is currently playing."""

    def __init__(self, cases):
        self.cases = {case["case_id"]: case for case in cases}
        self.env = None

    def list_cases(self):
        return [
            {"case_id": case["case_id"], "scenario": case["scenario_key"], "kind": case["kind"],
             "noise": case["noise"]}
            for case in self.cases.values()
        ]

    def start_case(self, case_id):
        if case_id not in self.cases:
            return {"error": "Unknown case_id: " + case_id}

        self.env = LabyrinthEnv(self.cases[case_id])
        return call_tool(self.env, "get_state", {})

    def act(self, name, arguments):
        if self.env is None:
            return {"error": "Call start_case first."}

        return call_tool(self.env, name, arguments)

    def score(self):
        if self.env is None:
            return {"error": "Call start_case first."}

        if not self.env.is_done():
            return {"error": "Episode is still running."}

        return self.env.summary()


def build_server(session):
    server = FastMCP("labyrinth-agent-benchmark")

    @server.tool()
    def list_cases() -> list:
        """List benchmark cases (id, scenario, historical or semisynthetic, noise)."""
        return session.list_cases()

    @server.tool()
    def start_case(case_id: str) -> dict:
        """Start a new episode on one case and return its starting state."""
        return session.start_case(case_id)

    @server.tool()
    def get_state() -> dict:
        """Current evidence graph, eligible experiments, and results so far."""
        return session.act("get_state", {})

    @server.tool()
    def run_experiment(experiment_id: str) -> dict:
        """Run one eligible experiment; Labyrinth's rules apply the result."""
        return session.act("run_experiment", {"experiment_id": experiment_id})

    @server.tool()
    def declare_decision(decision: str, reason: str = "") -> dict:
        """Stop early and commit to GO or NO-GO."""
        return session.act("declare_decision", {"decision": decision, "reason": reason})

    @server.tool()
    def score_episode() -> dict:
        """After the episode ends: the right answer, your answer, cost and steps."""
        return session.score()

    return server


def main():
    if FastMCP is None:
        sys.exit('The MCP server needs the optional "mcp" package: pip install mcp')

    build_server(BenchmarkSession(load_cases())).run()


if __name__ == "__main__":
    main()
