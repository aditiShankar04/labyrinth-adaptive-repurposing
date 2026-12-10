"""LLM agent that chooses experiments through tool calls.

The agent sees the same information as Labyrinth's planner (never the hidden
results), calls `run_experiment` one experiment at a time, and may stop early
with `declare_decision`. Labyrinth's fixed rules still apply every result to
the graph -- the agent only decides *which* experiment to run and *when to
stop*.

Works with any OpenAI-compatible chat-completions endpoint that supports tool
calling. Defaults to Groq (the provider the rest of Labyrinth uses):

    export LLM_API_KEY=...            # or GROQ_API_KEY
    export LLM_MODEL=qwen/qwen3.8-27b # optional
    export LLM_BASE_URL=https://api.groq.com/openai/v1  # optional

Local models through Ollama (no key needed; any placeholder works):

    export LLM_API_KEY=ollama
    export LLM_BASE_URL=http://localhost:11434/v1
    export LLM_MODEL=qwen3.5:4b
    export LLM_REASONING_EFFORT=none   # optional: turn off "thinking" (much faster)
"""

import json
import os
import time
import urllib.error
import urllib.request

from agent_benchmark.tools import TOOL_SCHEMAS, call_tool, compact_state, to_json

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "qwen/qwen3.8-27b"

SYSTEM_PROMPT = """
You are planning experiments for a drug-repurposing program.

Goal: reach the correct GO / NO-GO decision for the candidate while spending
as little cost and time as possible.

How the world works:
- The evidence graph has nodes (scientific questions). The final decision is
  GO once every node it depends on is supported (respecting "all" / "any"
  dependency logic).
- You can only run experiments listed in candidate_experiments. Each tests one
  node. When a result comes back, a fixed rule updates the graph:
  positive -> node supported; negative -> the experiment's if_negative action
  (prune / kill / reprioritize / restrict / more_evidence / repeat_or_*);
  inconclusive or failed QC usually means the experiment must be repeated.
  A negative result on a "kill" experiment with negative_scope "candidate"
  ends the program as NO-GO.
- Assays are imperfect: lower discriminating_power means a result is more
  likely to be wrong or inconclusive.
- The episode ends automatically when the graph reaches GO, the candidate is
  killed, or no useful experiments remain. You may also stop early with
  declare_decision if you are confident; a wrong decision is worse than
  spending a little more.

Use only the information in the tool results. Call exactly one tool per turn.
""".strip()


class ChatClient:
    """Minimal OpenAI-compatible chat-completions client (standard library)."""

    def __init__(self, api_key=None, model=None, base_url=None, timeout=60, max_retries=4,
                 temperature=0.0, reasoning_effort=None):
        self.api_key = api_key or os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY")
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_MODEL)
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort or os.environ.get("LLM_REASONING_EFFORT")

        if not self.api_key:
            raise RuntimeError("Set LLM_API_KEY (or GROQ_API_KEY) to run the LLM agent.")

    def complete(self, messages, tools):
        payload = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }

        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort

        body = json.dumps(payload).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=body,
            headers={
                "Authorization": "Bearer " + self.api_key,
                "Content-Type": "application/json",
                "User-Agent": "labyrinth-agent-benchmark",
            },
        )

        for attempt in range(self.max_retries + 1):
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    reply = json.loads(response.read())
                return reply["choices"][0]["message"], reply.get("usage", {})
            except urllib.error.HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or attempt == self.max_retries:
                    detail = error.read().decode(errors="replace")[:500]
                    raise RuntimeError(f"LLM request failed ({error.code}): {detail}") from error
            except (urllib.error.URLError, TimeoutError) as error:
                if attempt == self.max_retries:
                    raise RuntimeError("LLM request failed: " + str(error)) from error

            time.sleep(2 ** attempt)

        raise RuntimeError("unreachable")


def shrink_old_states(messages):
    """Drop the bulky "state" from earlier tool results and the opening state."""
    for message in messages:
        if message["role"] == "tool" and '"state":' in message["content"]:
            content = json.loads(message["content"])
            content.pop("state", None)
            message["content"] = to_json(content)
        elif message["role"] == "tool" and '"candidate_experiments":' in message["content"]:
            message["content"] = to_json({"note": "older state removed; see the latest state"})
        elif message["role"] == "user" and message["content"].startswith("Here is the starting state"):
            message["content"] = "The starting state was shown here; see the latest state below."


class LLMAgent:
    """Plays one episode by letting the model call tools until the episode ends."""

    def __init__(self, client, include_planner_scores=False, max_turns=None, name=None,
                 compact_history=True):
        self.client = client
        self.compact_history = compact_history
        self.include_planner_scores = include_planner_scores
        self.max_turns = max_turns
        self.name = name or ("llm_agent_with_scores" if include_planner_scores else "llm_agent")

    # Hooks, overridden by the no-Labyrinth agent in `solo.py`.
    system_prompt = SYSTEM_PROMPT
    tool_schemas = TOOL_SCHEMAS

    def initial_state(self, env):
        return compact_state(env, self.include_planner_scores)

    def call(self, env, name, arguments):
        return call_tool(env, name, arguments, self.include_planner_scores)

    def episode_done(self, env):
        return env.is_done()

    def finish(self, env, trace):
        summary = env.summary()
        summary["agent_trace"] = trace
        return summary

    def run(self, env):
        max_turns = self.max_turns or env.max_steps * 2 + 5
        messages = [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": "Here is the starting state. Choose your first action.\n"
                + to_json(self.initial_state(env)),
            },
        ]
        trace = {"turns": 0, "invalid_actions": 0, "no_tool_turns": 0,
                 "prompt_tokens": 0, "completion_tokens": 0, "error": None}

        try:
            while not self.episode_done(env) and trace["turns"] < max_turns:
                trace["turns"] += 1
                message, usage = self.client.complete(messages, self.tool_schemas)
                trace["prompt_tokens"] += usage.get("prompt_tokens", 0)
                trace["completion_tokens"] += usage.get("completion_tokens", 0)
                tool_calls = message.get("tool_calls") or []
                messages.append(
                    {
                        "role": "assistant",
                        "content": message.get("content") or "",
                        **({"tool_calls": tool_calls[:1]} if tool_calls else {}),
                    }
                )

                if not tool_calls:
                    trace["no_tool_turns"] += 1
                    messages.append(
                        {"role": "user", "content": "Call one tool: run_experiment or declare_decision."}
                    )
                    continue

                # Only the first call per turn is executed, so each action sees
                # the result of the previous one.
                call = tool_calls[0]
                name = call["function"]["name"]

                try:
                    arguments = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    arguments = {}

                result = self.call(env, name, arguments)

                if "error" in result:
                    trace["invalid_actions"] += 1

                # Keep the context small: only the newest tool result carries the
                # full state; older ones shrink to just what happened. The full
                # history of results is always inside the newest state.
                if self.compact_history and ("state" in result or "candidate_experiments" in result):
                    shrink_old_states(messages)

                messages.append(
                    {"role": "tool", "tool_call_id": call.get("id", "call"), "content": to_json(result)}
                )
        except RuntimeError as error:
            trace["error"] = str(error)

        return self.finish(env, trace)
