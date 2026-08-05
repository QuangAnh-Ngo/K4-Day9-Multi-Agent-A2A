"""Generic Groq tool-calling agent loop.

Each agent is given a set of read-only data tools plus exactly one
`submit_*` tool. The agent must call data tools to gather real evidence
(never invent values) and finish the turn by calling the submit tool with
its structured findings. On the last allowed turn, tool_choice is forced
to the submit tool so the agent cannot stall indefinitely.
"""
from __future__ import annotations

import json
import time
from typing import Any, Callable

from src.agents.groq_utils import create_with_backoff
from src.config import LLM_TEMPERATURE


class ToolAgent:
    def __init__(
        self,
        name: str,
        model: str,
        system_prompt: str,
        tool_schemas: list[dict],
        submit_tool_name: str,
        python_functions: dict[str, Callable[..., Any]],
        max_turns: int = 6,
    ):
        self.name = name
        self.model = model
        self.system_prompt = system_prompt
        self.tool_schemas = tool_schemas
        self.submit_tool_name = submit_tool_name
        self.python_functions = python_functions
        self.max_turns = max_turns

    def run(self, user_message: str, trace: list[dict]) -> dict:
        messages: list[dict] = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_message},
        ]

        for turn in range(self.max_turns):
            force_submit = turn == self.max_turns - 1
            tool_choice = (
                {"type": "function", "function": {"name": self.submit_tool_name}}
                if force_submit
                else "auto"
            )

            start = time.time()
            try:
                response = create_with_backoff(
                    trace,
                    self.name,
                    model=self.model,
                    messages=messages,
                    tools=self.tool_schemas,
                    tool_choice=tool_choice,
                    temperature=LLM_TEMPERATURE,
                    # Disabled deliberately: with parallel calls the model must guess
                    # arguments for dependent lookups (e.g. get_sellers) before it has
                    # seen the ids from get_items, producing placeholder/hallucinated
                    # arguments. One tool call per turn keeps every call grounded in
                    # the previous tool's real result.
                    parallel_tool_calls=False,
                )
            except Exception as exc:  # noqa: BLE001 - Groq occasionally emits a malformed
                # function-call text block instead of a structured tool_call and returns
                # a 400 tool_use_failed. Nudge the model and retry once instead of crashing.
                trace.append({"agent": self.name, "turn": turn, "error": str(exc)})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous tool call could not be parsed. Call exactly one "
                            "tool now using a valid function call, not plain text."
                        ),
                    }
                )
                response = create_with_backoff(
                    trace,
                    self.name,
                    model=self.model,
                    messages=messages,
                    tools=self.tool_schemas,
                    tool_choice=tool_choice,
                    temperature=LLM_TEMPERATURE,
                    parallel_tool_calls=False,
                )
            latency_ms = round((time.time() - start) * 1000, 1)
            msg = response.choices[0].message

            trace.append(
                {
                    "agent": self.name,
                    "model": self.model,
                    "turn": turn,
                    "latency_ms": latency_ms,
                    "content": msg.content,
                    "tool_calls": [
                        {"name": tc.function.name, "arguments": tc.function.arguments}
                        for tc in (msg.tool_calls or [])
                    ],
                }
            )

            if not msg.tool_calls:
                messages.append({"role": "assistant", "content": msg.content or ""})
                messages.append(
                    {
                        "role": "user",
                        "content": f"You must finish by calling the {self.submit_tool_name} tool.",
                    }
                )
                continue

            assistant_msg = {
                "role": "assistant",
                "content": msg.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in msg.tool_calls
                ],
            }
            messages.append(assistant_msg)

            submitted = None
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}

                if fn_name == self.submit_tool_name:
                    submitted = args
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": "received"}
                    )
                    continue

                fn = self.python_functions.get(fn_name)
                if fn is None:
                    result = {"error": f"unknown tool {fn_name}"}
                else:
                    try:
                        result = fn(**args)
                    except Exception as exc:  # noqa: BLE001 - surface to the model as a tool error
                        result = {"error": str(exc)}

                trace.append(
                    {"agent": self.name, "tool_result": {"name": fn_name, "result": result}}
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, default=str),
                    }
                )

            if submitted is not None:
                return submitted

        raise RuntimeError(f"{self.name} did not call {self.submit_tool_name} within {self.max_turns} turns")
