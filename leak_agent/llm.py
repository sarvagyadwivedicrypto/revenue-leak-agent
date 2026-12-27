"""Optional: let an AI model investigate a leak by choosing which checks to run.

Works with Google Gemini or Anthropic Claude, whichever key is in .env. Without
a key the project works fully with the rules in investigate.py.

The model runs the same checks as tools, then writes a report. The report is
verified before use, and the rules take over if anything is wrong.

The shop's name is never sent. Its city, product groups and amounts are.
"""

import json
import os
import re
import time

import requests
from dotenv import load_dotenv

from .investigate import CAUSES, Case, Checks
from .messages import problems

MAX_TURNS = 8
WAITS = (3, 10, 20)  # seconds between tries when the service is busy
BUSY = (429, 500, 502, 503, 504, 529)
START = "Investigate this shop and save your report."

SYSTEM = """You help the salesmen of a small distributor win back shops that are buying less.

Investigate one shop with the tools. Start with leak_facts, then run the checks that could \
explain it. When you have enough evidence, call save_report exactly once.

What the report needs:
- cause: the lead the evidence supports best. Use "unknown" when nothing supports a lead.
- confidence: "medium" when a check directly supports the cause, otherwise "low". Sales data \
cannot prove why a shop left.
- summary: two or three plain sentences for the salesman. Every number must come from a tool result.
- question: the one question the salesman should ask to confirm the cause.
- message_en and message_hi: a WhatsApp message to the shop owner in simple English, and in \
Hinglish (Hindi in Latin letters). Write {shop} where the shop's name goes. Keep each under 400 \
characters, friendly and without blame. Leave out numbers, links, discounts and promises, because \
the salesman has not approved any. Do not tell the owner that their buying is being tracked."""

_CHECK_HELP = {
    "leak_facts": "What was found: type of leak, start date, money per month before and now.",
    "overdue_bills": "Unpaid bills past their due date, and how close they are to the leak start.",
    "group_changes": "Each product group since the leak began, against what the season predicts.",
    "order_pattern": "Whether bills got smaller, less frequent, or both. Also earlier pauses.",
    "nearby_shops": "Whether other shops in the same city began leaking at about the same time.",
}
_TEXT = {"type": "string"}
REPORT_FIELDS = {
    "cause": {"type": "string", "enum": list(CAUSES)},
    "confidence": {"type": "string", "enum": ["low", "medium"]},
    "summary": _TEXT, "question": _TEXT, "message_en": _TEXT, "message_hi": _TEXT,
}
CHECK_SCHEMA = {"type": "object", "properties": {}}
REPORT_SCHEMA = {"type": "object", "properties": REPORT_FIELDS, "required": list(REPORT_FIELDS)}
# (name, description, input schema) for every tool, the same for both services.
TOOLS = [(name, text, CHECK_SCHEMA) for name, text in _CHECK_HELP.items()] + [
    ("save_report", "Save the finished investigation. Call once, after the checks.", REPORT_SCHEMA)
]


class AgentError(RuntimeError):
    """The model could not finish a usable report for this shop."""


class ServiceError(AgentError):
    """The AI service itself refused or failed, so trying more shops is pointless."""


def _post(url: str, headers: dict, body: dict, key: str) -> dict:
    for wait in (*WAITS, None):
        try:
            reply = requests.post(url, json=body, headers=headers, timeout=90)
        except requests.RequestException as error:
            raise ServiceError(f"Could not reach the AI service: {type(error).__name__}") from error
        if reply.status_code not in BUSY or wait is None:
            break
        time.sleep(wait)
    if reply.status_code != 200:
        try:
            body = reply.json()
            if isinstance(body, list):  # Google wraps some errors in a list
                body = body[0]
            detail = str(body["error"]["message"]).replace(key, "[key]")
        except (ValueError, LookupError, TypeError):
            detail = "no details given"
        raise ServiceError(f"AI service error {reply.status_code}: {detail}")
    return reply.json()


# Each service below has the same two methods:
#   ask()            -> the tool calls the model wants, as (id, name, input)
#   answer(results)  -> hands back (id, name, text, failed) for every call


class Claude:
    name = "claude"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, key: str):
        self.key = key
        self.model = os.getenv("CLAUDE_MODEL") or "claude-opus-5-6"
        self.messages: list[dict] = [{"role": "user", "content": START}]
        self.tools = [
            {"name": name, "description": text, "strict": True,
             "input_schema": {"required": [], **schema, "additionalProperties": False}}
            for name, text, schema in TOOLS
        ]

    def ask(self) -> list[tuple[str, str, dict]]:
        reply = _post(self.url, {
            "x-api-key": self.key,
            "anthropic-version": "2026-10-21",
            "anthropic-beta": "server-side-fallback-2026-07-01",
        }, {
            "model": self.model,
            "max_tokens": 16000,
            "system": SYSTEM,
            "tools": self.tools,
            "messages": self.messages,
            "output_config": {"effort": "medium"},
            "cache_control": {"type": "ephemeral"},
            # If a safety check declines the request, the API may retry on another model.
            "fallbacks": "default",
        }, self.key)
        if reply["stop_reason"] != "tool_use":
            raise AgentError(f"The model stopped without a report ({reply['stop_reason']})")
        # Send the whole reply back unchanged. The API needs every block.
        self.messages.append({"role": "assistant", "content": reply["content"]})
        return [(b["id"], b["name"], b["input"]) for b in reply["content"] if b["type"] == "tool_use"]

    def answer(self, results: list[tuple[str, str, str, bool]]) -> None:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": id, "content": text, "is_error": failed}
            for id, _, text, failed in results
        ]})


class Gemini:
    name = "gemini"
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"

    def __init__(self, key: str):
        self.key = key
        self.model = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
        self.steps: list[dict] = [{"type": "user_input", "content": START}]
        self.tools = [
            {"type": "function", "name": name, "description": text, "parameters": schema}
            for name, text, schema in TOOLS
        ]

    def ask(self) -> list[tuple[str, str, dict]]:
        reply = _post(self.url, {"x-goog-api-key": self.key}, {
            "model": self.model,
            "store": False,  # do not keep the conversation on Google's side
            "system_instruction": SYSTEM,
            "tools": self.tools,
            "input": self.steps,
        }, self.key)
        # Send every new step back unchanged. The API needs the thought steps too.
        new = [s for s in reply.get("steps", []) if s.get("type") != "user_input"]
        calls = [(s["id"], s["name"], s.get("arguments") or {})
                 for s in new if s.get("type") == "function_call"]
        if not calls or reply.get("status") in ("failed", "cancelled", "incomplete"):
            raise AgentError(f"The model stopped without a report ({reply.get('status')})")
        self.steps += new
        return calls

    def answer(self, results: list[tuple[str, str, str, bool]]) -> None:
        self.steps += [
            {"type": "function_result", "call_id": id, "name": name,
             "result": [{"type": "text", "text": f"ERROR: {text}" if failed else text}]}
            for id, name, text, failed in results
        ]


SERVICES = {"claude": (Claude, "ANTHROPIC_API_KEY"), "gemini": (Gemini, "GEMINI_API_KEY")}
LABELS = {"claude": "Claude", "gemini": "Gemini"}


def service() -> str | None:
    """Which AI service to use: AI_PROVIDER if set, otherwise the one with a key."""
    load_dotenv()
    wanted = (os.getenv("AI_PROVIDER") or "").strip().lower()
    if wanted and wanted not in SERVICES:
        raise ValueError(f"AI_PROVIDER must be one of: {', '.join(SERVICES)}")
    for name in [wanted] if wanted else SERVICES:
        if os.getenv(SERVICES[name][1]):
            return name
    return None


def connect(name: str):
    """Start a fresh conversation. Each shop gets its own."""
    kind, variable = SERVICES[name]
    return kind(os.environ[variable].strip())


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "").lstrip("0") or "0" for n in re.findall(r"\d[\d,]*", text)}


def check_report(report: dict, evidence: dict) -> list[str]:
    """Reasons to reject the report. An empty list means it is safe to use."""
    if not isinstance(report, dict) or set(report) != set(REPORT_FIELDS):
        return ["the report must have exactly these fields: " + ", ".join(REPORT_FIELDS)]
    if not all(isinstance(v, str) and v.strip() for v in report.values()):
        return ["every field must be text and cannot be empty"]
    found = []
    if report["cause"] not in CAUSES or report["confidence"] not in ("low", "medium"):
        found.append("unknown cause or confidence")
    for field in ("message_en", "message_hi"):
        found += [f"{field}: {p}" for p in problems(report[field])]
    made_up = _numbers(report["summary"]) - _numbers(json.dumps(evidence))
    if made_up:
        found.append(f"summary has numbers that no check returned: {', '.join(sorted(made_up))}")
    return found


def investigate_with_ai(checks: Checks, chat) -> Case:
    """Run the tool loop until the model saves a report that passes our checks."""
    evidence: dict[str, dict] = {}
    for _ in range(MAX_TURNS):
        results = []
        for id, name, given in chat.ask():
            failed = False
            if name == "save_report":
                wrong = check_report(given, evidence)
                if not wrong:
                    return Case(checks.finding, evidence, **given, written_by=chat.name)
                failed, text = True, "Not saved. Fix and call again: " + "; ".join(wrong)
            else:
                try:
                    evidence[name] = checks.run(name)
                    text = json.dumps(evidence[name])
                except KeyError as error:
                    failed, text = True, str(error)
            results.append((id, name, text, failed))
        chat.answer(results)
    raise AgentError(f"No usable report after {MAX_TURNS} turns")
