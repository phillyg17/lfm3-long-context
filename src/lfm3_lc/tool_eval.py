"""
Executable / schema-verifiable native LFM3 tool-calling preservation and long-context
agent-history transfer suite (todo.md §10).

Matches the exact native tool-call grammar in `models/LFM3-1.7B/chat_template.jinja`:
    <tool_call>
    <function=tool_name>
    <parameter=arg_name>
    arg_value
    </parameter>
    </function>
    </tool_call>

Provides two explicitly distinct suites:
  1. `short_tool_preservation` (`n=60`, `<1K` tokens): single-turn multi-tool selection,
     strict JSON-schema validation, and exact executable argument verification across 8 tools.
     (Explicitly labeled a custom executable tool subset, NOT full BFCL.)
  2. `long_agent_tool_history` (`n=30`, `~14K–16K` tokens > `L0=8192`): untouched multi-turn
     agent tool-call & tool-response history requiring retrieving a specific earlier record
     amid dozens of competing tool logs and issuing a schema-valid executable tool call.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from lfm3_lc.provenance import sha256_text
from lfm3_lc.scoring import parse_lfm3_output


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_order_status",
            "description": "Retrieve shipping and billing status for a customer order by order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Unique order identifier, e.g. ORD-482910"},
                    "include_tracking": {"type": "boolean", "description": "Whether to include carrier tracking events"},
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": "Issue a full or partial refund for a verified order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "Unique order identifier"},
                    "amount_cents": {"type": "integer", "description": "Refund amount in integer cents"},
                    "reason": {"type": "string", "enum": ["damaged", "late_delivery", "duplicate_charge", "customer_request"]},
                },
                "required": ["order_id", "amount_cents", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_meeting",
            "description": "Schedule a calendar meeting with title, date, start_hour_utc, and duration_minutes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string", "description": "ISO date YYYY-MM-DD"},
                    "start_hour_utc": {"type": "integer"},
                    "duration_minutes": {"type": "integer"},
                },
                "required": ["title", "date", "start_hour_utc", "duration_minutes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_telemetry_metric",
            "description": "Query a service telemetry metric over a time window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "metric": {"type": "string", "enum": ["latency_p99", "error_rate", "cpu_pct", "memory_mb"]},
                    "window_minutes": {"type": "integer"},
                },
                "required": ["service", "metric", "window_minutes"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rotate_service_token",
            "description": "Rotate an API credential for a service deployment.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "environment": {"type": "string", "enum": ["staging", "production"]},
                    "token_id": {"type": "string"},
                },
                "required": ["service", "environment", "token_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_currency",
            "description": "Convert a monetary amount from one ISO currency code to another.",
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number"},
                    "from_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CAD"]},
                    "to_currency": {"type": "string", "enum": ["USD", "EUR", "GBP", "JPY", "CAD"]},
                },
                "required": ["amount", "from_currency", "to_currency"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "Create an engineering incident ticket with severity and owner team.",
            "parameters": {
                "type": "object",
                "properties": {
                    "incident_code": {"type": "string"},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "owner_team": {"type": "string"},
                },
                "required": ["incident_code", "severity", "owner_team"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "archive_record",
            "description": "Archive a verified document record into cold storage.",
            "parameters": {
                "type": "object",
                "properties": {
                    "record_id": {"type": "string"},
                    "checksum": {"type": "string"},
                    "retention_days": {"type": "integer"},
                },
                "required": ["record_id", "checksum", "retention_days"],
            },
        },
    },
]

TOOL_BY_NAME: dict[str, dict[str, Any]] = {t["function"]["name"]: t["function"] for t in TOOL_DEFINITIONS}

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)


def _coerce_param_value(raw_val: str, schema_type: str | None) -> tuple[Any, bool]:
    val = raw_val.strip()
    if schema_type == "integer":
        if re.fullmatch(r"-?\d+", val):
            return int(val), True
        return val, False
    if schema_type == "number":
        try:
            return float(val), True
        except ValueError:
            return val, False
    if schema_type == "boolean":
        low = val.lower()
        if low == "true":
            return True, True
        if low == "false":
            return False, True
        return val, False
    if schema_type in {"array", "object"}:
        try:
            parsed = json.loads(val)
            ok = isinstance(parsed, list if schema_type == "array" else dict)
            return parsed, ok
        except json.JSONDecodeError:
            return val, False
    return val, True


def parse_lfm3_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse native LFM3 `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>` blocks."""
    calls: list[dict[str, Any]] = []
    for block in _TOOL_CALL_BLOCK_RE.findall(text or ""):
        fm = _FUNC_BLOCK_RE.search(block)
        if not fm:
            continue
        fname = fm.group(1).strip()
        body = fm.group(2)
        schema_props = TOOL_BY_NAME.get(fname, {}).get("parameters", {}).get("properties", {})
        args: dict[str, Any] = {}
        type_errors: list[str] = []
        for pname, pval in _PARAM_BLOCK_RE.findall(body):
            pname = pname.strip()
            expected_type = schema_props.get(pname, {}).get("type")
            coerced, ok = _coerce_param_value(pval, expected_type)
            args[pname] = coerced
            if not ok:
                type_errors.append(f"{pname}:expected_{expected_type}")
        calls.append({"name": fname, "arguments": args, "type_errors": type_errors})
    return calls


def validate_and_grade_tool_response(
    raw_generation: str,
    *,
    expected_tool: str | None,
    expected_args: dict[str, Any] | None,
    thinking_requested: bool,
    template_opened_think: bool,
    hit_cap: bool,
) -> dict[str, Any]:
    """
    Strictly grade a model tool-call response:
      1. Extracts post-`</think>` final text using the frozen thinking parser.
      2. Parses native LFM3 `<tool_call>` blocks.
      3. Validates tool name, JSON-schema required fields, disallowed extra fields, types, enums.
      4. Verifies exact executable argument equality against `expected_args`.
      5. Also enforces `not hit_cap` and `closed_think` when thinking was opened.
    """
    parsed = parse_lfm3_output(
        raw_generation,
        thinking_requested=thinking_requested,
        template_opened_think=template_opened_think,
    )
    final_text = parsed.final_text
    calls = parse_lfm3_tool_calls(final_text)
    completion_ok = (not hit_cap) and (not parsed.thinking_opened or parsed.thinking_closed)

    if expected_tool is None:
        # Negative control: model should answer in text WITHOUT invoking any tool
        no_call_ok = len(calls) == 0 and bool(final_text.strip())
        passed = 1.0 if (no_call_ok and completion_ok) else 0.0
        return {
            "passed": passed,
            "raw_pass": 1.0 if no_call_ok else 0.0,
            "schema_valid": bool(len(calls) == 0),
            "tool_name_match": bool(len(calls) == 0),
            "args_exact_match": bool(len(calls) == 0),
            "parsed_calls": calls,
            "error": None if passed >= 1.0 else ("unexpected_tool_call" if calls else "incomplete_or_empty"),
            "opened_think": parsed.thinking_opened,
            "closed_think": parsed.thinking_closed,
            "spurious_think_tag": parsed.spurious_think_tag,
        }

    if len(calls) != 1:
        return {
            "passed": 0.0,
            "raw_pass": 0.0,
            "schema_valid": False,
            "tool_name_match": False,
            "args_exact_match": False,
            "parsed_calls": calls,
            "error": "missing_tool_call" if len(calls) == 0 else "multiple_tool_calls",
            "opened_think": parsed.thinking_opened,
            "closed_think": parsed.thinking_closed,
            "spurious_think_tag": parsed.spurious_think_tag,
        }

    call = calls[0]
    fname = call["name"]
    args = call["arguments"]
    schema = TOOL_BY_NAME.get(fname)
    schema_errors: list[str] = list(call["type_errors"])
    if schema is None:
        schema_errors.append(f"unknown_tool:{fname}")
    else:
        params = schema["parameters"]
        props = params["properties"]
        for req in params.get("required", []):
            if req not in args:
                schema_errors.append(f"missing_required:{req}")
        for k, v in args.items():
            if k not in props:
                schema_errors.append(f"unexpected_arg:{k}")
                continue
            pdef = props[k]
            if "enum" in pdef and v not in pdef["enum"]:
                schema_errors.append(f"enum_violation:{k}={v!r}")

    schema_valid = len(schema_errors) == 0
    name_match = fname == expected_tool

    args_match = False
    if name_match and schema_valid and expected_args is not None:
        args_match = True
        for k, exp_v in expected_args.items():
            if k not in args:
                args_match = False
                break
            got_v = args[k]
            if isinstance(exp_v, float):
                if not isinstance(got_v, (int, float)) or abs(float(got_v) - exp_v) > 1e-4:
                    args_match = False
                    break
            elif isinstance(exp_v, str):
                if str(got_v).strip() != exp_v.strip():
                    args_match = False
                    break
            elif got_v != exp_v:
                args_match = False
                break
        # Reject unexpected extra optional args that differ from expected_args keys
        if set(args.keys()) != set(expected_args.keys()):
            args_match = False

    raw_pass = 1.0 if (schema_valid and name_match and args_match) else 0.0
    passed = 1.0 if (raw_pass >= 1.0 and completion_ok) else 0.0
    err = None
    if passed < 1.0:
        if not name_match:
            err = f"wrong_tool:{fname}"
        elif not schema_valid:
            err = ";".join(schema_errors)
        elif not args_match:
            err = "arg_mismatch"
        else:
            err = "incomplete_or_cap_hit"

    return {
        "passed": passed,
        "raw_pass": raw_pass,
        "schema_valid": schema_valid,
        "tool_name_match": name_match,
        "args_exact_match": args_match,
        "parsed_calls": calls,
        "error": err,
        "opened_think": parsed.thinking_opened,
        "closed_think": parsed.thinking_closed,
        "spurious_think_tag": parsed.spurious_think_tag,
    }


def generate_short_tool_preservation_items(
    *,
    partition: str = "confirm",
    num_items: int = 60,
) -> list[dict[str, Any]]:
    """Generate `num_items` deterministic short-context executable tool-calling items."""
    seed = {"pilot": 7100, "dev": 7200, "confirm": 7500}[partition]
    rng = random.Random(seed)
    sys_prompt = (
        "You are a precise assistant with access to tools. When a tool is required to fulfill "
        "the user request, call ONLY the single appropriate tool with exact schema-compliant arguments. "
        "If no tool is needed, reply concisely in plain text without calling a tool."
    )

    services = ["auth-api", "billing-worker", "search-gateway", "edge-proxy", "ledger-sync", "media-ingest"]
    teams = ["platform-core", "payments-eng", "search-infra", "security-ops", "storage-sre"]
    reasons = ["damaged", "late_delivery", "duplicate_charge", "customer_request"]
    metrics = ["latency_p99", "error_rate", "cpu_pct", "memory_mb"]
    currencies = ["USD", "EUR", "GBP", "JPY", "CAD"]
    sevs = ["sev1", "sev2", "sev3"]

    items: list[dict[str, Any]] = []
    for i in range(num_items):
        kind = i % 9
        iid = f"tool_short_{partition}_{i:04d}"
        if kind == 0:
            oid = f"ORD-{rng.randint(100000, 999999)}"
            inc = bool(i % 2 == 0)
            q = (
                f"Check the status of order {oid} and "
                + ("include carrier tracking details." if inc else "do not include carrier tracking details.")
            )
            exp_tool, exp_args = "lookup_order_status", {"order_id": oid, "include_tracking": inc}
        elif kind == 1:
            oid = f"ORD-{rng.randint(100000, 999999)}"
            cents = rng.randint(5, 450) * 100
            rsn = rng.choice(reasons)
            q = f"Process a refund of {cents} cents for order {oid} with reason '{rsn}'."
            exp_tool, exp_args = "issue_refund", {"order_id": oid, "amount_cents": cents, "reason": rsn}
        elif kind == 2:
            day = rng.randint(10, 28)
            hr = rng.randint(8, 19)
            dur = rng.choice([30, 45, 60])
            title = f"Q{(i % 4) + 1} Sync {rng.randint(10, 99)}"
            date_s = f"2026-11-{day:02d}"
            q = f"Schedule a meeting titled '{title}' on {date_s} starting at {hr}:00 UTC for {dur} minutes."
            exp_tool, exp_args = "schedule_meeting", {
                "title": title,
                "date": date_s,
                "start_hour_utc": hr,
                "duration_minutes": dur,
            }
        elif kind == 3:
            svc = rng.choice(services)
            met = rng.choice(metrics)
            win = rng.choice([15, 30, 60, 120])
            q = f"Fetch the {met} telemetry metric for service {svc} over the last {win} minutes."
            exp_tool, exp_args = "query_telemetry_metric", {"service": svc, "metric": met, "window_minutes": win}
        elif kind == 4:
            svc = rng.choice(services)
            env = rng.choice(["staging", "production"])
            tid = f"TOK-{rng.randint(10000, 99999)}"
            q = f"Rotate credential token {tid} for service {svc} in the {env} environment."
            exp_tool, exp_args = "rotate_service_token", {"service": svc, "environment": env, "token_id": tid}
        elif kind == 5:
            c1 = rng.choice(currencies)
            c2 = rng.choice([c for c in currencies if c != c1])
            amt = round(rng.uniform(25.0, 950.0), 2)
            q = f"Convert {amt} {c1} into {c2}."
            exp_tool, exp_args = "convert_currency", {"amount": amt, "from_currency": c1, "to_currency": c2}
        elif kind == 6:
            code = f"INC-{rng.randint(1000, 9999)}"
            sev = rng.choice(sevs)
            team = rng.choice(teams)
            q = f"Open a {sev} incident ticket with code {code} assigned to team {team}."
            exp_tool, exp_args = "create_incident_ticket", {"incident_code": code, "severity": sev, "owner_team": team}
        elif kind == 7:
            rid = f"REC-{rng.randint(100000, 999999)}"
            chk = f"sha{rng.getrandbits(40):010x}"
            days = rng.choice([90, 180, 365])
            q = f"Archive record {rid} with checksum {chk} for {days} retention days."
            exp_tool, exp_args = "archive_record", {"record_id": rid, "checksum": chk, "retention_days": days}
        else:
            # Explicit no-tool negative control
            a, b = rng.randint(11, 39), rng.randint(11, 39)
            q = f"Explain in one sentence what HTTP status code 404 means (and mention {a + b}). Do not call any tool."
            exp_tool, exp_args = None, None

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": q},
        ]
        items.append(
            {
                "item_id": iid,
                "partition": partition,
                "role": "preservation",
                "task": "short_tool_preservation",
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "expected_tool": exp_tool,
                "expected_args": exp_args,
                "prompt_sha256": sha256_text(json.dumps(messages, sort_keys=True)),
            }
        )
    return items


def generate_long_agent_tool_history_items(
    *,
    partition: str = "confirm",
    num_items: int = 30,
    num_history_turns: int = 90,
    generator_seed: int | None = None,
    id_prefix: str | None = None,
) -> list[dict[str, Any]]:
    """
    Generate `num_items` untouched multi-turn agent tool-history transfer/preservation items
    (`~14K–16K` tokens each, strictly above `L0=8192` so causal logit scaling activates).

    Each item places a target audit record inside an earlier tool response (~25% depth) amid
    `num_history_turns` realistic tool calls/responses, then asks the agent to invoke
    `archive_record` with the exact `record_id`, `checksum`, and `retention_days` for a
    specified project codename from earlier in the session!
    """
    seed = int(generator_seed) if generator_seed is not None else {"pilot": 8100, "dev": 8200, "confirm": 8500}[partition]
    rng = random.Random(seed)
    sys_prompt = (
        "You are an operations agent reviewing prior tool-execution logs in this session. "
        "When asked to archive a specific project's verified record, find the exact record_id, "
        "checksum, and retention_days from the earlier tool responses and call `archive_record`."
    )
    adjs = ["amber", "cobalt", "emerald", "granite", "harbor", "indigo", "lunar", "nordic", "quartz", "summit"]
    nouns = ["atlas", "beacon", "cedar", "falcon", "glacier", "kestrel", "lantern", "nexus", "ridge", "zephyr"]

    items: list[dict[str, Any]] = []
    prefix = id_prefix or f"agent_hist_{partition}"
    for i in range(num_items):
        iid = f"{prefix}_{i:04d}"
        target_turn = max(4, int(round(0.25 * num_history_turns)))
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]

        used_projects: set[str] = set()
        target_info: dict[str, Any] | None = None

        for t in range(num_history_turns):
            while True:
                proj = f"{rng.choice(adjs)}-{rng.choice(nouns)}-{rng.randint(100, 999)}"
                if proj not in used_projects:
                    used_projects.add(proj)
                    break
            oid = f"ORD-{rng.randint(100000, 999999)}"
            rid = f"REC-{rng.randint(100000, 999999)}"
            chk = f"chk{rng.getrandbits(48):012x}"
            days = rng.choice([90, 180, 365, 730])
            # Pad each tool response with realistic structured audit metadata (~160-200 tokens/turn)
            payload = {
                "project": proj,
                "order_id": oid,
                "record_id": rid,
                "checksum": chk,
                "retention_days": days,
                "region": rng.choice(["us-east-1", "eu-central-1", "ap-northeast-1"]),
                "status": "verified",
                "audit_notes": (
                    f"Automated ledger verification completed for {proj} under batch {t:03d}; "
                    f"integrity digest matched primary replica without drift across all storage shards."
                ),
            }
            messages.append({"role": "user", "content": f"Inspect order {oid} for project {proj}."})
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "lookup_order_status",
                                "arguments": {"order_id": oid, "include_tracking": False},
                            },
                        }
                    ],
                }
            )
            messages.append({"role": "tool", "tool_call_id": f"call_{t:03d}", "content": json.dumps(payload)})

            if t == target_turn:
                target_info = {
                    "project": proj,
                    "record_id": rid,
                    "checksum": chk,
                    "retention_days": days,
                }

        assert target_info is not None
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Now call `archive_record` for project '{target_info['project']}' using the exact "
                    f"record_id, checksum, and retention_days returned in its tool response earlier."
                ),
            }
        )
        items.append(
            {
                "item_id": iid,
                "partition": partition,
                "role": "transfer",
                "task": "long_agent_tool_history",
                "messages": messages,
                "tools": TOOL_DEFINITIONS,
                "expected_tool": "archive_record",
                "expected_args": {
                    "record_id": target_info["record_id"],
                    "checksum": target_info["checksum"],
                    "retention_days": target_info["retention_days"],
                },
                "target_turn": target_turn,
                "num_history_turns": num_history_turns,
                "prompt_sha256": sha256_text(json.dumps(messages, sort_keys=True)),
            }
        )
    return items
