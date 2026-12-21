"""
qwen_agent: run Qwen (self-hosted, via the max-llm tunnel) as a tool-using
agent INSIDE gswitch. Qwen gets gswitch's own Google tools, calls them as the
signed-in user (or a pooled account), reads what it needs, and returns one
condensed report for an orchestrator (Claude / ChatGPT) to write from.

Safety model:
  - Default: read-only tools only (information gathering).
  - allow_write=True adds send/edit/create/delete tools. Only set it when the
    user's request explicitly asks for a change.
  - qwen_agent and the raw LLM tools are never exposed to Qwen (no recursion).
"""

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import httpx
from mcp.types import ToolAnnotations

from core.server import server
from core.utils import UserInputError
from glocalllm.llm_tools import _base_url, _headers, _TIMEOUT, _unreachable

logger = logging.getLogger(__name__)

# Information-gathering tools Qwen gets by default (all read-only).
READ_TOOLS = [
    "search_drive_files", "list_drive_items", "get_drive_file_content",
    "search_docs", "list_docs_in_folder", "get_doc_as_markdown", "get_doc_content",
    "list_document_comments", "manage_doc_tab",  # manage_doc_tab only for action=list in read mode
    "search_gmail_messages", "get_gmail_message_content",
    "get_gmail_messages_content_batch", "get_gmail_thread_content",
    "get_gmail_threads_content_batch", "get_gmail_attachment_content",
    "list_spreadsheets", "get_spreadsheet_info", "read_sheet_values",
    "list_calendars", "get_events",
    "get_presentation", "get_page",
    "get_form", "list_form_responses", "get_form_response",
    "list_task_lists", "list_tasks", "get_task",
    "search_contacts", "list_contacts", "get_contact",
]

# Added only with allow_write=True.
WRITE_TOOLS = [
    "send_gmail_message", "draft_gmail_message", "modify_gmail_message_labels",
    "create_doc", "modify_doc_text", "find_and_replace_doc", "insert_doc_elements",
    "update_paragraph_style", "batch_update_doc", "manage_document_comment",
    "create_drive_file", "update_drive_file", "create_drive_folder", "copy_drive_file",
    "modify_sheet_values", "create_spreadsheet", "create_sheet",
    "manage_event", "manage_task", "manage_task_list",
    "create_presentation", "batch_update_presentation",
]

NEVER = {"qwen_agent", "ask_local_model", "list_local_models"}
_MAX_RESULT_CHARS = int(os.getenv("QWEN_AGENT_MAX_RESULT_CHARS", "60000"))

SYSTEM = """You are a research agent with access to the user's Google Workspace
(Drive, Docs, Gmail, Sheets, Calendar, Slides, Forms, Tasks, Contacts) through tools.
Work step by step: search, open the relevant items, read them, and keep going until
you have what the task needs. Prefer several targeted searches over guessing.
Quote exact text when a claim matters, and name the source (doc title / email subject
+ date) for every fact. Never invent content you did not read through a tool.
{write_rule}
When done, reply with ONE condensed report (no tool call): key findings first,
then supporting details with sources, then gaps or things you could not find.
The report goes to another model that will do the final writing."""

WRITE_RULE_OFF = "You can only read. Do not attempt to send, edit, create or delete anything."
WRITE_RULE_ON = ("You may make changes (send, edit, create, delete) ONLY where the task "
                 "explicitly asks for that change. Everything else: read only.")


def _short(desc: str, limit: int = 300) -> str:
    desc = (desc or "").strip().split("\n\n")[0]
    return desc[:limit]


async def _openai_tools(names: List[str]) -> List[Dict[str, Any]]:
    wanted = set(names)
    out = []
    for t in await server.list_tools(run_middleware=False):
        if t.name in NEVER or t.name not in wanted:
            continue
        params = dict(t.parameters or {"type": "object", "properties": {}})
        props = dict(params.get("properties") or {})
        props.pop("user_google_email", None)  # account is fixed per run by the caller
        params["properties"] = props
        if "required" in params:
            params["required"] = [r for r in params["required"] if r != "user_google_email"]
        out.append({"type": "function", "function": {
            "name": t.name, "description": _short(t.description or ""), "parameters": params}})
    return out


def _result_text(res: Any, cap: int = _MAX_RESULT_CHARS) -> str:
    parts = []
    for block in getattr(res, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(text)
    if not parts and getattr(res, "structured_content", None) is not None:
        parts.append(json.dumps(res.structured_content)[:cap])
    text = "\n".join(parts) or "(empty result)"
    if len(text) > cap:
        text = text[:cap] + f"\n…[truncated {len(text) - cap} chars]"
    return text


@server.tool(
    annotations=ToolAnnotations(
        title="Qwen Research Agent",
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    ),
)
async def qwen_agent(
    task: str,
    user_google_email: Optional[str] = None,
    allow_write: bool = False,
    tools: Optional[List[str]] = None,
    max_steps: int = 20,
    model: Optional[str] = None,
    max_result_chars: int = _MAX_RESULT_CHARS,
) -> str:
    """
    Hand a whole information-gathering job to Qwen (self-hosted on max-llm). Qwen
    uses gswitch's Google tools itself — searches Drive/Gmail/Docs/Sheets, reads
    what it finds — and returns ONE condensed, sourced report for you to write from.
    Use for bulk reading/extraction so the orchestrator doesn't spend its own context.

    Args:
        task: What to find, read and condense. Be specific (folders, people, dates, what to extract).
        user_google_email: Which account Qwen acts as (pooled accounts); omit for the signed-in one.
        allow_write: Default False = read-only. Set True ONLY when the user explicitly asks
            for a change (send, edit, create, delete); Qwen is told to change only what the task asks.
        tools: Optional explicit tool-name list to give Qwen instead of the defaults.
        max_steps: Cap on Qwen's tool-calling rounds (default 20).
        model: Override the model id.
        max_result_chars: Per-tool-result cap fed to Qwen (default 60000). Raise for very
            long docs, lower to keep many-document jobs within Qwen's context.

    Returns:
        Qwen's condensed report, followed by a trace of the tool calls it made.
    """
    if not task or not task.strip():
        raise UserInputError("'task' is required.")
    names = list(tools) if tools else READ_TOOLS + (WRITE_TOOLS if allow_write else [])
    if not allow_write:
        names = [n for n in names if n not in WRITE_TOOLS]
    oa_tools = await _openai_tools(names)
    if not oa_tools:
        raise UserInputError("No usable tools for this run (check service list / tool names).")

    sys_prompt = SYSTEM.format(write_rule=WRITE_RULE_ON if allow_write else WRITE_RULE_OFF)
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": task},
    ]
    chosen_model = model or os.getenv("LOCAL_LLM_MODEL", "").strip() or None
    trace: List[str] = []
    started = time.time()

    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        if not chosen_model:
            try:
                r = await client.get(f"{_base_url()}/models", headers=_headers())
                r.raise_for_status()
                chosen_model = r.json()["data"][0]["id"]
            except (httpx.ConnectError, httpx.ConnectTimeout) as e:
                raise _unreachable(e)

        for step in range(max(1, max_steps)):
            try:
                r = await client.post(
                    f"{_base_url()}/chat/completions",
                    headers=_headers(),
                    json={"model": chosen_model, "messages": messages, "tools": oa_tools,
                          "max_tokens": 8192, "temperature": 0.3},
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as e:
                raise _unreachable(e)
            if r.status_code >= 400:
                raise UserInputError(f"Qwen error {r.status_code}: {r.text[:400]}")
            msg = r.json()["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            if not calls:
                report = (msg.get("content") or "").strip() or "(Qwen returned no text)"
                footer = (f"\n\n---\nqwen_agent: {step} tool round(s), {len(trace)} call(s), "
                          f"{int(time.time() - started)}s, model {chosen_model}, "
                          f"{'read+write' if allow_write else 'read-only'}"
                          f"{', as ' + user_google_email if user_google_email else ''}\n"
                          + "\n".join(trace))
                return report + footer

            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name in NEVER or name not in names:
                    out = f"error: tool '{name}' is not available in this run"
                elif name == "manage_doc_tab" and not allow_write and args.get("action") != "list":
                    out = "error: read-only run; only manage_doc_tab action=list is allowed"
                else:
                    if user_google_email:
                        args["user_google_email"] = user_google_email
                    try:
                        res = await server.call_tool(name, args)
                        out = _result_text(res, max_result_chars)
                    except Exception as e:  # surface tool errors to Qwen so it can adapt
                        out = f"error: {e}"
                trace.append(f"- {name}({json.dumps({k: v for k, v in args.items() if k != 'user_google_email'})[:160]})"
                             + (" ✗" if out.startswith("error:") else ""))
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": out})

    return ("qwen_agent stopped after max_steps without a final report. Partial trace:\n"
            + "\n".join(trace))
