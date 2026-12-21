"""
Local LLM tools: reach an OpenAI-compatible model server (e.g. Qwen on the
max-llm box over the Tailscale SSH tunnel) through the same authenticated
gswitch connector, so web clients like ChatGPT can use it without ever being
on the tailnet. The model server itself is never exposed publicly.

Config (environment):
  LOCAL_LLM_BASE_URL  default http://127.0.0.1:8000/v1
  LOCAL_LLM_API_KEY   bearer key for the model server (required by max-llm)
  LOCAL_LLM_MODEL     optional default model id; else the server's first model
"""

import logging
import os
from typing import Any, Dict, List, Optional

import httpx
from mcp.types import ToolAnnotations

from core.server import server
from core.utils import UserInputError

logger = logging.getLogger(__name__)

_TIMEOUT = httpx.Timeout(300.0, connect=10.0)


def _base_url() -> str:
    return os.getenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8000/v1").rstrip("/")


def _headers() -> Dict[str, str]:
    key = os.getenv("LOCAL_LLM_API_KEY", "").strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


async def _get_models(client: httpx.AsyncClient) -> List[str]:
    r = await client.get(f"{_base_url()}/models", headers=_headers())
    if r.status_code == 401:
        raise UserInputError(
            "Local model server rejected the API key. Set LOCAL_LLM_API_KEY in ~/.gswitch/config and run `gswitch install`."
        )
    r.raise_for_status()
    return [m.get("id") for m in r.json().get("data", []) if m.get("id")]


def _unreachable(e: Exception) -> UserInputError:
    return UserInputError(
        f"Local model server at {_base_url()} is unreachable ({type(e).__name__}). "
        "The max-llm SSH tunnel is probably down: `launchctl kickstart -k gui/$(id -u)/com.arnav.max-llm-tunnel`, "
        "and the max-llm machine must be on and on Tailscale."
    )


@server.tool(
    annotations=ToolAnnotations(
        title="List Local Models",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    ),
)
async def list_local_models() -> str:
    """List the models available on the local/self-hosted model server (e.g. Qwen on max-llm)."""
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            models = await _get_models(client)
    except UserInputError:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as e:
        raise _unreachable(e)
    if not models:
        return f"No models reported by {_base_url()}."
    return "Models on the local server:\n" + "\n".join(f"- {m}" for m in models)


@server.tool(
    annotations=ToolAnnotations(
        title="Ask Local Model",
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=False,
        openWorldHint=False,
    ),
)
async def ask_local_model(
    prompt: str,
    system: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: int = 2048,
    temperature: float = 0.7,
) -> str:
    """
    Send a prompt to the self-hosted model (e.g. Qwen on the max-llm machine) and
    return its reply. Use when the user asks to use Qwen, the local model, or max-llm.

    Args:
        prompt: The user message to send.
        system: Optional system prompt.
        model: Model id; omit to use LOCAL_LLM_MODEL or the server's first model.
        max_tokens: Reply length cap.
        temperature: Sampling temperature.
    """
    if not prompt or not prompt.strip():
        raise UserInputError("'prompt' is required.")
    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            chosen = model or os.getenv("LOCAL_LLM_MODEL", "").strip()
            if not chosen:
                models = await _get_models(client)
                if not models:
                    raise UserInputError("The local model server reports no models.")
                chosen = models[0]
            r = await client.post(
                f"{_base_url()}/chat/completions",
                headers=_headers(),
                json={
                    "model": chosen,
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
            )
            if r.status_code == 401:
                raise UserInputError("Local model server rejected the API key (LOCAL_LLM_API_KEY).")
            r.raise_for_status()
            data = r.json()
    except UserInputError:
        raise
    except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as e:
        raise _unreachable(e)
    except httpx.HTTPStatusError as e:
        raise UserInputError(f"Local model server error {e.response.status_code}: {e.response.text[:300]}")
    choice = (data.get("choices") or [{}])[0]
    text = (choice.get("message") or {}).get("content") or ""
    return f"[{chosen}]\n{text}"


# registers qwen_agent (imports this module, so keep at the end)
from glocalllm import agent_tools  # noqa: E402,F401
