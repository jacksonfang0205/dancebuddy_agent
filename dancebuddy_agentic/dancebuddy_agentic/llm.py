"""OpenRouter chat client with tool calling, prompt caching and cost accounting."""

from __future__ import annotations

import base64
import copy
import json
import time
from pathlib import Path

import httpx

from .config import ENV_FILE, MODEL

URL = "https://openrouter.ai/api/v1/chat/completions"


def api_key() -> str:
    import os
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"]
    for line in Path(ENV_FILE).read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    raise SystemExit(f"no OPENROUTER_API_KEY in the environment or {ENV_FILE}")


def image_part(path) -> dict:
    p = Path(path)
    mime = "image/jpeg" if p.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()}}


def _with_cache_marks(messages: list[dict]) -> list[dict]:
    """Mark the system prompt and the last two messages as cache breakpoints (Anthropic allows four)."""
    msgs = copy.deepcopy(messages)
    marked = 0
    targets = [0] + [i for i in range(len(msgs) - 1, 0, -1) if msgs[i]["role"] in ("user", "tool")][:2]
    for i in targets:
        m = msgs[i]
        c = m.get("content")
        if isinstance(c, str):
            m["content"] = [{"type": "text", "text": c}]
            c = m["content"]
        if isinstance(c, list) and c:
            c[-1]["cache_control"] = {"type": "ephemeral"}
            marked += 1
    return msgs


class Client:
    def __init__(self, model: str = MODEL, max_tokens: int = 16000, reasoning: str | None = None):
        self.model, self.max_tokens, self.reasoning = model, max_tokens, reasoning
        self.key = api_key()
        self.cost = 0.0
        self.calls = []

    def chat(self, messages: list[dict], tools: list[dict] | None = None, tool_choice=None) -> dict:
        body = {"model": self.model, "messages": _with_cache_marks(messages), "max_tokens": self.max_tokens,
                "usage": {"include": True}}
        if tools:
            body["tools"] = tools
        if tool_choice:
            body["tool_choice"] = tool_choice
        if self.reasoning:
            body["reasoning"] = {"effort": self.reasoning}
        last = None
        for attempt in range(4):
            try:
                r = httpx.post(URL, json=body, timeout=900, headers={"Authorization": f"Bearer {self.key}"})
                if r.status_code >= 500 or r.status_code == 429:
                    raise httpx.HTTPStatusError(r.text[:300], request=r.request, response=r)
                r.raise_for_status()
                j = r.json()
                if "choices" not in j:
                    raise RuntimeError(json.dumps(j)[:500])
                break
            except (httpx.HTTPError, RuntimeError) as e:
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"LLM call failed: {last}")
        u = j.get("usage", {}) or {}
        cost = float(u.get("cost") or 0)
        self.cost += cost
        rec = {"model": j.get("model"), "prompt_tokens": u.get("prompt_tokens"),
               "completion_tokens": u.get("completion_tokens"),
               "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "cache_write_tokens": (u.get("prompt_tokens_details") or {}).get("cache_write_tokens"),
               "cost": cost, "total_cost": round(self.cost, 4)}
        self.calls.append(rec)
        msg = j["choices"][0]["message"]
        return {"message": msg, "usage": rec, "finish_reason": j["choices"][0].get("finish_reason")}
