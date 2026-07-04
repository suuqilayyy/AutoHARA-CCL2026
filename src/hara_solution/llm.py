"""Optional OpenAI-compatible LLM client."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
from urllib import error, request

from .constants import ASIL_FIELD, C_FIELD, E_FIELD, S_FIELD


class LLMClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_sec: int = 90,
        cache_path: str | Path | None = None,
    ):
        self.model = model
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or "").rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or ""
        self.timeout_sec = timeout_sec
        self.cache_path = Path(cache_path) if cache_path else None
        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    @property
    def available(self) -> bool:
        return bool(self.base_url)

    def adjudicate(
        self,
        *,
        inp: dict[str, Any],
        candidates: dict[str, list[tuple[str, float]]],
        current: dict[str, str],
        knowledge: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.available:
            return None
        prompt = build_prompt(inp=inp, candidates=candidates, current=current, knowledge=knowledge or [])
        key = self._cache_key(prompt)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是汽车功能安全HARA评估助手。只能从给定候选标签中选择，输出严格JSON。",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": 5000,
        }
        parsed = None
        for attempt in range(3):
            try:
                parsed = self._post_chat(payload)
                break
            except ValueError:
                parsed = self._post_reasoning_only(inp=inp, current=current, knowledge=knowledge or [])
                if parsed:
                    break
                if attempt == 2:
                    return None
                time.sleep(1.5 * (attempt + 1))
            except (error.URLError, TimeoutError, ValueError):
                if attempt == 2:
                    return None
                time.sleep(1.5 * (attempt + 1))
        if parsed is None:
            return None

        cleaned = clean_llm_result(parsed, candidates)
        with self._lock:
            self._cache[key] = cleaned
            self._append_cache(key, cleaned)
        return cleaned

    def _post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        content = self._post_chat_content(payload)
        return parse_json_object(content)

    def _post_chat_content(self, payload: dict[str, Any]) -> str:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json; charset=utf-8",
            "User-Agent": "Mozilla/5.0 HARA-Solution/0.1",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = request.Request(url, data=body, headers=headers, method="POST")
        with request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"].get("content") or "").strip()

    def _post_reasoning_only(
        self,
        *,
        inp: dict[str, Any],
        current: dict[str, str],
        knowledge: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": "你是汽车功能安全HARA评估助手。只输出一到两句中文公开推理摘要。",
                },
                {
                    "role": "user",
                    "content": (
                        "根据输入场景和已校准风险标签，写一到两句可公开的推理摘要。"
                        "不要输出JSON、不要输出隐藏思维链。\n"
                        f"输入场景：{json.dumps(inp, ensure_ascii=False)}\n"
                        f"已校准标签：{json.dumps(current, ensure_ascii=False)}\n"
                        f"检索知识：{format_knowledge(knowledge)}"
                    ),
                },
            ],
            "temperature": 0.1,
            "max_tokens": 2000,
        }
        try:
            content = self._post_chat_content(payload)
        except (error.URLError, TimeoutError):
            return None
        content = sanitize_reasoning(content)
        if not content:
            return None
        return {"reasoning_process": content}

    def _cache_key(self, prompt: str) -> str:
        raw = f"{self.model}\n{prompt}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                self._cache[row["key"]] = row["value"]

    def _append_cache(self, key: str, value: dict[str, Any]) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False, separators=(",", ":")) + "\n")


def build_prompt(
    *,
    inp: dict[str, Any],
    candidates: dict[str, list[tuple[str, float]]],
    current: dict[str, str],
    knowledge: list[dict[str, Any]] | None = None,
) -> str:
    return (
        "请根据输入场景在候选标签中选择风险参数，并写一段可公开的简洁推理摘要。\n"
        "不要输出隐藏思维链，不要输出候选集合外的标签。\n"
        f"输入场景：{json.dumps(inp, ensure_ascii=False)}\n"
        f"当前检索预测：{json.dumps(current, ensure_ascii=False)}\n"
        f"候选标签及概率：{json.dumps(candidates, ensure_ascii=False)}\n"
        f"检索知识：{format_knowledge(knowledge or [])}\n"
        "输出JSON格式："
        f'{{"{E_FIELD}":"4","{S_FIELD}":"3","{C_FIELD}":"0","{ASIL_FIELD}":"QM","FTTI":"/",'
        '"reasoning_process":"一句到三句公开推理摘要"}}'
    )


def format_knowledge(knowledge: list[dict[str, Any]]) -> str:
    if not knowledge:
        return "无额外检索知识。"
    lines = []
    for entry in knowledge[:8]:
        entry_id = entry.get("id", "")
        title = entry.get("title", "")
        content = str(entry.get("content", ""))
        if len(content) > 360:
            content = content[:360].rstrip() + "..."
        lines.append(f"[{entry_id}] {title}: {content}")
    return "\n".join(lines)


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("LLM response does not contain a JSON object")
    return json.loads(text[start : end + 1])


def sanitize_reasoning(text: str) -> str:
    text = text.strip().strip("`").strip()
    if text.lower().startswith("json"):
        text = text[4:].strip()
    text = " ".join(text.split())
    if len(text) > 260:
        text = text[:260].rstrip() + "..."
    return text


def clean_llm_result(
    raw: dict[str, Any],
    candidates: dict[str, list[tuple[str, float]]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for field in [E_FIELD, S_FIELD, C_FIELD, ASIL_FIELD, "FTTI"]:
        allowed = {label for label, _ in candidates.get(field, [])}
        value = str(raw.get(field, "")).strip()
        if value and (not allowed or value in allowed):
            result[field] = value
    reasoning = str(raw.get("reasoning_process", "")).strip()
    if reasoning:
        result["reasoning_process"] = reasoning
    return result
