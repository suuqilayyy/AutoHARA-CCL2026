"""Optional OpenAI-compatible LLM client."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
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

    def reason(
        self,
        *,
        inp: dict[str, Any],
        current: dict[str, str],
        knowledge: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        if not self.available:
            return None
        prompt_key = json.dumps(
            {
                "mode": "reason",
                "prompt_version": "reason_v5_rag_reflection_public_rationale",
                "model": self.model,
                "input": inp,
                "current": current,
                "knowledge": knowledge or [],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = self._cache_key(prompt_key)
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        parsed = None
        for attempt in range(3):
            parsed = self._post_reasoning_only(inp=inp, current=current, knowledge=knowledge or [])
            if parsed:
                break
            time.sleep(1.5 * (attempt + 1))
        if not parsed:
            return None
        with self._lock:
            self._cache[key] = parsed
            self._append_cache(key, parsed)
        return parsed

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
            "max_tokens": 1200,
            "enable_thinking": False,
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

    def reflect_mistake(self, error_row: dict[str, Any]) -> str | None:
        """Create a short public reflection from one cross-val mistake."""

        if not self.available:
            return None
        prompt_key = json.dumps(
            {
                "mode": "reflect_mistake",
                "prompt_version": "reflect_v4_executable_rule_guard",
                "model": self.model,
                "error": error_row,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        key = self._cache_key(prompt_key)
        with self._lock:
            if key in self._cache:
                return str(self._cache[key].get("reflection", "")).strip() or None

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是汽车功能安全HARA错误分析助手。只输出一句中文公开错误反思，"
                        "不要输出隐藏思维链、编号步骤、JSON或无关寒暄。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "下面是一条训练集五折交叉验证中的误判案例。"
                        "请解释为什么预测值错、真值更合理，并提炼成遇到相似场景时可检索使用、可转成代码特征或权重的反思规则。"
                        "必须具体提到错的字段和值，但不要改写真值标签。"
                        "注意：C=0表示控制或规避能力强，不是无控制能力；C=1表示仍有一定控制余量；"
                        "C=2表示控制难度较高；C=3表示极难控制；C=/表示不适用。"
                        "不要用“无控制能力、完全失控、不可控、无法控制”描述C=0。"
                        "FTTI按标签原样写，例如FTTI=>900或FTTI=/，不要添加秒、毫秒、ms等单位。\n"
                        f"误判案例：{json.dumps(error_row, ensure_ascii=False)}"
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": 320,
            "enable_thinking": False,
        }
        parsed = None
        for attempt in range(3):
            try:
                parsed = sanitize_reasoning(self._post_chat_content(payload))
                break
            except (error.URLError, TimeoutError, ConnectionError, OSError):
                if attempt == 2:
                    return None
                time.sleep(1.5 * (attempt + 1))
        if not parsed:
            return None
        value = {"reflection": parsed}
        with self._lock:
            self._cache[key] = value
            self._append_cache(key, value)
        return parsed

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
                    "content": (
                        "你是汽车功能安全HARA评估助手。只输出中文公开推理过程摘要，"
                        "不要输出JSON、项目符号、隐藏思维链或逐步内心推理。"
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        "根据输入场景、已校准风险标签和检索知识，写2到3句可公开的模型推理过程。\n"
                        "第1句：沿用已校准标签中的 hazardous event，概括道路、运动状态、速度/距离、交通参与者，以及追尾或侧撞等危害事件；不要创造新道路子类型、天气或路面信息。\n"
                        "第2句：结合检索知识中的相似案例、统计规则、控制能力/FTTI专门统计或历史Reflection，说明为什么采用当前风险标签；如果检索知识含历史反思，只概括其可公开结论。\n"
                        "最后一句必须原样写出 E=、S=、C=、ASIL=、FTTI= 五个标签，标签只能使用“已校准标签”里的值，不得改写或新增。\n"
                        "FTTI按原样写，例如 FTTI=>900 或 FTTI=/，不要添加“秒、毫秒、ms”等单位。"
                        "C=0表示通常具备较强控制或规避能力；C=1表示仍有一定控制余量；C=2表示控制难度较高；C=3表示极难控制；C=/表示不适用。\n"
                        f"输入场景：{json.dumps(inp, ensure_ascii=False)}\n"
                        f"已校准标签：{json.dumps(current, ensure_ascii=False)}\n"
                        f"检索知识：{format_knowledge(knowledge)}"
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": 700,
            "enable_thinking": False,
        }
        try:
            content = self._post_chat_content(payload)
        except (error.URLError, TimeoutError, ConnectionError, OSError):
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
        "你是HARA标签复核器。请根据输入场景、当前检索预测、候选标签概率和RAG检索知识，在候选标签中选择风险参数，并写一段可公开的简洁推理摘要。\n"
        "原则：优先保持当前检索预测；只有当相似案例、统计规则或历史Reflection明确支持调整时才改标签。"
        "不要输出隐藏思维链，不要输出候选集合外的标签。"
        "注意：C=0表示通常可控或易规避，不要解释成无法控制；C=1/2/3表示控制难度逐步升高。FTTI按候选原样输出，不添加单位。\n"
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
    for entry in knowledge[:10]:
        entry_id = entry.get("id", "")
        title = entry.get("title", "")
        content = str(entry.get("content", ""))
        if len(content) > 420:
            content = content[:420].rstrip() + "..."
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
    text = re.sub(r"(FTTI[^，。；]*?\d+)\s*(?:ms|毫秒|秒)", r"\1", text, flags=re.IGNORECASE)
    if len(text) > 520:
        text = text[:520].rstrip() + "..."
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
