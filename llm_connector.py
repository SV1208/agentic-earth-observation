"""Unified connector for local Ollama (/api/chat with configurable num_ctx) and online OpenAI-compatible APIs."""

import base64
import json
import re
import time
from pathlib import Path

import requests

from config import OLLAMA_NUM_CTX, REQUEST_TIMEOUT, TEMPERATURE, get_model_config


class LLMConnector:
    """Standardized chat + tool-calling connector for local Ollama and online APIs."""

    def __init__(self, model_name: str, temperature: float = TEMPERATURE, timeout: int = REQUEST_TIMEOUT):
        self.config = get_model_config(model_name)
        self.provider = self.config["provider"]
        self.model = self.config["model"]
        self.base_url = self.config["base_url"].rstrip("/")
        self.api_key = self.config.get("api_key", "")
        self.supports_vision = bool(self.config.get("supports_vision", False))
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None, response_schema: dict | None = None) -> dict:
        """Send a chat completion request and return normalized content, tool_calls, and latency."""
        if self.provider == "ollama":
            return self._chat_ollama(messages, tools, response_schema=response_schema)
        return self._chat_openai_compat(messages, tools, response_schema=response_schema)

    def _chat_openai_compat(
        self, messages: list[dict], tools: list[dict] | None = None, response_schema: dict | None = None
    ) -> dict:
        if not self.api_key:
            raise ValueError(
                f"Missing API key for provider '{self.provider}'. "
                "Set the corresponding environment variable before running."
            )

        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "messages": messages, "temperature": self.temperature}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        elif response_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "final_choice", "strict": True, "schema": response_schema},
            }

        t0 = time.perf_counter()
        resp = requests.post(f"{self.base_url}/chat/completions", headers=headers, json=payload, timeout=self.timeout)
        latency = time.perf_counter() - t0
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code} from {self.provider}: {resp.text[:500]}")
        data = resp.json()

        msg = data["choices"][0]["message"]
        return self._normalize_message(msg, tools, latency)

    def _chat_ollama(
        self, messages: list[dict], tools: list[dict] | None = None, response_schema: dict | None = None
    ) -> dict:
        """Call Ollama native /api/chat so num_ctx=16384 and structured format schemas are honored."""
        ollama_root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        ollama_msgs = self._to_ollama_messages(messages)

        payload = {
            "model": self.model,
            "messages": ollama_msgs,
            "stream": False,
            "options": {"num_ctx": OLLAMA_NUM_CTX, "temperature": self.temperature},
        }
        if tools:
            payload["tools"] = tools
        elif response_schema:
            payload["format"] = response_schema

        t0 = time.perf_counter()
        resp = requests.post(f"{ollama_root}/api/chat", json=payload, timeout=self.timeout)
        latency = time.perf_counter() - t0
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code} from Ollama /api/chat: {resp.text[:500]}")
        data = resp.json()

        msg = data.get("message", {})
        return self._normalize_message(msg, tools, latency)

    def _normalize_message(self, msg: dict, tools: list[dict] | None, latency: float) -> dict:
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning") or msg.get("reasoning_content") or msg.get("thinking") or ""
        raw_calls = msg.get("tool_calls") or []

        tool_calls = []
        for idx, tc in enumerate(raw_calls):
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                if not args.strip():
                    args = {}
                else:
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"_raw": args}
            tool_calls.append(
                {
                    "id": tc.get("id", f"call_{idx}"),
                    "name": fn.get("name", ""),
                    "arguments": args if isinstance(args, dict) else {},
                }
            )

        if not tool_calls and tools and content:
            tool_calls = self._parse_text_tool_calls(content)

        return {
            "content": content,
            "reasoning": reasoning,
            "tool_calls": tool_calls,
            "raw_message": msg,
            "latency": round(latency, 3),
        }

    @staticmethod
    def _to_ollama_messages(messages: list[dict]) -> list[dict]:
        """Convert OpenAI-style messages (string tool args / image_url) into Ollama /api/chat format."""
        converted = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")

            if isinstance(content, list):
                text_parts = []
                images = []
                for part in content:
                    if part.get("type") == "text":
                        text_parts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        url = part.get("image_url", {}).get("url", "")
                        if "," in url:
                            images.append(url.split(",", 1)[1])
                item = {"role": role, "content": "\n".join(text_parts)}
                if images:
                    item["images"] = images
            else:
                item = {"role": role, "content": str(content)}

            if role == "assistant" and m.get("tool_calls"):
                tc_list = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function", {})
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args) if args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    tc_list.append({"type": "function", "function": {"name": fn.get("name", ""), "arguments": args}})
                item["tool_calls"] = tc_list
            elif role == "tool" and m.get("name"):
                item["tool_name"] = m["name"]

            converted.append(item)
        return converted

    def inspect_image(self, image_path: str, prompt: str) -> str:
        """Send an RGB image to a vision-capable model."""
        if not self.supports_vision:
            return "Model does not support vision; inspect image metadata or configure a vision model."

        raw_bytes = Path(image_path).read_bytes()
        suffix = Path(image_path).suffix.lower().lstrip(".") or "png"
        mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
        b64 = base64.b64encode(raw_bytes).decode("utf-8")

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{b64}"}},
                ],
            }
        ]
        result = self.chat(messages, tools=None)
        return result["content"]

    @staticmethod
    def _parse_text_tool_calls(content: str) -> list[dict]:
        """Extract JSON tool call objects if a local model writes them inline in text."""
        cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        candidates = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", cleaned, flags=re.DOTALL)
        if not candidates:
            candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
        if not candidates and cleaned.startswith("{"):
            candidates = [cleaned]

        parsed = []
        for idx, raw in enumerate(candidates):
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {}
                parsed.append(
                    {
                        "id": f"text_call_{idx}",
                        "name": str(obj["name"]),
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )
        return parsed
