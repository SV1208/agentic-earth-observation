"""Standard OpenAI-compatible connector for Ollama and online LLM APIs."""

import base64
import json
import re
import time
from pathlib import Path

import requests

from config import REQUEST_TIMEOUT, TEMPERATURE, get_model_config


class LLMConnector:
    """Unified chat-completions + tool-calling connector for local Ollama and online APIs."""

    def __init__(self, model_name: str, temperature: float = TEMPERATURE, timeout: int = REQUEST_TIMEOUT):
        self.config = get_model_config(model_name)
        self.model = self.config["model"]
        self.base_url = self.config["base_url"].rstrip("/")
        self.api_key = self.config.get("api_key", "")
        self.supports_vision = bool(self.config.get("supports_vision", False))
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send a chat completion request and return normalized content, tool_calls, and latency."""
        if self.config["provider"] != "ollama" and not self.api_key:
            raise ValueError(
                f"Missing API key for provider '{self.config['provider']}'. "
                "Set the corresponding environment variable before running."
            )

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        t0 = time.perf_counter()
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        latency = time.perf_counter() - t0
        resp.raise_for_status()
        data = resp.json()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""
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

        # Fallback for small local models that emit tool calls as JSON text instead of `tool_calls`.
        if not tool_calls and tools and content:
            tool_calls = self._parse_text_tool_calls(content)

        return {
            "content": content,
            "tool_calls": tool_calls,
            "latency": round(latency, 3),
        }

    def inspect_image(self, image_path: str, prompt: str) -> str:
        """Send an RGB image to a vision-capable model using standard OpenAI image_url format."""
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
        candidates = re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", content, flags=re.DOTALL)
        if not candidates:
            # Also handle a standalone JSON code block or raw JSON object with "name" and "arguments".
            candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", content, flags=re.DOTALL)
        if not candidates and content.strip().startswith("{"):
            candidates = [content.strip()]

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
