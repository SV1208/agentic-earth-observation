"""ReAct-style Earth-Agent loop (POMDP formulation with multi-modal image selection)."""

import json
import re
import time

from config import MAX_STEPS
from llm_connector import LLMConnector
from tools import execute_tool, get_tool_schemas

SYSTEM_PROMPTS = {
    "standard": (
        "You are Earth-Agent, a scientific Earth Observation assistant.\n"
        "You can process multiple image modalities (Spectrum bands, GeoTIFF Products, and RGB images) "
        "by calling the provided tools.\n\n"
        "Rules:\n"
        "1. First list and inspect available images in the input folder to identify which files/modalities "
        "are relevant to the query. Ignore unrelated distractor images.\n"
        "2. Use batch tool inputs when processing multiple dates or bands.\n"
        "3. Never guess numeric results—always compute them with tools.\n"
        "4. Stop calling tools once you have enough evidence and respond with:\n"
        "Final Answer: <OPTION_LETTER>"
    ),
    # Useful baseline for research experiments on improving local agentic capabilities.
    "structured": (
        "You are Earth-Agent, a scientific Earth Observation assistant.\n"
        "Follow this 4-stage workflow strictly:\n"
        "Stage 1 (Discover & Select): Call `list_images` and `inspect_image_metadata` to inspect all files. "
        "Select ONLY the files matching the required modality, band, or time period.\n"
        "Stage 2 (Derive): Run Index or Inversion tools if raw bands need conversion (e.g., NDVI, LST, TVDI).\n"
        "Stage 3 (Quantify): Run Perception, Statistics, or Analysis tools to get exact numbers.\n"
        "Stage 4 (Verify & Answer): Match the computed value against the options and stop immediately.\n"
        "When done, output ONLY a brief summary followed by:\n"
        "Final Answer: <OPTION_LETTER>"
    ),
}


def extract_choice_answer(text: str, choices: dict | None) -> str:
    """Extract the predicted option letter (e.g., 'A', 'B', 'C', 'D') from model output."""
    if not choices:
        return text.strip()
    valid_letters = "".join(sorted(choices.keys()))
    patterns = [
        rf"Final\s*Answer\s*[:\-]?\s*\**\s*([{valid_letters}])\b",
        rf"\bAnswer\s*[:\-]\s*\**\s*([{valid_letters}])\b",
        rf"^\s*([{valid_letters}])\s*[\.\)]?$",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()
    return text.strip()


class EarthAgent:
    """ReAct agent that selects relevant multi-modal images and executes EO tools."""

    def __init__(self, connector: LLMConnector, max_steps: int = MAX_STEPS, prompt_mode: str = "standard"):
        if prompt_mode not in SYSTEM_PROMPTS:
            raise ValueError(f"Unknown prompt_mode '{prompt_mode}'. Choose from {list(SYSTEM_PROMPTS)}")
        self.connector = connector
        self.max_steps = max_steps
        self.prompt_mode = prompt_mode
        self.tool_schemas = get_tool_schemas()

    def run(
        self,
        question: str,
        images_dir: str | None = None,
        image_paths: list[str] | None = None,
        choices: dict[str, str] | None = None,
    ) -> dict:
        """Run the ReAct loop for one EO task and return answer, trajectory, and diagnostics."""
        user_lines = [f"Question: {question}"]
        if images_dir:
            user_lines.append(f"Images folder: {images_dir}")
        if image_paths:
            user_lines.append(f"Uploaded image paths: {json.dumps(image_paths)}")
        if choices:
            formatted = "\n".join(f"{k}. {v}" for k, v in choices.items())
            user_lines.append(f"Options:\n{formatted}")
            user_lines.append("Choose the best option and end with 'Final Answer: <LETTER>'.")
        else:
            user_lines.append("End with 'Final Answer: <ANSWER>'.")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[self.prompt_mode]},
            {"role": "user", "content": "\n\n".join(user_lines)},
        ]

        trajectory = []
        errors = []
        total_llm_latency = 0.0
        total_tool_latency = 0.0
        llm_turns = 0
        final_text = ""
        task_t0 = time.perf_counter()

        for step in range(1, self.max_steps + 1):
            llm_resp = self.connector.chat(messages, tools=self.tool_schemas)
            total_llm_latency += llm_resp["latency"]
            llm_turns += 1
            tool_calls = llm_resp["tool_calls"]

            if not tool_calls:
                final_text = llm_resp["content"]
                break

            assistant_msg = {
                "role": "assistant",
                "content": llm_resp["content"] or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                    }
                    for tc in tool_calls
                ],
            }
            messages.append(assistant_msg)

            for tc in tool_calls:
                res = execute_tool(
                    tc["name"],
                    tc["arguments"],
                    context={"connector": self.connector, "images_dir": images_dir},
                )
                total_tool_latency += res["latency"]
                if not res["ok"] and res["error_type"]:
                    errors.append({"step": step, "tool": tc["name"], "error_type": res["error_type"]})

                trajectory.append({
                    "step": step,
                    "tool": tc["name"],
                    "args": tc["arguments"],
                    "output": res["output"],
                    "ok": res["ok"],
                    "error_type": res["error_type"],
                    "tool_latency": res["latency"],
                    "llm_turn_latency": llm_resp["latency"],
                    "items_processed": res.get("items_processed", 1),
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["name"],
                    "content": res["output"],
                })
        else:
            errors.append({"step": self.max_steps, "tool": None, "error_type": "unaware_of_termination"})
            messages.append({
                "role": "user",
                "content": "Maximum tool steps reached. Provide your Final Answer now based on tool outputs.",
            })
            llm_resp = self.connector.chat(messages, tools=None)
            total_llm_latency += llm_resp["latency"]
            llm_turns += 1
            final_text = llm_resp["content"]

        predicted_answer = extract_choice_answer(final_text, choices)
        total_time_sec = round(time.perf_counter() - task_t0, 3)
        batch_calls = sum(1 for t in trajectory if t.get("items_processed", 1) > 1)
        single_calls = sum(1 for t in trajectory if t.get("items_processed", 1) == 1)
        total_items = sum(t.get("items_processed", 0) for t in trajectory)
        calls_saved = sum(max(0, t.get("items_processed", 1) - 1) for t in trajectory if t.get("items_processed", 1) > 1)

        return {
            "predicted_answer": predicted_answer,
            "raw_final_response": final_text,
            "trajectory": trajectory,
            "errors": errors,
            "num_tool_calls": len(trajectory),
            "unique_tool_count": len({t["tool"] for t in trajectory}),
            "llm_turns": llm_turns,
            "total_time_sec": total_time_sec,
            "llm_latency_sec": round(total_llm_latency, 3),
            "tool_latency_sec": round(total_tool_latency, 3),
            "batch_calls": batch_calls,
            "single_calls": single_calls,
            "total_items_processed": total_items,
            "calls_saved_by_batching": calls_saved,
        }
