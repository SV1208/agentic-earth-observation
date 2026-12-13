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
        "STRICT RULES:\n"
        "1. ALWAYS call `list_images` on the given Images folder FIRST. NEVER guess or invent filenames.\n"
        "2. Use exact file paths returned by `list_images` (and `inspect_image_metadata` if unsure of bands/modalities).\n"
        "3. Use batch tool inputs when processing multiple dates or bands.\n"
        "4. For RGB scene classification/detection/counting/grounding/segmentation/change tasks, use `run_rgb_perception_model`.\n"
        "5. NEVER fabricate, estimate, or hallucinate numeric values—only report values computed by successful tools.\n"
        "6. STRICT ANSWER RULE: When multiple-choice options are given, you MUST choose ONLY ONE of the provided "
        "option letters (e.g., A, B, C, D, or E). Do NOT invent new options, do NOT leave the answer blank, and do NOT "
        "reply with only an explanation. Once you have tool results, stop calling tools and output:\n"
        "Final Answer: <OPTION_LETTER>"
    ),
    # Useful baseline for research experiments on improving local agentic capabilities.
    "structured": (
        "You are Earth-Agent, a scientific Earth Observation assistant.\n"
        "Follow this 4-stage workflow strictly:\n"
        "Stage 1 (Discover & Select): ALWAYS call `list_images` first, then `inspect_image_metadata` if needed. "
        "Use ONLY exact file paths returned by `list_images`.\n"
        "Stage 2 (Derive): Run Index or Inversion tools if raw bands need conversion (e.g., NDVI, LST, TVDI).\n"
        "Stage 3 (Quantify): Run Perception (`run_rgb_perception_model`, etc.), Statistics, or Analysis tools for exact numbers.\n"
        "Stage 4 (Verify & Answer): Compare the computed number strictly against the given options and stop immediately.\n"
        "STRICT ANSWER RULE: You MUST pick ONLY ONE of the provided option letters (A, B, C, D, or E). "
        "Never invent values outside the options. End your response with ONLY:\n"
        "Final Answer: <OPTION_LETTER>"
    ),
}


def _build_choice_schema(choices: dict[str, str] | None) -> dict | None:
    """Build a strict JSON Schema restricting `answer` to one of the valid option letters."""
    if not choices:
        return None
    return {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "enum": sorted(choices.keys())},
        },
        "required": ["answer"],
        "additionalProperties": False,
    }


def extract_choice_answer(text: str, choices: dict | None) -> str:
    """Extract the predicted option letter (e.g., 'A', 'B', 'C', 'D') from model output."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not choices:
        return cleaned
    # 1. Check structured JSON output {"answer": "C", ...}
    if cleaned.startswith("{"):
        try:
            obj = json.loads(cleaned)
            ans = str(obj.get("answer", "")).strip().upper()
            if ans in choices:
                return ans
        except json.JSONDecodeError:
            pass
    valid_letters = "".join(sorted(choices.keys()))
    patterns = [
        rf"Final\s*Answer\s*[:\-]?\s*\**\s*[\[\(]?([{valid_letters}])[\]\)]?\b",
        rf"\b(?:Answer|Option|Choice)\s*[:\-]\s*\**\s*[\[\(]?([{valid_letters}])[\]\)]?\b",
        rf"^\s*[\[\(]?([{valid_letters}])[\]\)]?\s*[\.\):]?$",
    ]
    for pat in patterns:
        matches = re.findall(pat, cleaned, flags=re.IGNORECASE | re.MULTILINE)
        if matches:
            return matches[-1].upper()
    return cleaned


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
            allowed_str = "/".join(sorted(choices.keys()))
            user_lines.append(f"Options:\n{formatted}")
            user_lines.append(
                f"MANDATORY: Select ONLY ONE of the given options ({allowed_str}). "
                "Do NOT invent an answer outside these choices and do NOT end with prose alone. "
                "Your final line MUST be: Final Answer: <LETTER>"
            )
        else:
            user_lines.append("End with 'Final Answer: <ANSWER>'.")

        messages = [
            {"role": "system", "content": SYSTEM_PROMPTS[self.prompt_mode]},
            {"role": "user", "content": "\n\n".join(user_lines)},
        ]

        trajectory = []
        model_outputs = []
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
            model_outputs.append({
                "turn": llm_turns,
                "content": llm_resp["content"],
                "reasoning": llm_resp.get("reasoning", ""),
                "tool_calls": tool_calls,
                "raw_message": llm_resp.get("raw_message"),
                "latency_sec": llm_resp["latency"],
            })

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
                    "model_output": llm_resp["content"],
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
            choice_schema = _build_choice_schema(choices)
            messages.append({
                "role": "user",
                "content": (
                    "Maximum tool steps reached. Provide your Final Answer now based on tool outputs."
                    + (f" Return JSON matching schema {json.dumps(choice_schema)}." if choice_schema else "")
                ),
            })
            llm_resp = self.connector.chat(messages, tools=None, response_schema=choice_schema)
            total_llm_latency += llm_resp["latency"]
            llm_turns += 1
            final_text = llm_resp["content"]
            model_outputs.append({
                "turn": llm_turns,
                "content": llm_resp["content"],
                "reasoning": llm_resp.get("reasoning", ""),
                "tool_calls": [],
                "raw_message": llm_resp.get("raw_message"),
                "latency_sec": llm_resp["latency"],
            })

        predicted_answer = extract_choice_answer(final_text, choices)
        format_repair_used = False
        if choices and predicted_answer not in choices:
            format_repair_used = True
            allowed_str = ", ".join(sorted(choices.keys()))
            choice_schema = _build_choice_schema(choices)
            messages.append({"role": "assistant", "content": final_text})
            messages.append({
                "role": "user",
                "content": (
                    f"Your response did not select one of the valid option letters ({allowed_str}). "
                    f"Return a JSON object matching schema {json.dumps(choice_schema)} choosing ONLY one option from {{{allowed_str}}}."
                ),
            })
            repair_resp = self.connector.chat(messages, tools=None, response_schema=choice_schema)
            total_llm_latency += repair_resp["latency"]
            llm_turns += 1
            model_outputs.append({
                "turn": llm_turns,
                "content": repair_resp["content"],
                "reasoning": repair_resp.get("reasoning", ""),
                "tool_calls": [],
                "raw_message": repair_resp.get("raw_message"),
                "latency_sec": repair_resp["latency"],
                "format_repair": True,
            })
            repaired_ans = extract_choice_answer(repair_resp["content"], choices)
            if repaired_ans in choices:
                predicted_answer = repaired_ans
                final_text = f"{final_text}\n\n[Structured Format Output]\n{repair_resp['content']}".strip()

        total_time_sec = round(time.perf_counter() - task_t0, 3)
        batch_calls = sum(1 for t in trajectory if t.get("items_processed", 1) > 1)
        single_calls = sum(1 for t in trajectory if t.get("items_processed", 1) == 1)
        total_items = sum(t.get("items_processed", 0) for t in trajectory)
        calls_saved = sum(max(0, t.get("items_processed", 1) - 1) for t in trajectory if t.get("items_processed", 1) > 1)

        return {
            "predicted_answer": predicted_answer,
            "raw_final_response": final_text,
            "format_repair_used": format_repair_used,
            "model_outputs": model_outputs,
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
