"""CLI entry point to run Earth-Agent on a single query or the Earth-Bench subset."""

import argparse
import json
from datetime import datetime
from pathlib import Path

from agent import EarthAgent
from config import DEFAULT_MODEL, MAX_STEPS, MODEL_PRESETS, OUTPUT_DIR, QUESTIONS_FILE
from evaluator import evaluate_single, summarize_results
from llm_connector import LLMConnector
from tools import TOOL_REGISTRY


def run_benchmark(args) -> None:
    questions = json.loads(Path(args.questions_file).read_text(encoding="utf-8"))
    if args.question_id:
        qid_norm = args.question_id.lower()
        questions = [
            q for q in questions
            if q["id"].lower() == qid_norm or q["id"].lower().replace("question", "q") == qid_norm
        ]
        if not questions:
            raise ValueError(f"Question ID '{args.question_id}' not found in {args.questions_file}")

    connector = LLMConnector(args.model)
    agent = EarthAgent(connector, max_steps=args.max_steps, prompt_mode=args.prompt_mode)

    run_records = []
    eval_records = []

    for q in questions:
        cat = q.get("category") or q.get("regime") or "EO"
        print(f"\n=== [{q['id']}] ({q.get('modality', 'EO')} | {cat}) ===")
        print(f"Question: {q['question']}")
        res = agent.run(
            question=q["question"],
            images_dir=q["images_dir"],
            choices=q.get("choices"),
        )
        ev = evaluate_single(res, q)
        run_records.append({"question": q, "result": res, "evaluation": ev})
        eval_records.append(ev)

        print(
            f"Predicted: {res['predicted_answer']} | GT: {q['answer']} | "
            f"Acc: {ev['accuracy']} | Steps: {res['num_tool_calls']} | "
            f"TAO: {ev['tao']} | TIO: {ev['tio']} | TEM: {ev['tem']}"
        )

    summary = summarize_results(eval_records)
    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace(":", "_").replace("/", "_")
    out_path = OUTPUT_DIR / f"results_{safe_model}_{args.prompt_mode}_{ts}.json"
    out_path.write_text(
        json.dumps({"model": args.model, "prompt_mode": args.prompt_mode, "summary": summary, "runs": run_records}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved trace and metrics to: {out_path}")


def run_custom_query(args) -> None:
    connector = LLMConnector(args.model)
    agent = EarthAgent(connector, max_steps=args.max_steps, prompt_mode=args.prompt_mode)
    res = agent.run(question=args.query, images_dir=args.images_dir, image_paths=args.images)
    print(json.dumps(res, indent=2))


def run_smoke_check() -> None:
    print(f"Registered tools ({len(TOOL_REGISTRY)}): {list(TOOL_REGISTRY.keys())}")
    print(f"Model presets: {list(MODEL_PRESETS.keys())}")
    if QUESTIONS_FILE.exists():
        qs = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
        print(f"Loaded {len(qs)} benchmark questions from {QUESTIONS_FILE}")
    else:
        print(f"Benchmark questions file not found at {QUESTIONS_FILE}. Run: python benchmark/fetch_earth_bench.py")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight Earth-Agent locally or via online API.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Preset name from config.py or Ollama model tag.")
    parser.add_argument("--prompt-mode", default="standard", choices=["standard", "structured"], help="Agent prompt strategy.")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Max ReAct steps per question.")
    parser.add_argument("--questions-file", default=str(QUESTIONS_FILE), help="Path to benchmark questions JSON.")
    parser.add_argument("--question-id", default=None, help="Run only one question ID (e.g., q1).")
    parser.add_argument("--query", default=None, help="Run a custom ad-hoc question instead of the benchmark.")
    parser.add_argument("--images-dir", default=None, help="Folder of images for a custom query.")
    parser.add_argument("--images", nargs="*", default=None, help="Optional list of image paths for a custom query.")
    parser.add_argument("--smoke-check", action="store_true", help="Verify setup, tools, and dataset without calling an LLM.")
    args = parser.parse_args()

    if args.smoke_check:
        run_smoke_check()
    elif args.query:
        run_custom_query(args)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
