"""CLI entry point to run Earth-Agent on a single query or the Earth-Bench subset."""

import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

from agent import EarthAgent
from config import DEFAULT_MODEL, LITE_QUESTIONS_FILE, MAX_STEPS, MODEL_PRESETS, OUTPUT_DIR, QUESTIONS_FILE
from evaluator import evaluate_single, summarize_results
from llm_connector import LLMConnector
from tools import TOOL_REGISTRY


def _fmt_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{seconds:.1f}s"


def _resolve_questions_file(args) -> Path:
    if args.questions_file:
        return Path(args.questions_file)
    return LITE_QUESTIONS_FILE if args.benchmark == "lite" else QUESTIONS_FILE


def run_benchmark(args) -> None:
    qfile = _resolve_questions_file(args)
    questions = json.loads(qfile.read_text(encoding="utf-8"))
    if args.question_id:
        qid_norm = args.question_id.lower()
        questions = [
            q for q in questions
            if q["id"].lower() == qid_norm or q["id"].lower().replace("question", "q") == qid_norm
        ]
        if not questions:
            raise ValueError(f"Question ID '{args.question_id}' not found in {qfile}")

    connector = LLMConnector(args.model)
    agent = EarthAgent(connector, max_steps=args.max_steps, prompt_mode=args.prompt_mode)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = args.model.replace(":", "_").replace("/", "_")
    out_path = OUTPUT_DIR / f"results_{args.benchmark}_{safe_model}_{args.prompt_mode}_{ts}.json"

    run_records = []
    eval_records = []
    skipped_questions = []
    bench_t0 = time.perf_counter()
    total_q = len(questions)

    def _save_log(current_summary: dict) -> None:
        out_path.write_text(
            json.dumps(
                {
                    "benchmark": args.benchmark,
                    "questions_file": str(qfile),
                    "model": args.model,
                    "prompt_mode": args.prompt_mode,
                    "skipped_questions": skipped_questions,
                    "summary": current_summary,
                    "runs": run_records,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    for idx, q in enumerate(questions, start=1):
        cat = q.get("category") or q.get("regime") or "EO"
        print(f"\n=== [{idx}/{total_q}] [{q['id']}] ({q.get('modality', 'EO')} | {cat}) ===")
        print(f"Question: {q['question']}")
        q_t0 = time.perf_counter()
        try:
            res = agent.run(
                question=q["question"],
                images_dir=q["images_dir"],
                choices=q.get("choices"),
            )
            res.setdefault("status", "completed")
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            tb_str = traceback.format_exc()
            q_elapsed = round(time.perf_counter() - q_t0, 3)
            print(f"[SKIPPED DUE TO ERROR] {q['id']}: {err_msg} (moving to next question)", flush=True)
            skipped_questions.append({"id": q["id"], "modality": q.get("modality"), "error": err_msg})
            res = {
                "status": "skipped_due_to_error",
                "predicted_answer": "ERROR",
                "raw_final_response": "",
                "exception": err_msg,
                "traceback": tb_str,
                "model_outputs": [],
                "trajectory": [],
                "errors": [{"step": 0, "tool": None, "error_type": "system_error", "detail": err_msg}],
                "num_tool_calls": 0,
                "unique_tool_count": 0,
                "llm_turns": 0,
                "total_time_sec": q_elapsed,
                "llm_latency_sec": 0.0,
                "tool_latency_sec": 0.0,
                "batch_calls": 0,
                "single_calls": 0,
                "total_items_processed": 0,
                "calls_saved_by_batching": 0,
            }

        ev = evaluate_single(res, q)
        run_records.append({"question": q, "result": res, "evaluation": ev})
        eval_records.append(ev)

        elapsed = time.perf_counter() - bench_t0
        remaining = total_q - idx
        avg_per_q = elapsed / idx
        eta = avg_per_q * remaining

        print(
            f"Predicted: {res['predicted_answer']} | GT: {q['answer']} | "
            f"Acc: {ev['accuracy']} | Calls: {res['num_tool_calls']} (uniq: {ev['unique_tool_count']}) | "
            f"Time: {ev['time_taken_sec']}s (LLM: {ev['llm_latency_sec']}s, Tools: {ev['tool_latency_sec']}s) | "
            f"TAO: {ev['tao']} | TIO: {ev['tio']} | TEM: {ev['tem']} | Errors: {ev['error_counts']}"
        )
        print(
            f"Progress: {idx}/{total_q} done | {remaining} remaining | Skipped: {len(skipped_questions)} | "
            f"Spent: {_fmt_duration(elapsed)} | Avg/Q: {avg_per_q:.1f}s | Est. Remaining: {_fmt_duration(eta)}",
            flush=True,
        )
        # Incremental checkpoint save after each question
        _save_log(summarize_results(eval_records, benchmark_wall_time_sec=elapsed))

    bench_wall_time = time.perf_counter() - bench_t0
    summary = summarize_results(eval_records, benchmark_wall_time_sec=bench_wall_time)
    _save_log(summary)
    print("\n=== Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    print(f"Total Benchmark Time: {summary['latency_and_batch_analysis']['benchmark_wall_time_sec']}s")
    print(f"Saved trace and metrics to: {out_path}")


def run_custom_query(args) -> None:
    connector = LLMConnector(args.model)
    agent = EarthAgent(connector, max_steps=args.max_steps, prompt_mode=args.prompt_mode)
    res = agent.run(question=args.query, images_dir=args.images_dir, image_paths=args.images)
    print(json.dumps(res, indent=2))


def run_smoke_check(args) -> None:
    print(f"Registered tools ({len(TOOL_REGISTRY)}): {list(TOOL_REGISTRY.keys())}")
    print(f"Model presets: {list(MODEL_PRESETS.keys())}")
    qfile = _resolve_questions_file(args)
    if qfile.exists():
        qs = json.loads(qfile.read_text(encoding="utf-8"))
        mods = {}
        for q in qs:
            m = q.get("modality", "Unknown")
            mods[m] = mods.get(m, 0) + 1
        print(f"Loaded {len(qs)} benchmark questions from {qfile} (modalities: {mods})")
    else:
        preset = "lite" if args.benchmark == "lite" else "mini5"
        print(f"Benchmark questions file not found at {qfile}. Run: python benchmark/fetch_earth_bench.py --preset {preset}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run lightweight Earth-Agent locally or via online API.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Preset name from config.py or Ollama model tag.")
    parser.add_argument("--prompt-mode", default="standard", choices=["standard", "structured"], help="Agent prompt strategy.")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Max ReAct steps per question.")
    parser.add_argument("--benchmark", default="mini5", choices=["mini5", "lite"], help="Benchmark split: mini5 (5) or lite (60).")
    parser.add_argument("--questions-file", default=None, help="Optional custom path to questions JSON.")
    parser.add_argument("--question-id", default=None, help="Run only one question ID (e.g., question112 or q112).")
    parser.add_argument("--query", default=None, help="Run a custom ad-hoc question instead of the benchmark.")
    parser.add_argument("--images-dir", default=None, help="Folder of images for a custom query.")
    parser.add_argument("--images", nargs="*", default=None, help="Optional list of image paths for a custom query.")
    parser.add_argument("--smoke-check", action="store_true", help="Verify setup, tools, and dataset without calling an LLM.")
    args = parser.parse_args()

    if args.smoke_check:
        run_smoke_check(args)
    elif args.query:
        run_custom_query(args)
    else:
        run_benchmark(args)


if __name__ == "__main__":
    main()
