"""Dual-level Earth-Bench evaluation + paper-style Error, Latency/Batch, and Scalability analyses."""

from collections import Counter, defaultdict

ERROR_TYPES = (
    "unaware_of_termination",
    "tool_hallucination",
    "file_hallucination",
    "invalid_parameters",
    "system_error",
)


def evaluate_single(result: dict, question: dict) -> dict:
    """Compute dual-level metrics, timings, batch stats, and error counts for one task."""
    gt_answer = str(question["answer"]).strip().upper()
    pred_answer = str(result["predicted_answer"]).strip().upper()
    acc = 1.0 if pred_answer == gt_answer else 0.0

    pred_steps = result.get("trajectory", [])
    gt_steps = question.get("reference_steps", [])
    pred_tools = [s["tool"] for s in pred_steps]
    gt_tools = [s["tool"] for s in gt_steps]

    common_meta = {
        "id": question["id"],
        "modality": question.get("modality", "Unknown"),
        "skipped": bool(result.get("exception")),
        "exception": result.get("exception"),
        "accuracy": acc,
        "num_tool_calls": len(pred_tools),
        "unique_tool_count": len(set(pred_tools)),
        "llm_turns": result.get("llm_turns"),
        "time_taken_sec": result.get("total_time_sec"),
        "llm_latency_sec": result.get("llm_latency_sec"),
        "tool_latency_sec": result.get("tool_latency_sec"),
        "batch_calls": result.get("batch_calls", 0),
        "single_calls": result.get("single_calls", 0),
        "total_items_processed": result.get("total_items_processed", 0),
        "calls_saved_by_batching": result.get("calls_saved_by_batching", 0),
        "error_counts": dict(Counter(e["error_type"] for e in result.get("errors", []))),
    }

    if not gt_tools:
        return {
            **common_meta,
            "efficiency": None,
            "tao": None,
            "tio": None,
            "tem": None,
            "param_accuracy": None,
        }

    m = len(gt_tools)
    n = len(pred_tools)
    efficiency = n / m

    gt_set = set(gt_tools)
    tao = len(gt_set & set(pred_tools)) / len(gt_set)

    gt_idx = 0
    for tool_name in pred_tools:
        if gt_idx < m and tool_name == gt_tools[gt_idx]:
            gt_idx += 1
    tio = gt_idx / m

    lcp = 0
    for p_t, g_t in zip(pred_tools, gt_tools):
        if p_t == g_t:
            lcp += 1
        else:
            break
    tem = lcp / m

    l_param = 0
    for p_s, g_s in zip(pred_steps, gt_steps):
        p_args = p_s.get("args", {})
        g_args = g_s.get("args", {})
        args_match = isinstance(p_args, dict) and all(p_args.get(k) == v for k, v in g_args.items())
        if p_s["tool"] == g_s["tool"] and args_match:
            l_param += 1
        else:
            break
    param_acc = l_param / m

    return {
        **common_meta,
        "efficiency": round(efficiency, 4),
        "tao": round(tao, 4),
        "tio": round(tio, 4),
        "tem": round(tem, 4),
        "param_accuracy": round(param_acc, 4),
    }


def _avg(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def _total(values: list[float | None]) -> float:
    vals = [v for v in values if v is not None]
    return round(sum(vals), 3)


def _fine_grained_error_analysis(eval_records: list[dict]) -> dict:
    """Appendix D fine-grained error breakdown (counts, percentages, and per-modality counts)."""
    counts = {k: 0 for k in ERROR_TYPES}
    by_modality: dict[str, dict[str, int]] = {}
    for rec in eval_records:
        mod = rec.get("modality", "Unknown")
        mod_counts = by_modality.setdefault(mod, {k: 0 for k in ERROR_TYPES})
        for err_type, n in rec.get("error_counts", {}).items():
            counts[err_type] = counts.get(err_type, 0) + n
            mod_counts[err_type] = mod_counts.get(err_type, 0) + n

    total_errors = sum(counts.values())
    percentages = {
        k: round((v / total_errors * 100.0), 2) if total_errors else 0.0
        for k, v in counts.items()
    }
    return {
        "total_errors": total_errors,
        "counts": counts,
        "percentages": percentages,
        "by_modality": by_modality,
    }


def _latency_and_batch_analysis(eval_records: list[dict], benchmark_wall_time_sec: float | None) -> dict:
    """Appendix E latency breakdown (LLM vs Tool) and batch-optimization savings."""
    llm_total = _total([r.get("llm_latency_sec") for r in eval_records])
    tool_total = _total([r.get("tool_latency_sec") for r in eval_records])
    combined = llm_total + tool_total
    total_calls = sum(r.get("num_tool_calls", 0) for r in eval_records)
    total_turns = sum(r.get("llm_turns") or 0 for r in eval_records)

    batch_calls = sum(r.get("batch_calls", 0) for r in eval_records)
    single_calls = sum(r.get("single_calls", 0) for r in eval_records)
    items_processed = sum(r.get("total_items_processed", 0) for r in eval_records)
    calls_saved = sum(r.get("calls_saved_by_batching", 0) for r in eval_records)

    avg_llm_per_turn = (llm_total / total_turns) if total_turns else 0.0
    return {
        "benchmark_wall_time_sec": round(benchmark_wall_time_sec, 3) if benchmark_wall_time_sec is not None else None,
        "sum_question_time_sec": _total([r.get("time_taken_sec") for r in eval_records]),
        "avg_time_per_question_sec": _avg([r.get("time_taken_sec") for r in eval_records]),
        "total_tool_calls": total_calls,
        "total_llm_turns": total_turns,
        "llm_latency_sec": llm_total,
        "tool_latency_sec": tool_total,
        "llm_latency_pct": round(llm_total / combined * 100.0, 2) if combined else 0.0,
        "tool_latency_pct": round(tool_total / combined * 100.0, 2) if combined else 0.0,
        "avg_llm_latency_per_turn_sec": round(avg_llm_per_turn, 3),
        "batch_optimization": {
            "batch_calls": batch_calls,
            "single_calls": single_calls,
            "total_items_processed": items_processed,
            "llm_calls_saved_by_batching": calls_saved,
            "estimated_llm_latency_saved_sec": round(calls_saved * avg_llm_per_turn, 3),
        },
    }


def _scalability_analysis(eval_records: list[dict]) -> dict:
    """Appendix F accuracy vs total tool calls (Table 12) and unique tool count (Figs 8-10)."""
    def _group_acc(key_fn):
        groups = defaultdict(list)
        for rec in eval_records:
            groups[key_fn(rec)].append(rec["accuracy"])
        return {
            str(k): {"questions": len(vals), "accuracy_pct": round(sum(vals) / len(vals) * 100.0, 2)}
            for k, vals in sorted(groups.items(), key=lambda kv: kv[0])
        }

    return {
        "by_total_tool_calls": _group_acc(lambda r: r.get("num_tool_calls", 0)),
        "by_unique_tool_count": _group_acc(lambda r: r.get("unique_tool_count", 0)),
    }


def summarize_results(eval_records: list[dict], benchmark_wall_time_sec: float | None = None) -> dict:
    """Aggregate overall, per-modality, error, latency/batch, and scalability analyses."""
    by_modality = defaultdict(list)
    for rec in eval_records:
        by_modality[rec["modality"]].append(rec)

    def _agg(rows: list[dict]) -> dict:
        return {
            "count": len(rows),
            "accuracy": _avg([r["accuracy"] for r in rows]),
            "efficiency": _avg([r["efficiency"] for r in rows]),
            "tao": _avg([r["tao"] for r in rows]),
            "tio": _avg([r["tio"] for r in rows]),
            "tem": _avg([r["tem"] for r in rows]),
            "param_accuracy": _avg([r["param_accuracy"] for r in rows]),
            "total_time_sec": _total([r.get("time_taken_sec") for r in rows]),
            "avg_time_per_question_sec": _avg([r.get("time_taken_sec") for r in rows]),
        }

    skipped_list = [
        {"id": r["id"], "modality": r.get("modality"), "exception": r.get("exception")}
        for r in eval_records
        if r.get("skipped")
    ]
    return {
        "overall": _agg(eval_records),
        "by_modality": {mod: _agg(rows) for mod, rows in by_modality.items()},
        "skipped_questions": {"count": len(skipped_list), "items": skipped_list},
        "fine_grained_error_analysis": _fine_grained_error_analysis(eval_records),
        "latency_and_batch_analysis": _latency_and_batch_analysis(eval_records, benchmark_wall_time_sec),
        "scalability_analysis": _scalability_analysis(eval_records),
    }
