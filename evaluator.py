"""Dual-level Earth-Bench evaluation protocol (End-to-End & Step-by-Step + Error Taxonomy)."""

from collections import Counter, defaultdict


def evaluate_single(result: dict, question: dict) -> dict:
    """Compute dual-level metrics for a single question prediction."""
    gt_answer = str(question["answer"]).strip().upper()
    pred_answer = str(result["predicted_answer"]).strip().upper()
    acc = 1.0 if pred_answer == gt_answer else 0.0

    pred_steps = result.get("trajectory", [])
    gt_steps = question.get("reference_steps", [])
    pred_tools = [s["tool"] for s in pred_steps]
    gt_tools = [s["tool"] for s in gt_steps]

    if not gt_tools:
        return {
            "id": question["id"],
            "modality": question.get("modality", "Unknown"),
            "accuracy": acc,
            "efficiency": None,
            "tao": None,
            "tio": None,
            "tem": None,
            "param_accuracy": None,
            "error_counts": dict(Counter(e["error_type"] for e in result.get("errors", []))),
        }

    m = len(gt_tools)
    n = len(pred_tools)

    # End-to-End Efficiency: |tau| / |tau*|
    efficiency = n / m

    # 1. Tools-Any-Order (TAO)
    gt_set = set(gt_tools)
    tao = len(gt_set & set(pred_tools)) / len(gt_set)

    # 2. Tools-In-Order (TIO): longest prefix of gt_tools appearing as a subsequence in pred_tools
    gt_idx = 0
    for tool_name in pred_tools:
        if gt_idx < m and tool_name == gt_tools[gt_idx]:
            gt_idx += 1
    tio = gt_idx / m

    # 3. Tool-Exact-Match (TEM): longest common prefix length / m
    lcp = 0
    for p_t, g_t in zip(pred_tools, gt_tools):
        if p_t == g_t:
            lcp += 1
        else:
            break
    tem = lcp / m

    # 4. Parameter Accuracy: longest common prefix where tool name and expected args match / m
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
        "id": question["id"],
        "modality": question.get("modality", "Unknown"),
        "accuracy": acc,
        "efficiency": round(efficiency, 4),
        "tao": round(tao, 4),
        "tio": round(tio, 4),
        "tem": round(tem, 4),
        "param_accuracy": round(param_acc, 4),
        "error_counts": dict(Counter(e["error_type"] for e in result.get("errors", []))),
    }


def _avg(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def summarize_results(eval_records: list[dict]) -> dict:
    """Aggregate overall, per-modality, and error-taxonomy metrics across questions."""
    by_modality = defaultdict(list)
    total_errors = Counter()
    for rec in eval_records:
        by_modality[rec["modality"]].append(rec)
        total_errors.update(rec.get("error_counts", {}))

    def _agg(rows: list[dict]) -> dict:
        return {
            "count": len(rows),
            "accuracy": _avg([r["accuracy"] for r in rows]),
            "efficiency": _avg([r["efficiency"] for r in rows]),
            "tao": _avg([r["tao"] for r in rows]),
            "tio": _avg([r["tio"] for r in rows]),
            "tem": _avg([r["tem"] for r in rows]),
            "param_accuracy": _avg([r["param_accuracy"] for r in rows]),
        }

    return {
        "overall": _agg(eval_records),
        "by_modality": {mod: _agg(rows) for mod, rows in by_modality.items()},
        "error_taxonomy": dict(total_errors),
    }
