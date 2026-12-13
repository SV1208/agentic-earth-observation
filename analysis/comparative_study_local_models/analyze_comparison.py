"""Comparative research-grade analysis & chart generation across Qwen2.5-7B, Granite4-3B, and Qwen3.5-4B."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
OUT_DIR = PROJECT_DIR / "outputs"
CHARTS_DIR = BASE_DIR / "charts"

MODELS = [
    ("qwen25_7b", "Qwen2.5-7B\n(7B Q4, Baseline)", "Qwen2.5-7B", "#e67e22", OUT_DIR / "results_lite_ollama_qwen25_7b_standard_20261213_153706.json"),
    ("granite4_3b", "Granite4-3B\n(3B, Strict+Fmt)", "Granite4-3B", "#2980b9", OUT_DIR / "results_lite_ollama_granite4_3b_standard_20261213_182935.json"),
    ("qwen35_4b", "Qwen3.5-4B\n(4B Think, Strict+Fmt)", "Qwen3.5-4B", "#27ae60", OUT_DIR / "results_lite_ollama_qwen35_4b_standard_20261213_165311.json"),
]

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9.5,
})


def load_all():
    loaded = {}
    for key, _, _, _, path in MODELS:
        loaded[key] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def plot_01_overall_and_paper(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})

    names = [
        "Coze (Paper)", "MGX (Paper)", "Qwen2.5-7B (Ours)", "Manus (Paper)",
        "Granite4-3B (Ours)", "GPT-Agent (Paper)", "Kimi-K2 (Paper)",
        "DeepSeek-V3.1 (Paper)", "Qwen3.5-4B (Ours)", "GPT-5 (Paper)",
        "Qwen3.5-4B* (52 Done)"
    ]
    q35_comp = [r for r in data["qwen35_4b"]["runs"] if r["result"].get("status") != "skipped_due_to_error"]
    q35_comp_acc = sum(r["evaluation"]["accuracy"] for r in q35_comp) / len(q35_comp) * 100.0
    vals = [
        15.30, 18.60,
        data["qwen25_7b"]["summary"]["overall"]["accuracy"] * 100.0,
        26.14,
        data["granite4_3b"]["summary"]["overall"]["accuracy"] * 100.0,
        40.42, 45.95, 47.84,
        data["qwen35_4b"]["summary"]["overall"]["accuracy"] * 100.0,
        55.83,
        q35_comp_acc,
    ]
    cols = [
        "#95a5a6", "#95a5a6", "#e67e22", "#95a5a6", "#2980b9",
        "#95a5a6", "#7fb3d5", "#5499c7", "#27ae60", "#1f618d", "#52be80"
    ]
    bars = ax1.bar(np.arange(len(names)), vals, color=cols, edgecolor="#2c3e50", linewidth=0.5)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.set_xticks(np.arange(len(names)))
    ax1.set_xticklabels(names, fontsize=7.8, rotation=24, ha="right")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 72)
    ax1.set_title("Earth-Bench-Lite Accuracy: Local Models vs Paper Table 2")

    metrics = [("Accuracy", "accuracy"), ("TAO", "tao"), ("TIO", "tio"), ("TEM", "tem"), ("Param Acc", "param_accuracy")]
    x = np.arange(len(metrics))
    w = 0.25
    for idx, (k, _, short, col, _) in enumerate(MODELS):
        mvals = [data[k]["summary"]["overall"][mkey] * 100.0 for _, mkey in metrics]
        b = ax2.bar(x + (idx - 1) * w, mvals, w, label=short, color=col, alpha=0.9)
        for rect, v in zip(b, mvals):
            ax2.text(rect.get_x() + rect.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[0] for m in metrics], fontsize=8.5)
    ax2.set_ylabel("Score (%)")
    ax2.set_ylim(0, 78)
    ax2.set_title("Dual-Level Evaluation Comparison (Ours)")
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_overall_and_paper_baselines.png")
    plt.close(fig)


def plot_02_modality_comparison(data: dict) -> None:
    mods = ["Spectrum", "Products", "RGB"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7), gridspec_kw={"width_ratios": [1.05, 1.15]})

    x = np.arange(len(mods))
    w = 0.24
    for idx, (k, _, short, col, _) in enumerate(MODELS):
        vals = [data[k]["summary"]["by_modality"][m]["accuracy"] * 100.0 for m in mods]
        bars = ax1.bar(x + (idx - 1) * w, vals, w, label=short, color=col)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    # Paper Earth-Agent GPT-5 & DeepSeek-V3.1 reference markers
    gpt5_lite = [65.00, 36.84, 65.71]
    ds_lite = [50.00, 42.11, 51.43]
    ax1.plot(x, gpt5_lite, "k--o", linewidth=1.2, markersize=5, label="Paper GPT-5 (Lite)")
    ax1.plot(x, ds_lite, "k:s", linewidth=1.1, markersize=4.5, alpha=0.7, label="Paper DeepSeek-V3.1 (Lite)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mods)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("Modality Accuracy vs Paper Table 2")
    ax1.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper right")

    # Heatmap: rows = (Model x Modality), cols = [Accuracy, TAO, TIO, TEM, Eff]
    row_labels = []
    mat = []
    for k, _, short, _, _ in MODELS:
        for m in mods:
            bm = data[k]["summary"]["by_modality"][m]
            row_labels.append(f"{short} | {m}")
            mat.append([bm["accuracy"] * 100, bm["tao"] * 100, bm["tio"] * 100, bm["tem"] * 100])
    mat_arr = np.array(mat)
    im = ax2.imshow(mat_arr, cmap="YlGnBu", aspect="auto", vmin=0, vmax=85)
    col_labels = ["Accuracy (%)", "TAO (%)", "TIO (%)", "TEM (%)"]
    ax2.set_xticks(np.arange(len(col_labels)))
    ax2.set_xticklabels(col_labels, fontsize=8.5)
    ax2.set_yticks(np.arange(len(row_labels)))
    ax2.set_yticklabels(row_labels, fontsize=8)
    for i in range(mat_arr.shape[0]):
        for j in range(mat_arr.shape[1]):
            val = mat_arr[i, j]
            ax2.text(j, i, f"{val:.1f}", ha="center", va="center", color="white" if val > 48 else "#1b2631", fontsize=8, fontweight="bold")
    ax2.set_title("Dual-Level Metric Matrix (Model × Modality)")
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_modality_comparison_heatmap.png")
    plt.close(fig)


def plot_03_error_taxonomy_shift(data: dict) -> None:
    err_keys = ["file_hallucination", "invalid_parameters", "unaware_of_termination", "system_error", "tool_hallucination"]
    err_labels = {
        "file_hallucination": "File Hallucination",
        "invalid_parameters": "Invalid Parameters",
        "unaware_of_termination": "Unaware of Termination",
        "system_error": "System Error (Timeouts/Runtime)",
        "tool_hallucination": "Tool Hallucination",
    }
    err_colors = {
        "file_hallucination": "#e67e22",
        "invalid_parameters": "#2ecc71",
        "unaware_of_termination": "#9b59b6",
        "system_error": "#f1c40f",
        "tool_hallucination": "#e74c3c",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Left: 100% stacked composition
    m_labels = [f"{short}\n(n={data[k]['summary']['fine_grained_error_analysis']['total_errors']} errors)" for k, _, short, _, _ in MODELS]
    bottom = np.zeros(len(MODELS))
    for ek in err_keys:
        pcts = np.array([data[k]["summary"]["fine_grained_error_analysis"]["percentages"][ek] for k, _, _, _, _ in MODELS])
        ax1.bar(m_labels, pcts, bottom=bottom, label=err_labels[ek], color=err_colors[ek])
        for i, v in enumerate(pcts):
            if v >= 8:
                ax1.text(i, bottom[i] + v / 2, f"{v:.1f}%", ha="center", va="center", color="#1b2631" if ek == "system_error" else "white", fontsize=8, fontweight="bold")
        bottom += pcts
    ax1.set_ylabel("Share of Total Errors (%)")
    ax1.set_ylim(0, 114)
    ax1.set_title("Shift in Dominant Error Signature Across Models")
    ax1.legend(frameon=False, fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2)

    # Right: Normalized errors per 100 tool calls
    show_keys = ["file_hallucination", "invalid_parameters", "unaware_of_termination", "system_error"]
    x = np.arange(len(show_keys))
    w = 0.25
    for idx, (k, _, short, col, _) in enumerate(MODELS):
        calls = max(data[k]["summary"]["latency_and_batch_analysis"]["total_tool_calls"], 1)
        counts = data[k]["summary"]["fine_grained_error_analysis"]["counts"]
        rates = [counts[ek] / calls * 100.0 for ek in show_keys]
        tot_rate = data[k]["summary"]["fine_grained_error_analysis"]["total_errors"] / calls * 100.0
        bars = ax2.bar(x + (idx - 1) * w, rates, w, label=f"{short} ({tot_rate:.1f}/100 calls)", color=col)
        for b, v in zip(bars, rates):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(["File\nHalluc.", "Invalid\nParams", "Unaware\nTerm.", "System\nError"], fontsize=8.5)
    ax2.set_ylabel("Errors per 100 Tool Calls")
    ax2.set_ylim(0, 31)
    ax2.set_title("Normalized Error Rate (Errors per 100 Tool Calls)")
    ax2.legend(frameon=False, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_error_taxonomy_shift.png")
    plt.close(fig)


def plot_04_latency_batch_pareto(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.7))

    # Left: Pareto Speed vs Accuracy
    sizes_b = {"qwen25_7b": 7.0, "granite4_3b": 3.0, "qwen35_4b": 4.0}
    for k, _, short, col, _ in MODELS:
        s = data[k]["summary"]
        avg_t = s["overall"]["avg_time_per_question_sec"]
        acc = s["overall"]["accuracy"] * 100.0
        ax1.scatter(avg_t, acc, s=sizes_b[k] * 110, color=col, alpha=0.85, edgecolors="#1c2833", linewidth=1.3)
        ax1.text(avg_t, acc + 3.8, f"{short} ({sizes_b[k]:.0f}B)\n{acc:.1f}% @ {avg_t:.1f}s/Q", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    # Also show Qwen3.5 completed-only point
    q35_comp = [r for r in data["qwen35_4b"]["runs"] if r["result"].get("status") != "skipped_due_to_error"]
    q35_t = sum(r["result"]["total_time_sec"] for r in q35_comp) / len(q35_comp)
    q35_a = sum(r["evaluation"]["accuracy"] for r in q35_comp) / len(q35_comp) * 100.0
    ax1.scatter(q35_t, q35_a, s=4.0 * 110, color="#52be80", alpha=0.65, edgecolors="#145a32", linestyle="--", linewidth=1.3)
    ax1.text(q35_t - 4, q35_a + 3.8, f"Qwen3.5-4B (52 non-timeout)\n{q35_a:.1f}% @ {q35_t:.1f}s/Q", ha="center", va="bottom", fontsize=7.8)
    ax1.annotate("", xy=(q35_t, q35_a), xytext=(data["qwen35_4b"]["summary"]["overall"]["avg_time_per_question_sec"], 55.0),
                 arrowprops=dict(arrowstyle="->", linestyle="--", color="#1e8449", lw=1.0))

    ax1.set_xlabel("Average Time per Question (seconds, lower = faster)")
    ax1.set_ylabel("Accuracy (%, higher = better)")
    ax1.set_xlim(15, 115)
    ax1.set_ylim(10, 76)
    ax1.set_title("Accuracy–Latency Pareto Trade-off on RTX 4050 6GB")

    # Right: Latency & Batch Savings (minutes)
    short_names = [short for _, _, short, _, _ in MODELS]
    llm_m = [data[k]["summary"]["latency_and_batch_analysis"]["llm_latency_sec"] / 60.0 for k, _, _, _, _ in MODELS]
    tool_m = [data[k]["summary"]["latency_and_batch_analysis"]["tool_latency_sec"] / 60.0 for k, _, _, _, _ in MODELS]
    saved_m = [data[k]["summary"]["latency_and_batch_analysis"]["batch_optimization"]["estimated_llm_latency_saved_sec"] / 60.0 for k, _, _, _, _ in MODELS]

    x = np.arange(len(MODELS))
    w = 0.34
    ax2.bar(x - w / 2, llm_m, w, label="Actual LLM Time", color="#34495e")
    ax2.bar(x - w / 2, tool_m, w, bottom=llm_m, label="Actual Tool Time", color="#1abc9c")
    ax2.bar(x + w / 2, saved_m, w, label="Est. Time Saved by Batching", color="#27ae60", alpha=0.85)
    for i in range(len(MODELS)):
        tot = llm_m[i] + tool_m[i]
        ax2.text(i - w / 2, tot + 1.2, f"{tot:.1f}m", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax2.text(i + w / 2, saved_m[i] + 1.2, f"-{saved_m[i]:.1f}m", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1e8449")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names)
    ax2.set_ylabel("Time (minutes across 60 tasks)")
    ax2.set_ylim(0, 76)
    ax2.set_title("LLM vs Tool Time & Batch Optimization Savings")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_latency_batch_pareto.png")
    plt.close(fig)


def plot_05_scalability_curves(data: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7))

    # Binned total tool calls for clean cross-model curves
    bins = [("0", 0, 0), ("1-2", 1, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7-10", 7, 10), ("11-14", 11, 14), ("15+", 15, 999)]
    bx = np.arange(len(bins))
    for k, _, short, col, _ in MODELS:
        rs = data[k]["runs"]
        ys = []
        for _, lo, hi in bins:
            sub = [r["evaluation"]["accuracy"] for r in rs if lo <= r["result"]["num_tool_calls"] <= hi]
            ys.append(sum(sub) / len(sub) * 100.0 if sub else np.nan)
        ax1.plot(bx, ys, marker="o", linewidth=2.0, markersize=6, label=short, color=col)
    ax1.axvspan(1.0, 5.2, color="#2ecc71", alpha=0.09, label="Sweet Spot (2-14 calls)")
    ax1.set_xticks(bx)
    ax1.set_xticklabels([b[0] for b in bins])
    ax1.set_xlabel("Total Tool Calls (Binned)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(-5, 92)
    ax1.set_title("Scalability Curve: Accuracy vs Total Tool Calls")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")

    # Unique tool count
    u_bins = [("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3", 3, 3), ("4", 4, 4), ("5", 5, 5), ("6+", 6, 99)]
    ux = np.arange(len(u_bins))
    for k, _, short, col, _ in MODELS:
        rs = data[k]["runs"]
        ys = []
        for _, lo, hi in u_bins:
            sub = [r["evaluation"]["accuracy"] for r in rs if lo <= r["evaluation"]["unique_tool_count"] <= hi]
            ys.append(sum(sub) / len(sub) * 100.0 if sub else np.nan)
        ax2.plot(ux, ys, marker="s", linewidth=2.0, markersize=6, label=short, color=col)
    ax2.axvspan(2.0, 5.0, color="#2ecc71", alpha=0.09, label="Optimal Diversity (2-5 tools)")
    ax2.set_xticks(ux)
    ax2.set_xticklabels([b[0] for b in u_bins])
    ax2.set_xlabel("Unique Tools Used")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(-5, 108)
    ax2.set_title("Scalability Curve: Accuracy vs Unique Tool Diversity")
    ax2.legend(frameon=False, fontsize=8, loc="upper left")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_scalability_curves_comparison.png")
    plt.close(fig)


def plot_06_complementarity_and_categories(data: dict) -> None:
    q_order = [r["question"]["id"] for r in data["qwen25_7b"]["runs"]]
    runs_map = {k: {r["question"]["id"]: r for r in data[k]["runs"]} for k, _, _, _, _ in MODELS}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.1]})

    # Left: 60-question complementarity matrix (4 rows: 3 models + Oracle Union)
    mat = np.zeros((4, 60))
    for i, (k, _, _, _, _) in enumerate(MODELS):
        for j, qid in enumerate(q_order):
            res = runs_map[k][qid]["result"]
            if res.get("status") == "skipped_due_to_error":
                mat[i, j] = -0.5  # timeout marker
            elif runs_map[k][qid]["evaluation"]["accuracy"] == 1.0:
                mat[i, j] = 1.0
            else:
                mat[i, j] = 0.0
    mat[3, :] = (mat[:3, :] == 1.0).any(axis=0).astype(float)

    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#bdc3c7", "#fadbd8", "#27ae60"])
    # Map -0.5 -> 0, 0.0 -> 1, 1.0 -> 2
    disp = np.where(mat < 0, 0, np.where(mat > 0.5, 2, 1))
    ax1.imshow(disp, cmap=cmap, aspect="auto")
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_yticklabels([
        f"Qwen2.5-7B ({int(mat[0].clip(0).sum())}/60)",
        f"Granite4-3B ({int(mat[1].clip(0).sum())}/60)",
        f"Qwen3.5-4B ({int((mat[2]==1).sum())}/60)",
        f"Oracle Union ({int(mat[3].sum())}/60 = 76.7%)",
    ], fontsize=8.5, fontweight="bold")
    ax1.axvline(19.5, color="#2c3e50", linewidth=1.4)
    ax1.axvline(39.5, color="#2c3e50", linewidth=1.4)
    ax1.set_xticks([9.5, 29.5, 49.5])
    ax1.set_xticklabels(["Spectrum (q2..q100)", "Products (q102..q188)", "RGB (q189..q248)"], fontsize=8.5)
    ax1.set_title("60-Task Complementarity Matrix (Green=Correct, Pink=Wrong, Gray=Timeout)")

    # Right: Accuracy by EO Task Family
    def _fam(q):
        tools = {s["tool"] for s in q["reference_steps"]}
        qt = q["question"].lower()
        if "compute_tvdi" in tools:
            return "Drought / TVDI (n=4)"
        if tools & {"estimate_lst_single_channel", "estimate_lst_split_window", "estimate_lst_ttm", "estimate_lst_tes", "compute_ati", "calc_lst_by_ndvi"}:
            return "Thermal / LST Inv. (n=15)"
        if tools & {"compute_pwv_band_ratio", "calculate_ndsi"}:
            return "PWV / Snow Index (n=2)"
        if tools & {"compute_linear_trend", "mann_kendall_trend"}:
            return "Time-Series Trend (n=4)"
        if tools & {"calc_image_stats", "arithmetic_op", "subtract_images"}:
            return "Product Stats/Math (n=18)"
        if "belongs to" in qt:
            return "RGB Scene Class. (n=5)"
        if "count" in qt or "how many" in qt:
            return "RGB Counting/Change (n=3)"
        if "centroid" in qt or "distance" in qt:
            return "RGB Grounding (n=4)"
        return "RGB Detect./Area (n=5)"

    fams = defaultdict(list)
    for qid in q_order:
        fams[_fam(runs_map["qwen25_7b"][qid]["question"])].append(qid)
    fam_names = sorted(fams.keys(), key=lambda f: sum(runs_map["qwen35_4b"][q]["evaluation"]["accuracy"] for q in fams[f]) / len(fams[f]))

    y = np.arange(len(fam_names))
    h = 0.25
    for idx, (k, _, short, col, _) in enumerate(MODELS):
        fvals = [sum(runs_map[k][q]["evaluation"]["accuracy"] for q in fams[f]) / len(fams[f]) * 100.0 for f in fam_names]
        ax2.barh(y + (idx - 1) * h, fvals, h, label=short, color=col)
    ax2.set_yticks(y)
    ax2.set_yticklabels(fam_names, fontsize=8)
    ax2.set_xlabel("Accuracy (%)")
    ax2.set_xlim(0, 108)
    ax2.set_title("Accuracy Breakdown by Earth Observation Task Family")
    ax2.legend(frameon=False, fontsize=8, loc="lower right")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_complementarity_and_task_categories.png")
    plt.close(fig)


def plot_07_trajectory_vs_accuracy(data: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.3), sharey=True)
    metrics = [("TAO", "tao"), ("TIO", "tio"), ("TEM", "tem")]
    x = np.arange(len(metrics))
    w = 0.34

    for ax, (k, _, short, _, _) in zip(axes, MODELS):
        rs = data[k]["runs"]
        corr = [r["evaluation"] for r in rs if r["evaluation"]["accuracy"] == 1.0]
        incorr = [r["evaluation"] for r in rs if r["evaluation"]["accuracy"] == 0.0]
        c_vals = [np.mean([e[m] for e in corr]) * 100.0 for _, m in metrics]
        i_vals = [np.mean([e[m] for e in incorr]) * 100.0 for _, m in metrics]

        b1 = ax.bar(x - w / 2, c_vals, w, label=f"Correct (n={len(corr)})", color="#27ae60")
        b2 = ax.bar(x + w / 2, i_vals, w, label=f"Incorrect (n={len(incorr)})", color="#c0392b", alpha=0.82)
        for rect, v in list(zip(b1, c_vals)) + list(zip(b2, i_vals)):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in metrics])
        ax.set_ylim(0, 88)
        ax.set_title(f"{short}")
        ax.legend(frameon=False, fontsize=8, loc="upper right")
    axes[0].set_ylabel("Mean Trajectory Score (%)")
    fig.suptitle("Trajectory Alignment (TAO / TIO / TEM) on Correct vs Incorrect Predictions", fontsize=11, y=0.98)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(CHARTS_DIR / "07_trajectory_vs_accuracy_correlation.png")
    plt.close(fig)


def plot_08_tool_reliability(data: dict) -> None:
    total_counts = Counter()
    ok_counts = {k: Counter() for k, _, _, _, _ in MODELS}
    all_counts = {k: Counter() for k, _, _, _, _ in MODELS}

    for k, _, _, _, _ in MODELS:
        for r in data[k]["runs"]:
            for s in r["result"]["trajectory"]:
                t = s["tool"]
                total_counts[t] += 1
                all_counts[k][t] += 1
                if s["ok"]:
                    ok_counts[k][t] += 1

    top_tools = [t for t, _ in total_counts.most_common(12)]
    mat = np.full((len(top_tools), len(MODELS)), np.nan)
    annots = [["" for _ in MODELS] for _ in top_tools]
    for i, t in enumerate(top_tools):
        for j, (k, _, _, _, _) in enumerate(MODELS):
            tot = all_counts[k][t]
            if tot > 0:
                rate = ok_counts[k][t] / tot * 100.0
                mat[i, j] = rate
                annots[i][j] = f"{rate:.0f}%\n({ok_counts[k][t]}/{tot})"
            else:
                annots[i][j] = "—"

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color="#ecf0f1")
    im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(MODELS)))
    ax.set_xticklabels([short for _, _, short, _, _ in MODELS], fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(top_tools)))
    ax.set_yticklabels(top_tools, fontsize=8.8)
    for i in range(len(top_tools)):
        for j in range(len(MODELS)):
            txt = annots[i][j]
            v = mat[i, j]
            col = "white" if (not np.isnan(v) and (v < 25 or v > 85)) else "#1b2631"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.6, color=col, fontweight="bold" if txt != "—" else "normal")
    ax.set_title("Per-Tool Execution Success Rate & Invocation Count Across Models")
    fig.colorbar(im, ax=ax, label="Execution Success Rate (%)", fraction=0.04, pad=0.04)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "08_tool_reliability_comparison.png")
    plt.close(fig)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_all()
    plot_01_overall_and_paper(data)
    plot_02_modality_comparison(data)
    plot_03_error_taxonomy_shift(data)
    plot_04_latency_batch_pareto(data)
    plot_05_scalability_curves(data)
    plot_06_complementarity_and_categories(data)
    plot_07_trajectory_vs_accuracy(data)
    plot_08_tool_reliability(data)
    print(f"Generated 8 comparative research charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
