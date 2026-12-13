"""Generate reproducible analysis charts for the qwen3.5:4b Earth-Bench-Lite run."""

import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent.parent
RESULTS_PATH = PROJECT_DIR / "outputs" / "results_lite_ollama_qwen35_4b_standard_20261213_165311.json"
CHARTS_DIR = BASE_DIR / "charts"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def load_data() -> dict:
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def plot_paper_comparison(summary: dict) -> None:
    models = [
        "Coze\n(General)",
        "MGX\n(General)",
        "Qwen3-32B\n(Paper Full AP)",
        "Manus\n(General)",
        "GPT-Agent\n(General)",
        "Earth-Agent\n(Kimi-K2)",
        "Earth-Agent\n(DeepSeek-V3.1)",
        "Qwen3.5-4B\n(Ours, Local 6GB)",
        "Earth-Agent\n(GPT-5)",
    ]
    accs = [15.30, 18.60, 20.65, 26.14, 40.42, 45.95, 47.84, summary["overall"]["accuracy"] * 100.0, 55.83]
    colors = ["#95a5a6", "#95a5a6", "#7f8c8d", "#95a5a6", "#95a5a6", "#3498db", "#2980b9", "#e67e22", "#1f618d"]

    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    bars = ax.bar(models, accs, color=colors, edgecolor="#2c3e50", linewidth=0.6)
    for b, val in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 66)
    ax.set_title("Earth-Bench-Lite Accuracy: Local Qwen3.5-4B (Ours) vs Paper Baselines (Tables 1 & 2)")
    ax.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "01_paper_benchmark_comparison.png")
    plt.close(fig)


def plot_modality_performance(summary: dict) -> None:
    mods = ["Spectrum", "Products", "RGB"]
    metrics = [
        ("Accuracy", "accuracy", "#2ecc71"),
        ("TAO", "tao", "#3498db"),
        ("TIO", "tio", "#9b59b6"),
        ("TEM", "tem", "#e74c3c"),
        ("Param Acc", "param_accuracy", "#f39c12"),
    ]
    x = np.arange(len(mods))
    width = 0.15

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    for i, (label, key, color) in enumerate(metrics):
        vals = [summary["by_modality"][m][key] * 100.0 for m in mods]
        offset = (i - 2) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.9)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{m}\n(Eff={summary['by_modality'][m]['efficiency']:.2f})" for m in mods])
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 95)
    ax.set_title("Qwen3.5-4B Dual-Level Metrics Across Modalities (Earth-Bench-Lite)")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_modality_performance.png")
    plt.close(fig)


def plot_error_analysis(summary: dict) -> None:
    err = summary["fine_grained_error_analysis"]
    labels_map = {
        "system_error": "System Error (8 Timeouts + 2 IndexErr)",
        "unaware_of_termination": "Unaware of Termination",
        "file_hallucination": "File Hallucination",
        "invalid_parameters": "Invalid Parameters",
        "tool_hallucination": "Tool Hallucination",
    }
    colors_map = {
        "system_error": "#f1c40f",
        "unaware_of_termination": "#9b59b6",
        "file_hallucination": "#e67e22",
        "invalid_parameters": "#2ecc71",
        "tool_hallucination": "#e74c3c",
    }
    keys = [k for k in labels_map if err["counts"].get(k, 0) > 0]
    counts = [err["counts"][k] for k in keys]
    labels = [f"{labels_map[k]}\n({err['counts'][k]} | {err['percentages'][k]}%)" for k in keys]
    colors = [colors_map[k] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    wedges, _ = ax1.pie(counts, colors=colors, startangle=140, wedgeprops={"width": 0.45, "edgecolor": "white"})
    ax1.legend(wedges, labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.0)
    ax1.set_title(f"Overall Error Taxonomy (Total = {err['total_errors']} errors)\n[Tool Hallucination = 0%]")

    mods = ["Spectrum", "Products", "RGB"]
    bottom = np.zeros(len(mods))
    for k in ("system_error", "unaware_of_termination", "file_hallucination", "invalid_parameters"):
        vals = np.array([err["by_modality"][m][k] for m in mods], dtype=float)
        ax2.bar(mods, vals, bottom=bottom, label=labels_map[k], color=colors_map[k])
        for idx, v in enumerate(vals):
            if v >= 2:
                ax2.text(idx, bottom[idx] + v / 2, f"{int(v)}", ha="center", va="center", color="#1c2833", fontsize=8.5, fontweight="bold")
        bottom += vals

    for idx, tot in enumerate(bottom):
        ax2.text(idx, tot + 0.3, f"Total: {int(tot)}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Error Count")
    ax2.set_ylim(0, 11)
    ax2.set_title("Fine-Grained Error Counts by Modality (Paper Fig. 7 Style)")
    ax2.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_fine_grained_error_analysis.png")
    plt.close(fig)


def plot_latency_and_batch(runs: list[dict], summary: dict) -> None:
    lat = summary["latency_and_batch_analysis"]
    mods = ["Spectrum", "Products", "RGB"]
    llm_by_mod = [sum(r["result"]["llm_latency_sec"] for r in runs if r["question"]["modality"] == m) for m in mods]
    tool_by_mod = [sum(r["result"]["tool_latency_sec"] for r in runs if r["question"]["modality"] == m) for m in mods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.6))

    ax1.bar(mods, llm_by_mod, label=f"LLM Latency ({lat['llm_latency_pct']}%)", color="#34495e")
    ax1.bar(mods, tool_by_mod, bottom=llm_by_mod, label=f"Tool Latency ({lat['tool_latency_pct']}%)", color="#1abc9c")
    for i, (l_v, t_v) in enumerate(zip(llm_by_mod, tool_by_mod)):
        ax1.text(i, l_v + t_v + 25, f"{l_v + t_v:.1f}s\n(Tools: {t_v:.1f}s)", ha="center", va="bottom", fontsize=8)
    ax1.set_ylabel("Active Inference + Tool Latency (s)")
    ax1.set_ylim(0, 1600)
    ax1.set_title(f"Latency Breakdown (Total Wall Time: {lat['benchmark_wall_time_sec']:.1f}s)")
    ax1.legend(frameon=False, fontsize=8.5)

    bo = lat["batch_optimization"]
    cats = ["Actual LLM Turns\n(With Batching)", "Estimated Turns\nWithout Batching", "LLM Calls Saved\nby Batching"]
    turn_vals = [lat["total_llm_turns"], lat["total_llm_turns"] + bo["llm_calls_saved_by_batching"], bo["llm_calls_saved_by_batching"]]
    bars = ax2.bar(cats, turn_vals, color=["#2980b9", "#95a5a6", "#27ae60"])
    for b, v in zip(bars, turn_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 10, f"{v}", ha="center", va="bottom", fontweight="bold")
    ax2.set_ylabel("Number of LLM Turns")
    ax2.set_ylim(0, 620)
    ax2.set_title(
        f"Batch Optimization (Paper Appendix E.2)\n"
        f"{bo['batch_calls']} batch calls saved ~{bo['estimated_llm_latency_saved_sec']/60:.1f} min"
    )

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_latency_and_batch_optimization.png")
    plt.close(fig)


def plot_scalability(summary: dict) -> None:
    scal = summary["scalability_analysis"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    tc = scal["by_total_tool_calls"]
    xs = [int(k) for k in tc.keys()]
    ys = [tc[k]["accuracy_pct"] for k in tc.keys()]
    sizes = [tc[k]["questions"] * 48 for k in tc.keys()]
    ax1.scatter(xs, ys, s=sizes, alpha=0.75, color="#3498db", edgecolors="#1b4f72", linewidth=1.2)
    for idx, (x_v, y_v, k) in enumerate(zip(xs, ys, tc.keys())):
        dy = 6.5 if idx % 2 == 0 else -8.0
        if x_v in (2, 3):
            dy = 7.5 if x_v == 2 else -8.5
        ax1.text(x_v, y_v + dy, f"n={tc[k]['questions']}", ha="center", va="center", fontsize=7.5)
    ax1.axvspan(2, 12, color="#2ecc71", alpha=0.12, label="High-Perf Range (2-12 calls)")
    ax1.set_xlabel("Total Tool Calls")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_ylim(-16, 114)
    ax1.set_title("Accuracy vs Total Tool Calls (Paper Table 12 Style)")
    ax1.legend(frameon=False, fontsize=8)

    uc = scal["by_unique_tool_count"]
    ux = [int(k) for k in uc.keys()]
    uy = [uc[k]["accuracy_pct"] for k in uc.keys()]
    usizes = [uc[k]["questions"] * 48 for k in uc.keys()]
    ax2.scatter(ux, uy, s=usizes, alpha=0.75, color="#e67e22", edgecolors="#7e5109", linewidth=1.2)
    for x_v, y_v, k in zip(ux, uy, uc.keys()):
        dy = 6.0 if x_v != 3 else -8.5
        ax2.text(x_v, y_v + dy, f"n={uc[k]['questions']}", ha="center", va="center", fontsize=7.5)
    ax2.axvspan(2, 5, color="#2ecc71", alpha=0.12, label="Optimal Unique Tools (2-5)")
    ax2.set_xlabel("Unique Tools Used")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_ylim(-14, 114)
    ax2.set_title("Accuracy vs Unique Tool Count (Paper Figs 8-10 Style)")
    ax2.legend(frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_scalability_tool_calls.png")
    plt.close(fig)


def plot_tool_usage_and_diagnostics(runs: list[dict]) -> None:
    tool_ok = Counter()
    tool_err = Counter()
    for r in runs:
        for s in r["result"]["trajectory"]:
            if s["ok"]:
                tool_ok[s["tool"]] += 1
            else:
                tool_err[s["tool"]] += 1
    top_tools = [t for t, _ in (tool_ok + tool_err).most_common(12)][::-1]
    ok_vals = [tool_ok[t] for t in top_tools]
    err_vals = [tool_err[t] for t in top_tools]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.4, 1.0]})

    y = np.arange(len(top_tools))
    ax1.barh(y, ok_vals, label="Succeeded", color="#2ecc71")
    ax1.barh(y, err_vals, left=ok_vals, label="Failed (Error)", color="#e74c3c")
    ax1.set_yticks(y)
    ax1.set_yticklabels(top_tools, fontsize=8.5)
    ax1.set_xlabel("Invocation Count")
    ax1.set_title("Top Tools Invoked by Qwen3.5-4B (98.8% Call Success)")
    ax1.legend(frameon=False, fontsize=8.5)

    correct = sum(1 for r in runs if r["evaluation"]["accuracy"] == 1.0)
    skipped = sum(1 for r in runs if r["result"].get("status") == "skipped_due_to_error")
    wrong_choice = len(runs) - correct - skipped
    started_list = sum(1 for r in runs if r["result"]["trajectory"] and r["result"]["trajectory"][0]["tool"] == "list_images")
    repair_used = sum(1 for r in runs if r["result"].get("format_repair_used"))

    cats = ["Skipped (120s Timeout)", "Format Repair Rescued", "Wrong Option Letter", "Correct Answer", "Started with list_images"]
    vals = [skipped, repair_used, wrong_choice, correct, started_list]
    cols = ["#7f8c8d", "#3498db", "#e67e22", "#27ae60", "#2980b9"]
    yb = np.arange(len(cats))
    bars = ax2.barh(yb, vals, color=cols)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v}/60 ({v/60*100:.1f}%)", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_yticks(yb)
    ax2.set_yticklabels(cats, fontsize=8.5)
    ax2.set_xlabel("Number of Questions (out of 60)")
    ax2.set_xlim(0, 72)
    ax2.set_title("Behavioral Diagnostics Across 60 Tasks")

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_tool_usage_and_diagnostics.png")
    plt.close(fig)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    data = load_data()
    summary = data["summary"]
    runs = data["runs"]

    plot_paper_comparison(summary)
    plot_modality_performance(summary)
    plot_error_analysis(summary)
    plot_latency_and_batch(runs, summary)
    plot_scalability(summary)
    plot_tool_usage_and_diagnostics(runs)
    print(f"Generated 6 analysis charts in {CHARTS_DIR}")


if __name__ == "__main__":
    main()
