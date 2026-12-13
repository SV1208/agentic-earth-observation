"""Selectively download 5 real questions and their images from Sssunset/Earth-Bench.

Question texts and choices come from opendatalab/Earth-Agent (benchmark/question.json),
ground-truth answers and reference tool calls come from extracted_tool_calls_GT.json,
and only the image folders for the 5 selected questions are downloaded from Sssunset/Earth-Bench.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import requests

HF_DATASET = "Sssunset/Earth-Bench"
HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
GH_RAW_BASE = "https://raw.githubusercontent.com/opendatalab/Earth-Agent/main"

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
IMAGES_DIR = BENCH_DIR / "images"
QUESTIONS_FILE = BENCH_DIR / "questions.json"
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

# Default 5 diverse questions (<=14 images each) spanning Spectrum, Products, and RGB
DEFAULT_QUESTION_IDS = ["question3", "question52", "question112", "question186", "question191"]

# Map Earth-Agent's 104-tool names to our 18-tool vocabulary for trajectory evaluation
TOOL_NAME_MAP = {
    "get_filelist": "list_images",
    "calculate_batch_ndvi": "calculate_ndvi",
    "calculate_ndvi": "calculate_ndvi",
    "calculate_batch_ndwi": "calculate_ndwi",
    "calculate_batch_ndbi": "calculate_ndbi",
    "compute_tvdi": "compute_tvdi",
    "lst_single_channel": "estimate_lst_single_channel",
    "lst_multi_channel": "estimate_lst_split_window",
    "split_window": "estimate_lst_split_window",
    "threshold_segmentation": "threshold_segmentation",
    "ChangeOS": "detect_change_mask",
    "calculate_tif_difference": "detect_change_mask",
    "count_connected_components": "count_connected_components",
    "count_skeleton_contours": "count_connected_components",
    "MSCN": "inspect_rgb_image",
    "RemoteCLIP": "inspect_rgb_image",
    "SM3Det": "inspect_rgb_image",
    "InstructSAM": "inspect_rgb_image",
    "RemoteSAM": "inspect_rgb_image",
    "compute_linear_trend": "compute_linear_trend",
    "mann_kendall_test": "mann_kendall_trend",
    "count_spikes_from_values": "count_spikes",
    "calc_batch_image_mean": "calc_image_stats",
    "calc_batch_image_mean_mean": "calc_image_stats",
    "calc_batch_image_max": "calc_image_stats",
    "calc_batch_image_min": "calc_image_stats",
    "calc_batch_image_sum": "calc_image_stats",
    "mean": "calc_image_stats",
    "calculate_threshold_ratio": "calculate_threshold_ratio",
    "count_images_exceeding_threshold_ratio": "calculate_threshold_ratio",
    "difference": "arithmetic_op",
    "subtract": "arithmetic_op",
    "multiply": "arithmetic_op",
    "division": "arithmetic_op",
    "percentage_change": "arithmetic_op",
    "kelvin_to_celsius": "arithmetic_op",
    "celsius_to_kelvin": "arithmetic_op",
}


def _hf_headers() -> dict:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _get_json(url: str, headers: dict | None = None, timeout: int = 30):
    resp = requests.get(url, headers=headers or {}, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _download_file(url: str, dest: Path, headers: dict | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, headers=headers or {}, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)


def _infer_modality(filenames: list[str]) -> str:
    lows = [f.lower() for f in filenames]
    if all(f.endswith((".png", ".jpg", ".jpeg")) for f in lows):
        return "RGB"
    if any(k in name for name in lows for k in ("_b4", "_b5", "bt10", "bt_31", "bt_32", "reflectance")):
        return "Spectrum"
    return "Products"


def _normalize_choices(raw_choices: list) -> dict[str, str]:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return {letters[i]: str(opt).strip() for i, opt in enumerate(raw_choices) if i < len(letters)}


def _pick_eval_entry(item: dict, regime: str = "Autonomous Planning") -> dict:
    evals = item.get("evaluation", [])
    for ev in evals:
        if str(ev.get("type", "")).strip().lower() == regime.lower():
            return ev
    return evals[0] if evals else {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 5 real Earth-Bench questions and images.")
    parser.add_argument(
        "--question-ids",
        nargs="*",
        default=DEFAULT_QUESTION_IDS,
        help="Earth-Bench folder IDs to download (default: 5 diverse tasks).",
    )
    parser.add_argument("--num", type=int, default=5, help="Max number of questions to save.")
    parser.add_argument("--max-images", type=int, default=20, help="Skip folders exceeding N images.")
    parser.add_argument(
        "--regime",
        default="Autonomous Planning",
        choices=["Autonomous Planning", "Instruction Following"],
        help="Earth-Bench query regime.",
    )
    args = parser.parse_args()

    print("Fetching Earth-Bench metadata from opendatalab/Earth-Agent...")
    questions_raw = _get_json(f"{GH_RAW_BASE}/benchmark/question.json")
    gt_list = _get_json(f"{GH_RAW_BASE}/extracted_tool_calls_GT.json")
    gt_map = {row["question_index"]: row for row in gt_list}

    if IMAGES_DIR.exists():
        shutil.rmtree(IMAGES_DIR)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    saved_questions = []
    for qid_raw in args.question_ids:
        if len(saved_questions) >= args.num:
            break
        m = re.search(r"(\d+)", qid_raw)
        if not m:
            continue
        num_str = m.group(1)
        q_folder = f"question{num_str}"
        item = questions_raw.get(num_str)
        gt_item = gt_map.get(q_folder)
        if not item or not gt_item or not item.get("choices"):
            print(f"Skipping {q_folder}: missing question, choices, or GT.")
            continue

        # List files in Sssunset/Earth-Bench/<q_folder>
        hf_files = _get_json(f"{HF_TREE_API}/{q_folder}", headers=_hf_headers())
        img_files = [
            f for f in hf_files
            if f.get("type") == "file" and Path(f["path"]).suffix.lower() in IMAGE_EXTS
        ]
        if not img_files or len(img_files) > args.max_images:
            print(f"Skipping {q_folder}: {len(img_files)} images (limit {args.max_images}).")
            continue

        local_qdir = IMAGES_DIR / q_folder
        local_qdir.mkdir(parents=True, exist_ok=True)
        print(f"[{len(saved_questions) + 1}/{args.num}] Downloading {len(img_files)} image(s) for {q_folder}...")
        downloaded_names = []
        for f in img_files:
            rpath = f["path"]
            fname = Path(rpath).name
            _download_file(f"{HF_RESOLVE_BASE}/{rpath}", local_qdir / fname, headers=_hf_headers())
            downloaded_names.append(fname)

        ev = _pick_eval_entry(item, regime=args.regime)
        answer = str(gt_item.get("final_answer") or ev.get("gt_answer", {}).get("whitelist") or "").strip().upper()
        ref_steps = []
        for tc in gt_item.get("tool_calls", []):
            mapped = TOOL_NAME_MAP.get(tc.get("name", ""), tc.get("name", ""))
            ref_steps.append({"tool": mapped, "args": {}})

        saved_questions.append({
            "id": q_folder,
            "source": HF_DATASET,
            "category": ev.get("type", args.regime),
            "regime": ev.get("type", args.regime),
            "modality": _infer_modality(downloaded_names),
            "images_dir": local_qdir.relative_to(ROOT_DIR).as_posix(),
            "question": str(ev.get("question", "")).strip(),
            "choices": _normalize_choices(item["choices"]),
            "answer": answer,
            "reference_steps": ref_steps,
        })

    QUESTIONS_FILE.write_text(json.dumps(saved_questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(saved_questions)} real Earth-Bench questions to: {QUESTIONS_FILE}")


if __name__ == "__main__":
    main()
