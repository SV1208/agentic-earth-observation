"""Selectively download Earth-Bench subsets (5-task mini5 or 60-task Earth-Bench-Lite).

Question texts and choices come from opendatalab/Earth-Agent (benchmark/question.json),
ground-truth answers and reference tool calls come from extracted_tool_calls_GT.json,
and only the selected question image folders are downloaded from Sssunset/Earth-Bench.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import re
import shutil
import time
from pathlib import Path

import requests

HF_DATASET = "Sssunset/Earth-Bench"
HF_TREE_API = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"
HF_RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
GH_RAW_BASE = "https://raw.githubusercontent.com/opendatalab/Earth-Agent/main"

BENCH_DIR = Path(__file__).resolve().parent
ROOT_DIR = BENCH_DIR.parent
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}

DEFAULT_MINI5_IDS = ["question3", "question52", "question112", "question186", "question191"]

# Map Earth-Agent's 104-tool names to our 35-tool vocabulary for trajectory evaluation
TOOL_NAME_MAP = {
    "get_filelist": "list_images",
    "calculate_batch_ndvi": "calculate_ndvi",
    "calculate_ndvi": "calculate_ndvi",
    "calculate_batch_ndwi": "calculate_ndwi",
    "calculate_batch_ndbi": "calculate_ndbi",
    "calculate_batch_ndsi": "calculate_ndsi",
    "calculate_ndsi": "calculate_ndsi",
    "compute_tvdi": "compute_tvdi",
    "lst_single_channel": "estimate_lst_single_channel",
    "lst_multi_channel": "estimate_lst_split_window",
    "split_window": "estimate_lst_split_window",
    "ttm_lst": "estimate_lst_ttm",
    "temperature_emissivity_separation": "estimate_lst_tes",
    "band_ratio": "compute_pwv_band_ratio",
    "ATI": "compute_ati",
    "calculate_max_lst_by_ndvi": "calc_lst_by_ndvi",
    "calculate_mean_lst_by_ndvi": "calc_lst_by_ndvi",
    "threshold_segmentation": "threshold_segmentation",
    "ChangeOS": "run_rgb_perception_model",
    "MSCN": "run_rgb_perception_model",
    "RemoteCLIP": "run_rgb_perception_model",
    "SM3Det": "run_rgb_perception_model",
    "InstructSAM": "run_rgb_perception_model",
    "RemoteSAM": "run_rgb_perception_model",
    "SAM2": "run_rgb_perception_model",
    "calculate_tif_difference": "detect_change_mask",
    "count_connected_components": "count_connected_components",
    "count_skeleton_contours": "count_connected_components",
    "bboxes2centroids": "bboxes_to_centroids",
    "centroid_distance_extremes": "centroid_distance_extremes",
    "calculate_bbox_area": "calculate_bbox_area",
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
    "calc_batch_image_hotspot_percentage": "calculate_threshold_ratio",
    "subtract": "subtract_images",
    "calculate_area": "calculate_area",
    "calc_threshold_value_mean": "calc_masked_mean",
    "calculate_band_mean_by_condition": "calc_masked_mean",
    "count_pixels_satisfying_conditions": "evaluate_multi_band_conditions",
    "calculate_multi_band_threshold_ratio": "evaluate_multi_band_conditions",
    "calculate_intersection_percentage": "evaluate_multi_band_conditions",
    "image_division_mean": "image_division_mean",
    "get_percentile_value_from_image": "get_image_percentile",
    "max_value_and_index": "find_extremum_with_index",
    "min_value_and_index": "find_extremum_with_index",
    "difference": "arithmetic_op",
    "multiply": "arithmetic_op",
    "division": "arithmetic_op",
    "percentage_change": "arithmetic_op",
    "ceil_number": "arithmetic_op",
    "kelvin_to_celsius": "arithmetic_op",
    "celsius_to_kelvin": "arithmetic_op",
}


def _hf_headers() -> dict:
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _get_json(url: str, headers: dict | None = None, timeout: int = 30, retries: int = 3):
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers or {}, timeout=timeout)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _download_file(url: str, dest: Path, headers: dict | None = None, retries: int = 3) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(retries):
        try:
            with requests.get(url, headers=headers or {}, stream=True, timeout=90) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
            return
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))


def _list_hf_images(q_folder: str) -> list[dict]:
    hf_files = _get_json(f"{HF_TREE_API}/{q_folder}", headers=_hf_headers())
    return [
        f for f in hf_files
        if f.get("type") == "file" and Path(f["path"]).suffix.lower() in IMAGE_EXTS
    ]


def _modality_from_qnum(qnum: int) -> str:
    """Official Earth-Bench modality partition (Table 5: 1-100 Spectrum, 101-188 Products, 189-248 RGB)."""
    if qnum <= 100:
        return "Spectrum"
    if qnum <= 188:
        return "Products"
    return "RGB"


def _normalize_choices(raw_choices: list) -> dict[str, str]:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return {letters[i]: str(opt).strip() for i, opt in enumerate(raw_choices) if i < len(letters)}


def _pick_eval_entry(item: dict, regime: str = "Autonomous Planning") -> dict:
    evals = item.get("evaluation", [])
    for ev in evals:
        if str(ev.get("type", "")).strip().lower() == regime.lower():
            return ev
    return evals[0] if evals else {}


def _select_lite_ids(
    questions_raw: dict, gt_map: dict, max_images: int, per_modality: int = 20, workers: int = 6
) -> tuple[list[str], dict[str, list[dict]]]:
    """Select exactly 60 Earth-Bench-Lite IDs (20 Spectrum, 20 Products, 20 RGB) verified against HF counts."""
    candidates = []
    for k in sorted(questions_raw.keys(), key=int):
        qnum = int(k)
        q_folder = f"question{qnum}"
        item = questions_raw[k]
        gt_item = gt_map.get(q_folder)
        if not item or not gt_item or not item.get("choices"):
            continue
        tc = gt_item.get("tool_calls", [])
        files = tc[0].get("output", []) if tc and tc[0].get("name") == "get_filelist" and isinstance(tc[0].get("output"), list) else []
        if 1 <= len(files) <= max_images:
            candidates.append((qnum, q_folder))

    hf_cache: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fmap = {pool.submit(_list_hf_images, qf): (qnum, qf) for qnum, qf in candidates}
        for fut in as_completed(fmap):
            _, qf = fmap[fut]
            try:
                hf_cache[qf] = fut.result()
            except Exception:
                hf_cache[qf] = []

    buckets = {"Spectrum": [], "Products": [], "RGB": []}
    for qnum, qf in candidates:
        imgs = hf_cache.get(qf, [])
        if 1 <= len(imgs) <= max_images:
            buckets[_modality_from_qnum(qnum)].append(qf)

    selected = []
    for mod in ("Spectrum", "Products", "RGB"):
        pool = buckets[mod]
        if len(pool) <= per_modality:
            chosen = pool
        else:
            step = (len(pool) - 1) / (per_modality - 1)
            chosen = [pool[round(i * step)] for i in range(per_modality)]
        print(f"Earth-Bench-Lite {mod}: selected {len(chosen)} from {len(pool)} verified HF tasks (<= {max_images} images).")
        selected.extend(chosen)
    return selected, hf_cache


def _download_question(
    idx: int,
    total: int,
    qnum_str: str,
    item: dict,
    gt_item: dict,
    images_dir: Path,
    regime: str,
    max_images: int,
    cached_imgs: list[dict] | None = None,
) -> dict | None:
    q_folder = f"question{qnum_str}"
    img_files = cached_imgs if cached_imgs is not None else _list_hf_images(q_folder)
    if not img_files or len(img_files) > max_images:
        print(f"[{idx}/{total}] Skipping {q_folder}: {len(img_files)} images (limit {max_images}).")
        return None

    local_qdir = images_dir / q_folder
    local_qdir.mkdir(parents=True, exist_ok=True)
    print(f"[{idx}/{total}] Downloading {len(img_files)} image(s) for {q_folder}...")
    for f in img_files:
        rpath = f["path"]
        _download_file(f"{HF_RESOLVE_BASE}/{rpath}", local_qdir / Path(rpath).name, headers=_hf_headers())

    ev = _pick_eval_entry(item, regime=regime)
    answer = str(gt_item.get("final_answer") or ev.get("gt_answer", {}).get("whitelist") or "").strip().upper()
    ref_steps = []
    for tc in gt_item.get("tool_calls", []):
        mapped = TOOL_NAME_MAP.get(tc.get("name", ""), tc.get("name", ""))
        ref_steps.append({"tool": mapped, "args": {}})

    return {
        "id": q_folder,
        "source": HF_DATASET,
        "category": ev.get("type", regime),
        "regime": ev.get("type", regime),
        "modality": _modality_from_qnum(int(qnum_str)),
        "images_dir": local_qdir.relative_to(ROOT_DIR).as_posix(),
        "question": str(ev.get("question", "")).strip(),
        "choices": _normalize_choices(item["choices"]),
        "answer": answer,
        "reference_steps": ref_steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Earth-Bench subsets (mini5 or 60-question lite).")
    parser.add_argument("--preset", default="mini5", choices=["mini5", "lite"], help="Dataset preset to download.")
    parser.add_argument("--question-ids", nargs="*", default=None, help="Optional explicit folder IDs (overrides preset).")
    parser.add_argument("--max-images", type=int, default=20, help="Skip folders exceeding N images (default: 20).")
    parser.add_argument(
        "--regime",
        default="Autonomous Planning",
        choices=["Autonomous Planning", "Instruction Following"],
        help="Earth-Bench query regime.",
    )
    parser.add_argument("--workers", type=int, default=6, help="Concurrent question downloads (default: 6).")
    args = parser.parse_args()

    if args.preset == "lite":
        out_dir = BENCH_DIR / "earth_bench_lite"
    else:
        out_dir = BENCH_DIR
    images_dir = out_dir / "images"
    questions_file = out_dir / "questions.json"

    print("Fetching Earth-Bench metadata from opendatalab/Earth-Agent...")
    questions_raw = _get_json(f"{GH_RAW_BASE}/benchmark/question.json")
    gt_list = _get_json(f"{GH_RAW_BASE}/extracted_tool_calls_GT.json")
    gt_map = {row["question_index"]: row for row in gt_list}

    model_csv = BENCH_DIR / "model_results.csv"
    if not model_csv.exists():
        print("Downloading benchmark/model_results.csv for RGB perception tools...")
        _download_file(f"{GH_RAW_BASE}/benchmark/model_results.csv", model_csv)

    hf_cache: dict[str, list[dict]] = {}
    if args.question_ids:
        target_ids = args.question_ids
    elif args.preset == "lite":
        target_ids, hf_cache = _select_lite_ids(
            questions_raw, gt_map, max_images=args.max_images, per_modality=20, workers=args.workers
        )
    else:
        target_ids = DEFAULT_MINI5_IDS

    images_dir.mkdir(parents=True, exist_ok=True)
    target_folders = set()
    for q in target_ids:
        m = re.search(r"(\d+)", q)
        if m:
            target_folders.add("question" + m.group(1))
    for existing in images_dir.iterdir():
        if existing.is_dir() and existing.name not in target_folders:
            shutil.rmtree(existing)

    jobs = []
    for qid_raw in target_ids:
        m = re.search(r"(\d+)", qid_raw)
        if not m:
            continue
        num_str = m.group(1)
        q_folder = f"question{num_str}"
        item = questions_raw.get(num_str)
        gt_item = gt_map.get(q_folder)
        if item and gt_item and item.get("choices"):
            jobs.append((num_str, item, gt_item))

    results_by_qnum: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(
                _download_question,
                idx + 1,
                len(jobs),
                num_str,
                item,
                gt_item,
                images_dir,
                args.regime,
                args.max_images,
                hf_cache.get(f"question{num_str}"),
            ): int(num_str)
            for idx, (num_str, item, gt_item) in enumerate(jobs)
        }
        for fut in as_completed(future_map):
            qnum = future_map[fut]
            rec = fut.result()
            if rec is not None:
                results_by_qnum[qnum] = rec

    saved_questions = [results_by_qnum[k] for k in sorted(results_by_qnum.keys())]
    questions_file.parent.mkdir(parents=True, exist_ok=True)
    questions_file.write_text(json.dumps(saved_questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(saved_questions)} real Earth-Bench questions to: {questions_file}")


if __name__ == "__main__":
    main()
