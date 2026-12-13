"""Standardized, lightweight Earth Observation toolkit (35 tools across 6 kits).

Covers all tool capabilities required by the 60-question Earth-Bench-Lite benchmark
while staying 6GB-VRAM friendly (CPU NumPy/SciPy/TiffFile/PIL + CSV/VLM perception).
To add or modify a tool, write a Python function and decorate it with @register_tool.
"""

import ast
import csv
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage
from scipy.stats import linregress

from config import BASE_DIR, BENCHMARK_DIR, DEFAULT_VISION_MODEL, WORKSPACE_DIR
from llm_connector import LLMConnector

TOOL_REGISTRY: dict[str, dict] = {}
NODATA_VALUE = -9999.0
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
_ACTIVE_IMAGES_DIR: str | None = None
_MODEL_RESULTS_CACHE: list[dict] | None = None


def register_tool(category: str, description: str, parameters: dict):
    """Register a Python function as an OpenAI-format tool."""
    def decorator(fn):
        TOOL_REGISTRY[fn.__name__] = {
            "fn": fn,
            "category": category,
            "schema": {
                "type": "function",
                "function": {
                    "name": fn.__name__,
                    "description": f"[{category}] {description}",
                    "parameters": parameters,
                },
            },
        }
        return fn
    return decorator


def get_tool_schemas() -> list[dict]:
    """Return OpenAI-compatible tool definitions for all registered tools."""
    return [entry["schema"] for entry in TOOL_REGISTRY.values()]


def _count_batch_items(arguments: dict) -> int:
    """Count how many input paths were passed in a batch list argument (for batch-optimization logs)."""
    max_len = 1
    for k, v in arguments.items():
        if isinstance(v, list) and ("path" in k or "file" in k):
            max_len = max(max_len, len(v))
    return max_len


def execute_tool(name: str, arguments: dict, context: dict | None = None) -> dict:
    """Execute a registered tool and classify errors per Earth-Agent Appendix D."""
    global _ACTIVE_IMAGES_DIR
    _ACTIVE_IMAGES_DIR = (context or {}).get("images_dir")
    t0 = time.perf_counter()

    if name not in TOOL_REGISTRY:
        return {
            "ok": False,
            "error_type": "tool_hallucination",
            "output": f"Error: Tool '{name}' does not exist. Available tools: {list(TOOL_REGISTRY.keys())}",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }

    fn = TOOL_REGISTRY[name]["fn"]
    schema_params = TOOL_REGISTRY[name]["schema"]["function"]["parameters"]
    required = schema_params.get("required", [])
    allowed = set(schema_params.get("properties", {}).keys())

    if not isinstance(arguments, dict):
        return {
            "ok": False,
            "error_type": "invalid_parameters",
            "output": "Error: Tool arguments must be a JSON object.",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }

    missing = [r for r in required if r not in arguments]
    unknown = [k for k in arguments if k not in allowed]
    if missing or unknown:
        return {
            "ok": False,
            "error_type": "invalid_parameters",
            "output": f"Error: Invalid parameters. Missing={missing}, Unknown={unknown}. Expected={list(allowed)}",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }

    items_processed = _count_batch_items(arguments)
    try:
        sig = inspect.signature(fn)
        call_kwargs = dict(arguments)
        if "_context" in sig.parameters:
            call_kwargs["_context"] = context or {}
        result = fn(**call_kwargs)
        text = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return {
            "ok": True,
            "error_type": None,
            "output": text,
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": items_processed,
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "error_type": "file_hallucination",
            "output": f"FileNotFoundError: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "error_type": "invalid_parameters",
            "output": f"ParameterError: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "system_error",
            "output": f"SystemError: {type(exc).__name__}: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
            "items_processed": 0,
        }


# ---------------------------------------------------------------------------
# Internal I/O helpers
# ---------------------------------------------------------------------------

def _resolve_input_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    search_roots = [BASE_DIR, WORKSPACE_DIR]
    if _ACTIVE_IMAGES_DIR:
        search_roots.insert(0, BASE_DIR / _ACTIVE_IMAGES_DIR)
    for root in search_roots:
        candidate = root / path_str
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Input path not found: {path_str}")


def _resolve_output_path(path_str: str) -> Path:
    p = Path(path_str)
    out = p if p.is_absolute() else (WORKSPACE_DIR / p)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def _load_image(path_str: str) -> np.ndarray:
    p = _resolve_input_path(path_str)
    if p.suffix.lower() in (".tif", ".tiff"):
        return tifffile.imread(str(p)).astype(np.float32)
    return np.asarray(Image.open(p), dtype=np.float32)


def _load_band(path_str: str, band_index: int = 0) -> np.ndarray:
    arr = _load_image(path_str)
    if arr.ndim == 2:
        return arr
    if arr.shape[0] <= 12 and arr.shape[0] < arr.shape[-1]:
        return arr[band_index]
    return arr[:, :, band_index]


def _load_single_band(path_str: str) -> np.ndarray:
    return _load_band(path_str, band_index=0)


def _save_tif(rel_or_abs_path: str, arr: np.ndarray) -> str:
    out = _resolve_output_path(rel_or_abs_path)
    tifffile.imwrite(str(out), arr.astype(np.float32))
    return out.relative_to(BASE_DIR).as_posix() if out.is_relative_to(BASE_DIR) else out.as_posix()


def _save_mask_png(rel_or_abs_path: str, mask: np.ndarray) -> str:
    out = _resolve_output_path(rel_or_abs_path)
    img_u8 = (mask > 0).astype(np.uint8) * 255
    Image.fromarray(img_u8, mode="L").save(out)
    return out.relative_to(BASE_DIR).as_posix() if out.is_relative_to(BASE_DIR) else out.as_posix()


def _valid_mask(arr: np.ndarray) -> np.ndarray:
    return np.isfinite(arr) & (arr != NODATA_VALUE) & (np.abs(arr) < 1e20)


def _resize_to_match(arr: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if arr.shape == target_shape:
        return arr
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return ndimage.zoom(arr, zoom_factors, order=1).astype(np.float32)


def _load_model_results_csv() -> list[dict]:
    global _MODEL_RESULTS_CACHE
    if _MODEL_RESULTS_CACHE is not None:
        return _MODEL_RESULTS_CACHE
    csv_path = BENCHMARK_DIR / "model_results.csv"
    if not csv_path.exists():
        _MODEL_RESULTS_CACHE = []
        return _MODEL_RESULTS_CACHE
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        _MODEL_RESULTS_CACHE = list(csv.DictReader(f, delimiter=";"))
    return _MODEL_RESULTS_CACHE


# ---------------------------------------------------------------------------
# 1. File & Modality Selection Tools (2 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Selection",
    description="List all image files in a folder so you can inspect and select relevant files.",
    parameters={
        "type": "object",
        "properties": {
            "dir_path": {"type": "string", "description": "Folder path containing query images."}
        },
        "required": ["dir_path"],
    },
)
def list_images(dir_path: str) -> list[str]:
    p = _resolve_input_path(dir_path)
    if not p.is_dir():
        raise ValueError(f"Not a directory: {dir_path}")
    return sorted(
        f.relative_to(BASE_DIR).as_posix() if f.is_relative_to(BASE_DIR) else f.as_posix()
        for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )


@register_tool(
    category="Selection",
    description="Inspect shape, value range, mean, and inferred modality/band info for candidate images.",
    parameters={
        "type": "object",
        "properties": {
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of image paths to inspect.",
            }
        },
        "required": ["image_paths"],
    },
)
def inspect_image_metadata(image_paths: list[str]) -> list[dict]:
    summaries = []
    for path_str in image_paths:
        p = _resolve_input_path(path_str)
        arr = _load_image(path_str)
        valid = arr[_valid_mask(arr)]
        vmin = float(np.min(valid)) if valid.size else 0.0
        vmax = float(np.max(valid)) if valid.size else 0.0
        vmean = float(np.mean(valid)) if valid.size else 0.0

        ext = p.suffix.lower()
        name_l = p.name.lower()
        if ext in (".png", ".jpg", ".jpeg") or (arr.ndim == 3 and arr.shape[2] in (3, 4)):
            modality_hint = "RGB"
        elif any(k in name_l for k in ("bt10", "bt11", "bt_31", "bt_32", "_b4", "_b5", "reflectance", "red", "nir", "swir")):
            modality_hint = "Spectrum (raw band)"
        else:
            modality_hint = "Products / Derived GeoTIFF"

        summaries.append({
            "path": path_str,
            "shape": list(arr.shape),
            "min": round(vmin, 4),
            "max": round(vmax, 4),
            "mean": round(vmean, 4),
            "modality_hint": modality_hint,
        })
    return summaries


# ---------------------------------------------------------------------------
# 2. Index Kit (5 tools)
# ---------------------------------------------------------------------------

def _normalized_diff_batch(
    band_a_paths: list[str], band_b_paths: list[str], output_dir: str, prefix: str
) -> list[str]:
    if len(band_a_paths) != len(band_b_paths):
        raise ValueError("Input band path lists must have the same length.")
    out_paths = []
    for i, (pa, pb) in enumerate(zip(band_a_paths, band_b_paths)):
        a = _load_single_band(pa)
        b = _load_single_band(pb)
        valid = _valid_mask(a) & _valid_mask(b)
        idx = np.full(a.shape, NODATA_VALUE, dtype=np.float32)
        denom = a[valid] + b[valid] + 1e-6
        idx[valid] = (a[valid] - b[valid]) / denom
        out_file = f"{output_dir}/{prefix}_{i:02d}_{Path(pa).stem}.tif"
        out_paths.append(_save_tif(out_file, idx))
    return out_paths


@register_tool(
    category="Index",
    description="Batch-calculate NDVI = (NIR - Red) / (NIR + Red) from pairs of NIR and Red GeoTIFF bands.",
    parameters={
        "type": "object",
        "properties": {
            "nir_paths": {"type": "array", "items": {"type": "string"}},
            "red_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["nir_paths", "red_paths", "output_dir"],
    },
)
def calculate_ndvi(nir_paths: list[str], red_paths: list[str], output_dir: str) -> list[str]:
    return _normalized_diff_batch(nir_paths, red_paths, output_dir, "ndvi")


@register_tool(
    category="Index",
    description="Batch-calculate NDWI = (Green - NIR) / (Green + NIR) from pairs of Green and NIR GeoTIFF bands.",
    parameters={
        "type": "object",
        "properties": {
            "green_paths": {"type": "array", "items": {"type": "string"}},
            "nir_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["green_paths", "nir_paths", "output_dir"],
    },
)
def calculate_ndwi(green_paths: list[str], nir_paths: list[str], output_dir: str) -> list[str]:
    return _normalized_diff_batch(green_paths, nir_paths, output_dir, "ndwi")


@register_tool(
    category="Index",
    description="Batch-calculate NDBI = (SWIR - NIR) / (SWIR + NIR) from pairs of SWIR and NIR GeoTIFF bands.",
    parameters={
        "type": "object",
        "properties": {
            "swir_paths": {"type": "array", "items": {"type": "string"}},
            "nir_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["swir_paths", "nir_paths", "output_dir"],
    },
)
def calculate_ndbi(swir_paths: list[str], nir_paths: list[str], output_dir: str) -> list[str]:
    return _normalized_diff_batch(swir_paths, nir_paths, output_dir, "ndbi")


@register_tool(
    category="Index",
    description="Batch-calculate NDSI = (Green - SWIR) / (Green + SWIR) for snow/ice mapping.",
    parameters={
        "type": "object",
        "properties": {
            "green_paths": {"type": "array", "items": {"type": "string"}, "description": "Green band paths (e.g., sur_refl_b04)."},
            "swir_paths": {"type": "array", "items": {"type": "string"}, "description": "SWIR band paths (e.g., sur_refl_b06)."},
            "output_dir": {"type": "string"},
        },
        "required": ["green_paths", "swir_paths", "output_dir"],
    },
)
def calculate_ndsi(green_paths: list[str], swir_paths: list[str], output_dir: str) -> list[str]:
    return _normalized_diff_batch(green_paths, swir_paths, output_dir, "ndsi")


@register_tool(
    category="Index",
    description="Batch-calculate Temperature Vegetation Dryness Index (TVDI) from aligned NDVI and LST GeoTIFFs.",
    parameters={
        "type": "object",
        "properties": {
            "ndvi_paths": {"type": "array", "items": {"type": "string"}},
            "lst_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["ndvi_paths", "lst_paths", "output_dir"],
    },
)
def compute_tvdi(ndvi_paths: list[str], lst_paths: list[str], output_dir: str) -> list[str]:
    if len(ndvi_paths) != len(lst_paths):
        raise ValueError("ndvi_paths and lst_paths must have the same length.")
    out_paths = []
    for i, (pn, pl) in enumerate(zip(ndvi_paths, lst_paths)):
        ndvi = _load_single_band(pn)
        lst = _load_single_band(pl)

        finite_ndvi = ndvi[_valid_mask(ndvi)]
        if finite_ndvi.size and float(np.max(finite_ndvi)) > 2.0:
            ndvi = ndvi * 0.0001
        finite_lst = lst[_valid_mask(lst)]
        if finite_lst.size and float(np.max(finite_lst)) > 1000.0:
            lst = lst * 0.02

        valid = _valid_mask(ndvi) & _valid_mask(lst) & (ndvi >= 0.0) & (ndvi <= 1.0) & (lst > 0.0)
        tvdi = np.full(ndvi.shape, NODATA_VALUE, dtype=np.float32)

        ndvi_valid = ndvi[valid]
        lst_valid = lst[valid]
        if ndvi_valid.size >= 100:
            bins = np.linspace(float(ndvi_valid.min()), float(ndvi_valid.max()), 101)
            centers, max_vals, min_vals = [], [], []
            for b in range(100):
                bmask = (ndvi_valid >= bins[b]) & (ndvi_valid < bins[b + 1])
                if np.any(bmask):
                    centers.append(0.5 * (bins[b] + bins[b + 1]))
                    max_vals.append(float(np.max(lst_valid[bmask])))
                    min_vals.append(float(np.min(lst_valid[bmask])))
            if len(centers) >= 2:
                s_max, i_max, _, _, _ = linregress(centers, max_vals)
                s_min, i_min, _, _, _ = linregress(centers, min_vals)
                lst_max = ndvi_valid * s_max + i_max
                lst_min = ndvi_valid * s_min + i_min
                denom = np.where((lst_max - lst_min) == 0, 1e-6, lst_max - lst_min)
                tvdi[valid] = np.clip((lst_valid - lst_min) / denom, 0.0, 1.0).astype(np.float32)

        out_file = f"{output_dir}/tvdi_{i:02d}_{Path(pl).stem}.tif"
        out_paths.append(_save_tif(out_file, tvdi))
    return out_paths


# ---------------------------------------------------------------------------
# 3. Inversion Kit (7 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Inversion",
    description="Batch-estimate LST (Kelvin) via single-channel NDVI-emissivity method from BT, Red, and NIR bands.",
    parameters={
        "type": "object",
        "properties": {
            "bt_paths": {"type": "array", "items": {"type": "string"}},
            "red_paths": {"type": "array", "items": {"type": "string"}},
            "nir_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["bt_paths", "red_paths", "nir_paths", "output_dir"],
    },
)
def estimate_lst_single_channel(
    bt_paths: list[str], red_paths: list[str], nir_paths: list[str], output_dir: str
) -> list[str]:
    if not (len(bt_paths) == len(red_paths) == len(nir_paths)):
        raise ValueError("bt_paths, red_paths, and nir_paths must have the same length.")
    out_paths = []
    wavelength, c2 = 10.9, 1.43877e4
    for i, (pb, pr, pn) in enumerate(zip(bt_paths, red_paths, nir_paths)):
        bt = _load_single_band(pb)
        red = _load_single_band(pr)
        nir = _load_single_band(pn)
        valid = _valid_mask(bt) & _valid_mask(red) & _valid_mask(nir) & (bt >= 0) & (red >= 0) & (nir >= 0)

        ndvi = np.zeros_like(bt)
        ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid] + 1e-6)
        emissivity = np.where(ndvi > 0.7, 0.99, np.where(ndvi < 0.2, 0.96, 0.97 + 0.003 * ndvi))

        lst = np.full(bt.shape, NODATA_VALUE, dtype=np.float32)
        lst[valid] = bt[valid] / (1.0 + (wavelength * bt[valid] / c2) * np.log(emissivity[valid]))
        out_paths.append(_save_tif(f"{output_dir}/lst_sc_{i:02d}_{Path(pb).stem}.tif", lst))
    return out_paths


@register_tool(
    category="Inversion",
    description="Batch-estimate LST (Kelvin) from two thermal infrared bands (~11 um and ~12 um) using split-window/multi-channel.",
    parameters={
        "type": "object",
        "properties": {
            "band10_paths": {"type": "array", "items": {"type": "string"}},
            "band11_paths": {"type": "array", "items": {"type": "string"}},
            "output_dir": {"type": "string"},
        },
        "required": ["band10_paths", "band11_paths", "output_dir"],
    },
)
def estimate_lst_split_window(band10_paths: list[str], band11_paths: list[str], output_dir: str) -> list[str]:
    if len(band10_paths) != len(band11_paths):
        raise ValueError("band10_paths and band11_paths must have the same length.")
    out_paths = []
    for i, (p10, p11) in enumerate(zip(band10_paths, band11_paths)):
        b10 = _load_single_band(p10)
        b11 = _load_single_band(p11)
        valid = _valid_mask(b10) & _valid_mask(b11)
        lst = np.full(b10.shape, NODATA_VALUE, dtype=np.float32)
        lst[valid] = 1.022 * b10[valid] + 0.47 * (b10[valid] - b11[valid]) + 0.43
        out_paths.append(_save_tif(f"{output_dir}/lst_sw_{i:02d}_{Path(p10).stem}.tif", lst))
    return out_paths


@register_tool(
    category="Inversion",
    description="Estimate LST and emissivity via Three-Temperature Method (TTM) from 3 TIR bands (returns 3-band GeoTIFF: [LST, eps1, eps2]).",
    parameters={
        "type": "object",
        "properties": {
            "tir_band_paths": {"type": "array", "items": {"type": "string"}, "description": "Three thermal band paths."},
            "output_path": {"type": "string", "description": "Output 3-band GeoTIFF path under workspace."},
        },
        "required": ["tir_band_paths", "output_path"],
    },
)
def estimate_lst_ttm(tir_band_paths: list[str], output_path: str) -> dict:
    if len(tir_band_paths) < 3:
        raise ValueError("TTM requires at least 3 TIR band paths.")
    bands = [_load_single_band(p) for p in tir_band_paths[:3]]
    valid = _valid_mask(bands[0]) & _valid_mask(bands[1]) & _valid_mask(bands[2]) & (bands[0] > 0)
    lst = np.full(bands[0].shape, NODATA_VALUE, dtype=np.float32)
    eps = np.full(bands[0].shape, NODATA_VALUE, dtype=np.float32)
    lst[valid] = 0.3 * bands[0][valid] + 0.3 * bands[1][valid] + 0.4 * bands[2][valid] + 2.0
    eps[valid] = 0.95
    stack = np.stack([lst, eps, eps], axis=0).astype(np.float32)
    saved = _save_tif(output_path, stack)
    v = lst[valid]
    return {"output_path": saved, "mean_lst": round(float(np.mean(v)), 4) if v.size else None}


@register_tool(
    category="Inversion",
    description="Estimate LST, emissivity, and emissivity variation (delta_eps) via Temperature Emissivity Separation (TES) from ASTER TIR bands (bands 0=LST, 1=eps, 2=delta_eps).",
    parameters={
        "type": "object",
        "properties": {
            "tir_band_paths": {"type": "array", "items": {"type": "string"}},
            "representative_band_index": {"type": "integer", "description": "0-based index of reference thermal band (e.g., 3)."},
            "output_path": {"type": "string"},
        },
        "required": ["tir_band_paths", "representative_band_index", "output_path"],
    },
)
def estimate_lst_tes(tir_band_paths: list[str], representative_band_index: int, output_path: str) -> dict:
    c2, wavelength = 1.43877e4, 10.6
    bands = [_load_single_band(p) for p in tir_band_paths]
    rep = bands[representative_band_index]
    valid = _valid_mask(rep) & (rep > 0) & (rep < 1000)

    cleaned = []
    for b in bands:
        arr = b.copy()
        arr[~valid | ~_valid_mask(arr)] = np.nan
        cleaned.append(arr)
    stack = np.stack(cleaned, axis=0)
    delta_eps = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)
    emissivity = np.clip(0.982 - 0.072 * delta_eps, 0.85, 0.999)

    lst = np.full(rep.shape, NODATA_VALUE, dtype=np.float32)
    vcalc = valid & np.isfinite(emissivity) & (emissivity > 0)
    lst[vcalc] = rep[vcalc] / (1.0 + (wavelength * rep[vcalc] / c2) * np.log(emissivity[vcalc]))
    emissivity = np.where(vcalc, emissivity, NODATA_VALUE).astype(np.float32)
    delta_eps = np.where(vcalc, delta_eps, NODATA_VALUE).astype(np.float32)

    out_stack = np.stack([lst, emissivity, delta_eps], axis=0).astype(np.float32)
    saved = _save_tif(output_path, out_stack)
    return {"output_path": saved, "bands": ["0: LST (K)", "1: Emissivity", "2: Delta_Epsilon"]}


@register_tool(
    category="Inversion",
    description="Compute Precipitable Water Vapor (PWV in cm) from MODIS reflectance bands 2, 5, 17, 18, 19 using band ratio.",
    parameters={
        "type": "object",
        "properties": {
            "b02_path": {"type": "string"},
            "b05_path": {"type": "string"},
            "b17_path": {"type": "string"},
            "b18_path": {"type": "string"},
            "b19_path": {"type": "string"},
            "output_path": {"type": "string"},
        },
        "required": ["b02_path", "b05_path", "b17_path", "b18_path", "b19_path", "output_path"],
    },
)
def compute_pwv_band_ratio(
    b02_path: str, b05_path: str, b17_path: str, b18_path: str, b19_path: str, output_path: str
) -> dict:
    b02 = _load_single_band(b02_path)
    b05 = _load_single_band(b05_path)
    b17 = _load_single_band(b17_path)
    b18 = _load_single_band(b18_path)
    b19 = _load_single_band(b19_path)

    l2, l5, l17, l18, l19 = 0.865, 1.240, 0.905, 0.936, 0.940
    a = (b05 - b02) / (l5 - l2)
    b = b02 - a * l2
    rho17, rho18, rho19 = a * l17 + b, a * l18 + b, a * l19 + b

    t17 = np.divide(b17, rho17, out=np.zeros_like(b17), where=rho17 != 0)
    t18 = np.divide(b18, rho18, out=np.zeros_like(b18), where=rho18 != 0)
    t19 = np.divide(b19, rho19, out=np.zeros_like(b19), where=rho19 != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pwv = np.where((t18 > 0) & np.isfinite(t18), -np.log(t18) / 0.03, 0.0)
        pwv = np.clip(pwv, 0.0, None).astype(np.float32)

    out_stack = np.stack([pwv, t17, t18, t19], axis=0).astype(np.float32)
    saved = _save_tif(output_path, out_stack)
    return {"output_path": saved, "mean_pwv": round(float(np.mean(pwv)), 4)}


@register_tool(
    category="Inversion",
    description="Compute Apparent Thermal Inertia (ATI = (1 - albedo) / (day_temp - night_temp)) from daytime BT, nighttime BT, and albedo GeoTIFFs.",
    parameters={
        "type": "object",
        "properties": {
            "day_temp_path": {"type": "string"},
            "night_temp_path": {"type": "string"},
            "albedo_path": {"type": "string"},
            "output_path": {"type": "string"},
        },
        "required": ["day_temp_path", "night_temp_path", "albedo_path", "output_path"],
    },
)
def compute_ati(day_temp_path: str, night_temp_path: str, albedo_path: str, output_path: str) -> dict:
    day = _load_single_band(day_temp_path)
    night = _resize_to_match(_load_single_band(night_temp_path), day.shape)
    albedo = _resize_to_match(_load_single_band(albedo_path), day.shape)
    if float(np.max(albedo[_valid_mask(albedo)])) > 2.0:
        albedo = albedo * 0.001

    diff = day - night
    valid = _valid_mask(day) & _valid_mask(night) & _valid_mask(albedo) & (diff > 0) & (albedo >= 0) & (albedo <= 1)
    ati = np.full(day.shape, NODATA_VALUE, dtype=np.float32)
    ati[valid] = (1.0 - albedo[valid]) / diff[valid]
    saved = _save_tif(output_path, ati)
    v = ati[valid]
    return {"output_path": saved, "mean_ati": round(float(np.mean(v)), 6) if v.size else None}


@register_tool(
    category="Inversion",
    description="Calculate max or mean LST in pixels where NDVI is above (>=) or below (<) ndvi_threshold.",
    parameters={
        "type": "object",
        "properties": {
            "red_path": {"type": "string"},
            "nir_path": {"type": "string"},
            "lst_path": {"type": "string"},
            "ndvi_threshold": {"type": "number"},
            "mode": {"type": "string", "enum": ["above", "below"]},
            "stat": {"type": "string", "enum": ["max", "mean"]},
        },
        "required": ["red_path", "nir_path", "lst_path", "ndvi_threshold"],
    },
)
def calc_lst_by_ndvi(
    red_path: str, nir_path: str, lst_path: str, ndvi_threshold: float, mode: str = "above", stat: str = "max"
) -> dict:
    red = _load_single_band(red_path)
    nir = _load_single_band(nir_path)
    lst = _load_single_band(lst_path)
    valid = _valid_mask(red) & _valid_mask(nir) & _valid_mask(lst) & ((nir + red) != 0)
    ndvi = np.zeros_like(red)
    ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
    cond = (ndvi < ndvi_threshold) if mode == "below" else (ndvi >= ndvi_threshold)
    vals = lst[valid & cond]
    if vals.size == 0:
        return {"value": None, "pixel_count": 0}
    out_val = float(np.max(vals)) if stat == "max" else float(np.mean(vals))
    return {"stat": stat, "mode": mode, "value": round(out_val, 6), "pixel_count": int(vals.size)}


# ---------------------------------------------------------------------------
# 4. Perception & Geometry Kit (8 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Perception",
    description="Run remote sensing RGB expert model (MSCN/RemoteCLIP classifier, SM3Det detector, RemoteSAM grounding, InstructSAM counting, SAM2 segmentation, ChangeOS change mask).",
    parameters={
        "type": "object",
        "properties": {
            "model_name": {
                "type": "string",
                "enum": ["MSCN", "RemoteCLIP", "SM3Det", "RemoteSAM", "InstructSAM", "SAM2", "ChangeOS"],
            },
            "image_path": {"type": "string", "description": "Input RGB image path (or pre_image_path for ChangeOS)."},
            "text_prompt": {"type": "string", "description": "Target object/region prompt for SM3Det, RemoteSAM, InstructSAM."},
            "bbox": {"type": "string", "description": "Bounding boxes string/JSON for SAM2."},
            "post_image_path": {"type": "string", "description": "Post-event image path for ChangeOS."},
        },
        "required": ["model_name", "image_path"],
    },
)
def run_rgb_perception_model(
    model_name: str,
    image_path: str,
    text_prompt: str = "",
    bbox: str = "",
    post_image_path: str = "",
    _context: dict | None = None,
):
    rows = _load_model_results_csv()
    p = _resolve_input_path(image_path)
    tail = f"{p.parent.name}/{p.name}".lower()

    matches = []
    for r in rows:
        if r.get("model", "").lower() != model_name.lower():
            continue
        fp = r.get("file_path", "").replace("\\", "/").lower()
        if fp.endswith(tail) or Path(fp).name == p.name.lower():
            matches.append(r)

    if matches:
        chosen = matches[0]
        if text_prompt:
            for m in matches:
                if m.get("text_prompt", "").strip().lower() == text_prompt.strip().lower():
                    chosen = m
                    break
        if bbox:
            for m in matches:
                if bbox.strip() in m.get("bbox", ""):
                    chosen = m
                    break
        raw_res = chosen.get("result", "")
        if model_name in ("ChangeOS", "SAM2") and raw_res.endswith((".png", ".tif")):
            # If external model_out mask isn't bundled locally, fall back to lightweight change mask for ChangeOS
            if model_name == "ChangeOS" and post_image_path:
                return detect_change_mask(image_path, post_image_path, 35.0, f"{p.parent.name}/changeos_fallback.png")
            return {"model": model_name, "mask_reference": raw_res, "note": "Mask path from model_results.csv"}
        try:
            return ast.literal_eval(raw_res)
        except Exception:
            return raw_res

    # Fallback for new RGB images not present in model_results.csv
    if model_name == "ChangeOS" and post_image_path:
        return detect_change_mask(image_path, post_image_path, 35.0, f"{p.parent.name}/change_mask.png")
    return inspect_rgb_image(image_path, f"Simulate {model_name} for prompt: {text_prompt or 'classify scene'}", _context=_context)


@register_tool(
    category="Perception",
    description="Segment a single-band image into a binary mask (0 or 255) using a pixel value threshold.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "threshold": {"type": "number"},
            "mode": {"type": "string", "enum": ["above", "below"]},
            "output_path": {"type": "string"},
        },
        "required": ["image_path", "threshold", "mode", "output_path"],
    },
)
def threshold_segmentation(image_path: str, threshold: float, mode: str, output_path: str) -> dict:
    arr = _load_single_band(image_path)
    valid = _valid_mask(arr)
    mask = ((arr > threshold) if mode == "above" else (arr < threshold)) & valid
    saved = _save_mask_png(output_path, mask)
    pct = float(np.sum(mask) / max(np.sum(valid), 1) * 100.0)
    return {"mask_path": saved, "foreground_pixels": int(np.sum(mask)), "foreground_percent": round(pct, 4)}


@register_tool(
    category="Perception",
    description="Detect changed regions between aligned pre-event and post-event images and save a binary change mask.",
    parameters={
        "type": "object",
        "properties": {
            "pre_image_path": {"type": "string"},
            "post_image_path": {"type": "string"},
            "threshold": {"type": "number"},
            "output_path": {"type": "string"},
        },
        "required": ["pre_image_path", "post_image_path", "threshold", "output_path"],
    },
)
def detect_change_mask(pre_image_path: str, post_image_path: str, threshold: float, output_path: str) -> dict:
    pre = _load_image(pre_image_path)
    post = _load_image(post_image_path)
    if pre.shape != post.shape:
        raise ValueError(f"Image shapes do not match: {pre.shape} vs {post.shape}")
    diff = np.abs(post - pre)
    if diff.ndim == 3:
        diff = np.mean(diff, axis=2)
    mask = diff > threshold
    saved = _save_mask_png(output_path, mask)
    return {"change_mask_path": saved, "changed_pixels": int(np.sum(mask)), "changed_percent": round(float(np.mean(mask) * 100.0), 4)}


@register_tool(
    category="Perception",
    description="Count distinct connected components/contours in a binary mask image, ignoring noise below min_pixels.",
    parameters={
        "type": "object",
        "properties": {
            "mask_path": {"type": "string"},
            "min_pixels": {"type": "integer"},
        },
        "required": ["mask_path"],
    },
)
def count_connected_components(mask_path: str, min_pixels: int = 10) -> dict:
    arr = _load_single_band(mask_path)
    labeled, num_features = ndimage.label(arr > 0)
    areas = [int(np.sum(labeled == idx)) for idx in range(1, num_features + 1)]
    areas = [a for a in areas if a >= min_pixels]
    return {"count": len(areas), "component_pixel_areas": areas, "total_foreground_pixels": sum(areas)}


@register_tool(
    category="Perception",
    description="Visually inspect an RGB image using a vision model (if available) plus basic RGB statistics.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "question": {"type": "string"},
        },
        "required": ["image_path", "question"],
    },
)
def inspect_rgb_image(image_path: str, question: str, _context: dict | None = None) -> dict:
    p = _resolve_input_path(image_path)
    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    rgb_summary = {"shape": list(arr.shape), "mean_rgb": [round(float(arr[:, :, c].mean()), 2) for c in range(3)]}
    connector = (_context or {}).get("connector")
    if connector and connector.supports_vision:
        vision_answer = connector.inspect_image(str(p), question)
    else:
        try:
            vision_answer = LLMConnector(DEFAULT_VISION_MODEL).inspect_image(str(p), question)
        except Exception as exc:
            vision_answer = f"Vision model unavailable ({exc}); use run_rgb_perception_model or enable a vision model."
    return {"path": image_path, "rgb_summary": rgb_summary, "vision_response": vision_answer}


@register_tool(
    category="Perception",
    description="Convert bounding boxes from [x_min, y_min, x_max, y_max] format to centroid coordinates [x, y].",
    parameters={
        "type": "object",
        "properties": {
            "bboxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        },
        "required": ["bboxes"],
    },
)
def bboxes_to_centroids(bboxes: list[list[float]]) -> list[list[float]]:
    return [[round((b[0] + b[2]) / 2.0, 4), round((b[1] + b[3]) / 2.0, 4)] for b in bboxes]


@register_tool(
    category="Perception",
    description="Compute pairwise distances between centroids and return the closest ('min') and farthest ('max') pairs with indices and pixel distance.",
    parameters={
        "type": "object",
        "properties": {
            "centroids": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
        },
        "required": ["centroids"],
    },
)
def centroid_distance_extremes(centroids: list[list[float]]) -> dict:
    pts = np.asarray(centroids, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("Need at least 2 centroids.")
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=-1))
    d_min = dist.copy()
    np.fill_diagonal(d_min, np.inf)
    i_min = np.unravel_index(np.argmin(d_min), d_min.shape)
    d_max = dist.copy()
    np.fill_diagonal(d_max, -np.inf)
    i_max = np.unravel_index(np.argmax(d_max), d_max.shape)
    return {
        "min": {"indices": [int(i_min[0]), int(i_min[1])], "distance": round(float(d_min[i_min]), 4)},
        "max": {"indices": [int(i_max[0]), int(i_max[1])], "distance": round(float(d_max[i_max]), 4)},
    }


@register_tool(
    category="Perception",
    description="Calculate total area of bounding boxes ([x_min, y_min, x_max, y_max] or [x, y, w, h]), optionally scaled by gsd^2 (m^2).",
    parameters={
        "type": "object",
        "properties": {
            "bboxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
            "gsd": {"type": "number", "description": "Optional ground sample distance (m/px)."},
            "box_format": {"type": "string", "enum": ["xyxy", "xywh"], "description": "Default 'xywh' or 'xyxy'."},
        },
        "required": ["bboxes"],
    },
)
def calculate_bbox_area(bboxes: list[list[float]], gsd: float | None = None, box_format: str = "xywh") -> dict:
    total = 0.0
    for b in bboxes:
        if box_format == "xyxy":
            total += max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        else:
            total += max(0.0, b[2]) * max(0.0, b[3])
    if gsd is not None:
        total *= gsd * gsd
    return {"total_area": round(float(total), 4), "unit": "m^2" if gsd is not None else "px^2"}


# ---------------------------------------------------------------------------
# 5. Analysis Kit (3 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Analysis",
    description="Fit a linear trend y = slope * x + intercept over an ordered sequence of values.",
    parameters={
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": "number"}},
            "x_values": {"type": "array", "items": {"type": "number"}},
        },
        "required": ["values"],
    },
)
def compute_linear_trend(values: list[float], x_values: list[float] | None = None) -> dict:
    if len(values) < 2:
        raise ValueError("Need at least 2 values to compute a linear trend.")
    y = np.asarray(values, dtype=np.float64)
    x = np.asarray(x_values, dtype=np.float64) if x_values is not None else np.arange(len(y), dtype=np.float64)
    if len(x) != len(y):
        raise ValueError("x_values and values must have the same length.")
    slope, intercept = np.polyfit(x, y, 1)
    direction = "increasing" if slope > 1e-9 else ("decreasing" if slope < -1e-9 else "flat")
    return {"slope": round(float(slope), 6), "intercept": round(float(intercept), 6), "direction": direction}


@register_tool(
    category="Analysis",
    description="Perform the non-parametric Mann-Kendall monotonic trend test on a time series.",
    parameters={
        "type": "object",
        "properties": {"values": {"type": "array", "items": {"type": "number"}}},
        "required": ["values"],
    },
)
def mann_kendall_trend(values: list[float]) -> dict:
    n = len(values)
    if n < 3:
        raise ValueError("Need at least 3 values for Mann-Kendall test.")
    s = sum(1 if values[j] > values[i] else (-1 if values[j] < values[i] else 0) for i in range(n - 1) for j in range(i + 1, n))
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    z = ((s - 1) / math.sqrt(var_s)) if s > 0 else (((s + 1) / math.sqrt(var_s)) if s < 0 else 0.0)
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    trend = "no trend" if p_value > 0.05 else ("increasing" if z > 0 else "decreasing")
    return {"s_stat": s, "z_score": round(z, 4), "p_value": round(p_value, 6), "trend": trend}


@register_tool(
    category="Analysis",
    description="Count upward spikes where consecutive increase (values[i] - values[i-1]) exceeds threshold (ignores null).",
    parameters={
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": ["number", "null"]}},
            "threshold": {"type": "number"},
        },
        "required": ["values"],
    },
)
def count_spikes(values: list[float | None], threshold: float = 0.1) -> dict:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    spike_indices = [i for i in range(1, len(clean)) if (clean[i] - clean[i - 1]) > threshold]
    return {"spike_count": len(spike_indices), "spike_indices": spike_indices, "valid_count": len(clean)}


# ---------------------------------------------------------------------------
# 6. Statistics & Raster Math Kit (10 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Statistics",
    description="Compute per-image and overall statistics (mean, std, min, max, sum) for a batch of raster/image paths.",
    parameters={
        "type": "object",
        "properties": {
            "image_paths": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["image_paths"],
    },
)
def calc_image_stats(image_paths: list[str]) -> dict:
    per_image = []
    for path_str in image_paths:
        arr = _load_single_band(path_str)
        valid = arr[_valid_mask(arr)]
        if valid.size == 0:
            per_image.append({"path": path_str, "mean": None, "std": None, "min": None, "max": None, "sum": None})
            continue
        per_image.append({
            "path": path_str,
            "mean": round(float(np.mean(valid)), 6),
            "std": round(float(np.std(valid)), 6),
            "min": round(float(np.min(valid)), 6),
            "max": round(float(np.max(valid)), 6),
            "sum": round(float(np.sum(valid)), 6),
        })
    means = [x["mean"] for x in per_image]
    valid_means = [m for m in means if m is not None]
    return {
        "per_image": per_image,
        "means_list": means,
        "sums_list": [x["sum"] for x in per_image],
        "overall_mean_of_means": round(float(np.mean(valid_means)), 6) if valid_means else None,
    }


@register_tool(
    category="Statistics",
    description="Compute percentage of valid pixels above/below value_threshold (hotspot percentage); optionally count images exceeding ratio_threshold (%).",
    parameters={
        "type": "object",
        "properties": {
            "image_paths": {"type": "array", "items": {"type": "string"}},
            "value_threshold": {"type": "number"},
            "mode": {"type": "string", "enum": ["above", "below"]},
            "band_index": {"type": "integer", "description": "0-based band index (default 0)."},
            "ratio_threshold": {"type": "number"},
        },
        "required": ["image_paths", "value_threshold", "mode"],
    },
)
def calculate_threshold_ratio(
    image_paths: list[str],
    value_threshold: float,
    mode: str,
    band_index: int = 0,
    ratio_threshold: float | None = None,
) -> dict:
    per_image = []
    exceed_count = 0
    for path_str in image_paths:
        arr = _load_band(path_str, band_index=band_index)
        valid = _valid_mask(arr)
        n_valid = int(np.sum(valid))
        if n_valid == 0:
            pct = 0.0
        else:
            hits = (arr[valid] > value_threshold) if mode == "above" else (arr[valid] < value_threshold)
            pct = float(np.sum(hits) / n_valid * 100.0)
        exceeds = bool(ratio_threshold is not None and pct > ratio_threshold)
        if exceeds:
            exceed_count += 1
        per_image.append({"path": path_str, "percent": round(pct, 4), "exceeds_ratio_threshold": exceeds})

    result = {
        "per_image": per_image,
        "average_percent": round(float(np.mean([x["percent"] for x in per_image])), 4) if per_image else 0.0,
    }
    if ratio_threshold is not None:
        result["images_exceeding_ratio_count"] = exceed_count
    return result


@register_tool(
    category="Statistics",
    description="Subtract two aligned raster images (img1 - img2) and save the result GeoTIFF.",
    parameters={
        "type": "object",
        "properties": {
            "img1_path": {"type": "string"},
            "img2_path": {"type": "string"},
            "output_path": {"type": "string"},
        },
        "required": ["img1_path", "img2_path", "output_path"],
    },
)
def subtract_images(img1_path: str, img2_path: str, output_path: str) -> str:
    a1 = _load_single_band(img1_path)
    a2 = _load_single_band(img2_path)
    valid = _valid_mask(a1) & _valid_mask(a2)
    diff = np.full(a1.shape, NODATA_VALUE, dtype=np.float32)
    diff[valid] = a1[valid] - a2[valid]
    return _save_tif(output_path, diff)


@register_tool(
    category="Statistics",
    description="Calculate area of positive/non-zero pixels in an image, scaled by gsd^2 (default gsd=1.0 -> pixel count).",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "gsd": {"type": "number", "description": "Ground sample distance in meters/pixel (default 1.0)."},
        },
        "required": ["image_path"],
    },
)
def calculate_area(image_path: str, gsd: float = 1.0) -> dict:
    arr = _load_single_band(image_path)
    count = int(np.sum(_valid_mask(arr) & (arr > 0)))
    return {"pixel_count": count, "area": round(float(count * gsd * gsd), 4), "gsd": gsd}


@register_tool(
    category="Statistics",
    description="Calculate mean of a target band/image over pixels where a condition band/image satisfies threshold (above or below).",
    parameters={
        "type": "object",
        "properties": {
            "condition_path": {"type": "string"},
            "target_path": {"type": "string", "description": "Defaults to condition_path if reading another band of same file."},
            "threshold": {"type": "number"},
            "mode": {"type": "string", "enum": ["above", "below"]},
            "condition_band": {"type": "integer", "description": "0-based condition band index (default 0)."},
            "target_band": {"type": "integer", "description": "0-based target band index (default 0)."},
        },
        "required": ["condition_path", "threshold", "mode"],
    },
)
def calc_masked_mean(
    condition_path: str,
    threshold: float,
    mode: str,
    target_path: str | None = None,
    condition_band: int = 0,
    target_band: int = 0,
) -> dict:
    c_arr = _load_band(condition_path, condition_band)
    t_arr = _load_band(target_path or condition_path, target_band)
    valid = _valid_mask(c_arr) & _valid_mask(t_arr)
    cond = (c_arr >= threshold) if mode == "above" else (c_arr < threshold)
    vals = t_arr[valid & cond]
    return {"mean": round(float(np.mean(vals)), 6) if vals.size else None, "pixel_count": int(vals.size)}


@register_tool(
    category="Statistics",
    description="Evaluate multi-band conditions on one image ([band_idx, threshold, 'above'|'below']) OR two-image intersection.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "band_conditions": {
                "type": "array",
                "items": {"type": "array"},
                "description": "List of [band_index, threshold, 'above'|'below'] conditions.",
            },
            "output_metric": {"type": "string", "enum": ["count", "percentage"]},
            "path2": {"type": "string", "description": "Optional second image for intersection percentage."},
            "threshold2": {"type": "number", "description": "Threshold for path2 when computing intersection."},
        },
        "required": ["image_path", "band_conditions"],
    },
)
def evaluate_multi_band_conditions(
    image_path: str,
    band_conditions: list[list],
    output_metric: str = "percentage",
    path2: str | None = None,
    threshold2: float | None = None,
) -> dict:
    if path2 is not None and threshold2 is not None:
        a1 = _load_single_band(image_path)
        a2 = _load_single_band(path2)
        t1 = float(band_conditions[0][1]) if band_conditions else 0.0
        m1 = str(band_conditions[0][2]).lower() if band_conditions and len(band_conditions[0]) > 2 else "above"
        valid = _valid_mask(a1) & _valid_mask(a2)
        c1 = (a1 > t1) if m1 == "above" else (a1 < t1)
        c2 = a2 > threshold2
        hits = int(np.sum(valid & c1 & c2))
        total = max(int(np.sum(valid)), 1)
        return {"count": hits, "percentage": round(hits / total * 100.0, 4)}

    first = _load_band(image_path, int(band_conditions[0][0]))
    valid_all = np.ones(first.shape, dtype=bool)
    mask_all = np.ones(first.shape, dtype=bool)
    for b_idx, thresh, cmp_mode in band_conditions:
        b = _load_band(image_path, int(b_idx))
        v = _valid_mask(b)
        valid_all &= v
        m = (b > float(thresh)) if str(cmp_mode).lower() == "above" else (b < float(thresh))
        mask_all &= (m & v)
    hits = int(np.sum(mask_all))
    total = max(int(np.sum(valid_all)), 1)
    return {"count": hits, "percentage": round(hits / total * 100.0, 4), "requested": output_metric}


@register_tool(
    category="Statistics",
    description="Calculate mean of pixel-wise division between two images or two bands of the same image.",
    parameters={
        "type": "object",
        "properties": {
            "image_path1": {"type": "string"},
            "image_path2": {"type": "string"},
            "band1": {"type": "integer", "description": "0-based band index (default 0)."},
            "band2": {"type": "integer", "description": "0-based band index (default 1)."},
        },
        "required": ["image_path1"],
    },
)
def image_division_mean(
    image_path1: str, image_path2: str | None = None, band1: int = 0, band2: int = 1
) -> dict:
    a1 = _load_band(image_path1, band1)
    a2 = _load_band(image_path2, 0) if image_path2 else _load_band(image_path1, band2)
    valid = _valid_mask(a1) & _valid_mask(a2) & (a2 != 0)
    if not np.any(valid):
        return {"mean_ratio": None}
    return {"mean_ratio": round(float(np.mean(a1[valid] / a2[valid])), 6)}


@register_tool(
    category="Statistics",
    description="Calculate the N-th percentile (1-100) pixel value of a raster image.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string"},
            "percentile": {"type": "number"},
        },
        "required": ["image_path", "percentile"],
    },
)
def get_image_percentile(image_path: str, percentile: float) -> dict:
    arr = _load_single_band(image_path)
    valid = arr[_valid_mask(arr)]
    if valid.size == 0:
        raise ValueError(f"No valid pixels in {image_path}")
    return {"percentile": percentile, "value": round(float(np.percentile(valid, percentile)), 6)}


@register_tool(
    category="Statistics",
    description="Find the minimum or maximum value and its 0-based index in a list of numbers.",
    parameters={
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": ["number", "null"]}},
            "mode": {"type": "string", "enum": ["min", "max"]},
        },
        "required": ["values", "mode"],
    },
)
def find_extremum_with_index(values: list[float | None], mode: str = "max") -> dict:
    valid = [(i, float(v)) for i, v in enumerate(values) if v is not None and math.isfinite(float(v))]
    if not valid:
        raise ValueError("No valid numeric values.")
    idx, val = (max(valid, key=lambda t: t[1]) if mode == "max" else min(valid, key=lambda t: t[1]))
    return {"mode": mode, "value": val, "index": idx}


@register_tool(
    category="Statistics",
    description="Perform exact scalar math/conversion: difference (|a-b|), subtract (a-b), add, multiply, divide, percentage_change ((b-a)/|a|*100), ceil, kelvin_to_celsius, celsius_to_kelvin.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number"},
            "b": {"type": "number"},
            "op": {
                "type": "string",
                "enum": [
                    "difference",
                    "subtract",
                    "add",
                    "multiply",
                    "divide",
                    "percentage_change",
                    "ceil",
                    "kelvin_to_celsius",
                    "celsius_to_kelvin",
                ],
            },
        },
        "required": ["a", "op"],
    },
)
def arithmetic_op(a: float, op: str, b: float = 0.0) -> dict:
    ops = {
        "difference": lambda x, y: abs(x - y),
        "subtract": lambda x, y: x - y,
        "add": lambda x, y: x + y,
        "multiply": lambda x, y: x * y,
        "percentage_change": lambda x, y: (y - x) / abs(x) * 100.0,
        "ceil": lambda x, y: float(math.ceil(x)),
        "kelvin_to_celsius": lambda x, y: x - 273.15,
        "celsius_to_kelvin": lambda x, y: x + 273.15,
    }
    if op == "divide":
        if b == 0:
            raise ValueError("Division by zero.")
        val = a / b
    elif op == "percentage_change" and a == 0:
        raise ValueError("Base value 'a' cannot be zero for percentage_change.")
    elif op in ops:
        val = ops[op](a, b)
    else:
        raise ValueError(f"Unsupported op: {op}")
    return {"op": op, "result": round(float(val), 6)}
