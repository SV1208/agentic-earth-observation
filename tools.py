"""Standardized, lightweight Earth Observation toolkit (18 tools across 5 EO kits).

Designed for local execution on 6GB VRAM / 16GB RAM:
- Spectral, Product, Analysis, and Statistics tools run purely on CPU (NumPy/SciPy/TiffFile/PIL).
- Perception tools are lightweight CPU operations plus optional VLM inspection via LLMConnector.
- To add or modify a tool, write a normal Python function and decorate it with @register_tool.
"""

import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage

from config import BASE_DIR, DEFAULT_VISION_MODEL, WORKSPACE_DIR
from llm_connector import LLMConnector

TOOL_REGISTRY: dict[str, dict] = {}
NODATA_VALUE = -9999.0
IMAGE_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg"}
_ACTIVE_IMAGES_DIR: str | None = None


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


def execute_tool(name: str, arguments: dict, context: dict | None = None) -> dict:
    """Execute a registered tool and classify errors for trajectory analysis."""
    global _ACTIVE_IMAGES_DIR
    _ACTIVE_IMAGES_DIR = (context or {}).get("images_dir")
    t0 = time.perf_counter()
    if name not in TOOL_REGISTRY:
        return {
            "ok": False,
            "error_type": "tool_hallucination",
            "output": f"Error: Tool '{name}' does not exist. Available tools: {list(TOOL_REGISTRY.keys())}",
            "latency": round(time.perf_counter() - t0, 4),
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
        }

    missing = [r for r in required if r not in arguments]
    unknown = [k for k in arguments if k not in allowed]
    if missing or unknown:
        return {
            "ok": False,
            "error_type": "invalid_parameters",
            "output": f"Error: Invalid parameters. Missing={missing}, Unknown={unknown}. Expected={list(allowed)}",
            "latency": round(time.perf_counter() - t0, 4),
        }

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
        }
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "error_type": "file_hallucination",
            "output": f"FileNotFoundError: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
        }
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "error_type": "invalid_parameters",
            "output": f"ParameterError: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
        }
    except Exception as exc:
        return {
            "ok": False,
            "error_type": "execution_error",
            "output": f"ExecutionError: {type(exc).__name__}: {exc}",
            "latency": round(time.perf_counter() - t0, 4),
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
        arr = tifffile.imread(str(p)).astype(np.float32)
    else:
        arr = np.asarray(Image.open(p), dtype=np.float32)
    return arr


def _load_single_band(path_str: str) -> np.ndarray:
    arr = _load_image(path_str)
    if arr.ndim == 3:
        # Handle (H, W, C) or (C, H, W) gracefully by taking the first band.
        return arr[:, :, 0] if arr.shape[2] <= 12 else arr[0, :, :]
    return arr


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
    files = sorted(
        f.relative_to(BASE_DIR).as_posix() if f.is_relative_to(BASE_DIR) else f.as_posix()
        for f in p.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTS
    )
    return files


@register_tool(
    category="Selection",
    description="Inspect shape, value range, mean, and inferred modality/band info for candidate images to decide which ones are relevant.",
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
        elif any(k in name_l for k in ("bt10", "bt11", "b4", "b5", "b3", "b6", "red", "nir", "green", "swir")):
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
# 2. Index Kit (4 tools)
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
        stem = Path(pa).stem
        out_file = f"{output_dir}/{prefix}_{i:02d}_{stem}.tif"
        out_paths.append(_save_tif(out_file, idx))
    return out_paths


@register_tool(
    category="Index",
    description="Batch-calculate NDVI = (NIR - Red) / (NIR + Red) from pairs of NIR and Red GeoTIFF bands.",
    parameters={
        "type": "object",
        "properties": {
            "nir_paths": {"type": "array", "items": {"type": "string"}, "description": "NIR band paths."},
            "red_paths": {"type": "array", "items": {"type": "string"}, "description": "Red band paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save NDVI GeoTIFFs."},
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
            "green_paths": {"type": "array", "items": {"type": "string"}, "description": "Green band paths."},
            "nir_paths": {"type": "array", "items": {"type": "string"}, "description": "NIR band paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save NDWI GeoTIFFs."},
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
            "swir_paths": {"type": "array", "items": {"type": "string"}, "description": "SWIR band paths."},
            "nir_paths": {"type": "array", "items": {"type": "string"}, "description": "NIR band paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save NDBI GeoTIFFs."},
        },
        "required": ["swir_paths", "nir_paths", "output_dir"],
    },
)
def calculate_ndbi(swir_paths: list[str], nir_paths: list[str], output_dir: str) -> list[str]:
    return _normalized_diff_batch(swir_paths, nir_paths, output_dir, "ndbi")


@register_tool(
    category="Index",
    description="Batch-calculate Temperature Vegetation Dryness Index (TVDI) from aligned NDVI and LST GeoTIFFs using trapezoidal linear regression.",
    parameters={
        "type": "object",
        "properties": {
            "ndvi_paths": {"type": "array", "items": {"type": "string"}, "description": "NDVI raster paths."},
            "lst_paths": {"type": "array", "items": {"type": "string"}, "description": "LST raster paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save TVDI GeoTIFFs."},
        },
        "required": ["ndvi_paths", "lst_paths", "output_dir"],
    },
)
def compute_tvdi(ndvi_paths: list[str], lst_paths: list[str], output_dir: str) -> list[str]:
    from scipy.stats import linregress

    if len(ndvi_paths) != len(lst_paths):
        raise ValueError("ndvi_paths and lst_paths must have the same length.")
    out_paths = []
    for i, (pn, pl) in enumerate(zip(ndvi_paths, lst_paths)):
        ndvi = _load_single_band(pn)
        lst = _load_single_band(pl)

        # Auto-scale MODIS integer products (NDVI * 0.0001, LST * 0.02) when unscaled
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
# 3. Inversion Kit (2 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Inversion",
    description="Batch-estimate Land Surface Temperature (LST in Kelvin) using the single-channel NDVI-emissivity method from thermal BT, Red, and NIR bands.",
    parameters={
        "type": "object",
        "properties": {
            "bt_paths": {"type": "array", "items": {"type": "string"}, "description": "Thermal brightness temperature paths (Kelvin)."},
            "red_paths": {"type": "array", "items": {"type": "string"}, "description": "Red band paths."},
            "nir_paths": {"type": "array", "items": {"type": "string"}, "description": "NIR band paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save LST GeoTIFFs."},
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
    wavelength = 10.9
    c2 = 1.43877e4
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
        out_file = f"{output_dir}/lst_sc_{i:02d}_{Path(pb).stem}.tif"
        out_paths.append(_save_tif(out_file, lst))
    return out_paths


@register_tool(
    category="Inversion",
    description="Batch-estimate Land Surface Temperature (LST in Kelvin) from two thermal infrared bands using the split-window/multi-channel algorithm.",
    parameters={
        "type": "object",
        "properties": {
            "band10_paths": {"type": "array", "items": {"type": "string"}, "description": "Thermal band ~11 um paths."},
            "band11_paths": {"type": "array", "items": {"type": "string"}, "description": "Thermal band ~12 um paths."},
            "output_dir": {"type": "string", "description": "Subfolder under workspace to save LST GeoTIFFs."},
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
        out_file = f"{output_dir}/lst_sw_{i:02d}_{Path(p10).stem}.tif"
        out_paths.append(_save_tif(out_file, lst))
    return out_paths


# ---------------------------------------------------------------------------
# 4. Perception Kit (4 tools - CPU + optional VLM)
# ---------------------------------------------------------------------------

@register_tool(
    category="Perception",
    description="Segment a single-band image into a binary mask (0 or 255) using a pixel value threshold.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string", "description": "Input image or raster path."},
            "threshold": {"type": "number", "description": "Threshold value."},
            "mode": {"type": "string", "enum": ["above", "below"], "description": "Keep pixels 'above' or 'below' threshold."},
            "output_path": {"type": "string", "description": "Output PNG path under workspace."},
        },
        "required": ["image_path", "threshold", "mode", "output_path"],
    },
)
def threshold_segmentation(image_path: str, threshold: float, mode: str, output_path: str) -> dict:
    arr = _load_single_band(image_path)
    valid = _valid_mask(arr)
    mask = (arr > threshold) if mode == "above" else (arr < threshold)
    mask = mask & valid
    saved = _save_mask_png(output_path, mask)
    pct = float(np.sum(mask) / max(np.sum(valid), 1) * 100.0)
    return {"mask_path": saved, "foreground_pixels": int(np.sum(mask)), "foreground_percent": round(pct, 4)}


@register_tool(
    category="Perception",
    description="Detect changed regions between aligned pre-event and post-event images and save a binary change mask.",
    parameters={
        "type": "object",
        "properties": {
            "pre_image_path": {"type": "string", "description": "Pre-event image path."},
            "post_image_path": {"type": "string", "description": "Post-event image path."},
            "threshold": {"type": "number", "description": "Absolute difference threshold (e.g., 30 for 0-255 RGB)."},
            "output_path": {"type": "string", "description": "Output binary mask PNG path under workspace."},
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
    pct = float(np.mean(mask) * 100.0)
    return {"change_mask_path": saved, "changed_pixels": int(np.sum(mask)), "changed_percent": round(pct, 4)}


@register_tool(
    category="Perception",
    description="Count distinct connected components (objects/regions) in a binary mask image, ignoring tiny noise below min_pixels.",
    parameters={
        "type": "object",
        "properties": {
            "mask_path": {"type": "string", "description": "Binary mask image path."},
            "min_pixels": {"type": "integer", "description": "Minimum component size in pixels (default 10)."},
        },
        "required": ["mask_path"],
    },
)
def count_connected_components(mask_path: str, min_pixels: int = 10) -> dict:
    arr = _load_single_band(mask_path)
    binary = arr > 0
    labeled, num_features = ndimage.label(binary)
    areas = []
    for idx in range(1, num_features + 1):
        area = int(np.sum(labeled == idx))
        if area >= min_pixels:
            areas.append(area)
    return {"count": len(areas), "component_pixel_areas": areas, "total_foreground_pixels": sum(areas)}


@register_tool(
    category="Perception",
    description="Visually inspect an RGB image using a vision model (if available) plus basic RGB statistics.",
    parameters={
        "type": "object",
        "properties": {
            "image_path": {"type": "string", "description": "Path to RGB image (.png/.jpg)."},
            "question": {"type": "string", "description": "Visual question about the image content."},
        },
        "required": ["image_path", "question"],
    },
)
def inspect_rgb_image(image_path: str, question: str, _context: dict | None = None) -> dict:
    p = _resolve_input_path(image_path)
    arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
    rgb_summary = {
        "shape": list(arr.shape),
        "mean_rgb": [round(float(arr[:, :, c].mean()), 2) for c in range(3)],
    }
    connector = (_context or {}).get("connector")
    if connector and connector.supports_vision:
        vision_answer = connector.inspect_image(str(p), question)
    else:
        try:
            fallback = LLMConnector(DEFAULT_VISION_MODEL)
            vision_answer = fallback.inspect_image(str(p), question)
        except Exception as exc:
            vision_answer = f"Vision model unavailable ({exc}); use numerical/mask tools or enable a vision model."
    return {"path": image_path, "rgb_summary": rgb_summary, "vision_response": vision_answer}


# ---------------------------------------------------------------------------
# 5. Analysis Kit (3 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Analysis",
    description="Fit a linear trend y = slope * x + intercept over an ordered sequence of values.",
    parameters={
        "type": "object",
        "properties": {
            "values": {"type": "array", "items": {"type": "number"}, "description": "Ordered numeric time series."},
            "x_values": {"type": "array", "items": {"type": "number"}, "description": "Optional x-axis values (e.g., years)."},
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
        "properties": {
            "values": {"type": "array", "items": {"type": "number"}, "description": "Ordered numeric time series."}
        },
        "required": ["values"],
    },
)
def mann_kendall_trend(values: list[float]) -> dict:
    n = len(values)
    if n < 3:
        raise ValueError("Need at least 3 values for Mann-Kendall test.")
    s = 0
    for i in range(n - 1):
        for j in range(i + 1, n):
            diff = values[j] - values[i]
            s += 1 if diff > 0 else (-1 if diff < 0 else 0)
    var_s = n * (n - 1) * (2 * n + 5) / 18.0
    if s > 0:
        z = (s - 1) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / math.sqrt(var_s)
    else:
        z = 0.0
    p_value = math.erfc(abs(z) / math.sqrt(2.0))
    trend = "no trend" if p_value > 0.05 else ("increasing" if z > 0 else "decreasing")
    return {"s_stat": s, "z_score": round(z, 4), "p_value": round(p_value, 6), "trend": trend}


@register_tool(
    category="Analysis",
    description="Count upward spikes where consecutive increase (values[i] - values[i-1]) exceeds threshold (ignores None/NaN).",
    parameters={
        "type": "object",
        "properties": {
            "values": {
                "type": "array",
                "items": {"type": ["number", "null"]},
                "description": "Ordered numeric sequence (may include null).",
            },
            "threshold": {"type": "number", "description": "Minimum positive jump to count as a spike (default 0.1)."},
        },
        "required": ["values"],
    },
)
def count_spikes(values: list[float | None], threshold: float = 0.1) -> dict:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    spike_indices = [i for i in range(1, len(clean)) if (clean[i] - clean[i - 1]) > threshold]
    return {"spike_count": len(spike_indices), "spike_indices": spike_indices, "valid_count": len(clean)}


# ---------------------------------------------------------------------------
# 6. Statistics Kit (3 tools)
# ---------------------------------------------------------------------------

@register_tool(
    category="Statistics",
    description="Compute per-image and overall statistics (mean, std, min, max, sum) for a batch of raster/image paths.",
    parameters={
        "type": "object",
        "properties": {
            "image_paths": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Ordered list of image paths.",
            }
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
    sums = [x["sum"] for x in per_image]
    return {
        "per_image": per_image,
        "means_list": means,
        "sums_list": sums,
        "overall_mean_of_means": round(float(np.mean(valid_means)), 6) if valid_means else None,
    }


@register_tool(
    category="Statistics",
    description="For each image, compute the percentage of valid pixels above or below value_threshold; optionally count how many images exceed ratio_threshold (%).",
    parameters={
        "type": "object",
        "properties": {
            "image_paths": {"type": "array", "items": {"type": "string"}, "description": "List of image paths."},
            "value_threshold": {"type": "number", "description": "Pixel value threshold."},
            "mode": {"type": "string", "enum": ["above", "below"], "description": "Check pixels 'above' or 'below' value_threshold."},
            "ratio_threshold": {"type": "number", "description": "Optional area percentage (0-100) threshold to count exceeding images."},
        },
        "required": ["image_paths", "value_threshold", "mode"],
    },
)
def calculate_threshold_ratio(
    image_paths: list[str], value_threshold: float, mode: str, ratio_threshold: float | None = None
) -> dict:
    per_image = []
    exceed_count = 0
    for path_str in image_paths:
        arr = _load_single_band(path_str)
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
    description="Perform exact arithmetic or unit conversion: difference (|a-b|), subtract (a-b), add, multiply, divide, percentage_change ((b-a)/|a|*100), kelvin_to_celsius, celsius_to_kelvin.",
    parameters={
        "type": "object",
        "properties": {
            "a": {"type": "number", "description": "First number (or temperature to convert)."},
            "b": {"type": "number", "description": "Second number (optional for temperature conversion)."},
            "op": {
                "type": "string",
                "enum": [
                    "difference",
                    "subtract",
                    "add",
                    "multiply",
                    "divide",
                    "percentage_change",
                    "kelvin_to_celsius",
                    "celsius_to_kelvin",
                ],
            },
        },
        "required": ["a", "op"],
    },
)
def arithmetic_op(a: float, op: str, b: float = 0.0) -> dict:
    if op == "difference":
        val = abs(a - b)
    elif op == "subtract":
        val = a - b
    elif op == "add":
        val = a + b
    elif op == "multiply":
        val = a * b
    elif op == "divide":
        if b == 0:
            raise ValueError("Division by zero.")
        val = a / b
    elif op == "percentage_change":
        if a == 0:
            raise ValueError("Base value 'a' cannot be zero for percentage_change.")
        val = (b - a) / abs(a) * 100.0
    elif op == "kelvin_to_celsius":
        val = a - 273.15
    elif op == "celsius_to_kelvin":
        val = a + 273.15
    else:
        raise ValueError(f"Unsupported op: {op}")
    return {"op": op, "result": round(float(val), 6)}
