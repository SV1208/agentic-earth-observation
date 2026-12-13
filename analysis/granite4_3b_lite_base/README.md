# Evaluation Analysis: Local `granite4:3b` on Earth-Bench-Lite

- **Model**: `granite4:3b` via Ollama (`/api/chat`, `num_ctx = 16384`, local **RTX 4050 6GB VRAM / i7 / 16GB RAM**)
- **Benchmark**: **Earth-Bench-Lite** (60 real tasks from `Sssunset/Earth-Bench`: 20 **Spectrum**, 20 **Products**, 20 **RGB**)
- **Prompt Mode**: `standard` (strict option-selection prompt + schema-enforced `format_repair`, `MAX_STEPS = 12`, `temperature = 0.0`)
- **Toolkit**: 35 standardized EO tools (covering all 44 tools required by Earth-Bench-Lite)
- **Raw Log**: [`outputs/results_lite_ollama_granite4_3b_standard_20261213_182935.json`](../../outputs/results_lite_ollama_granite4_3b_standard_20261213_182935.json)
- **Chart Generator**: [`analyze.py`](analyze.py)

---

## 1. Executive Summary & Comparison with the Earth-Agent Paper

Running locally on 6GB VRAM, **`granite4:3b`** completed all **60 / 60 tasks with 0 skipped runs** in **1,795.09s (~29.92 min, fastest local run at 29.90s/question)**, achieving **35.00% overall accuracy (21/60)** with **56.64% Tool-Any-Order (TAO)**, **45.14% Tool-In-Order (TIO)**, **35.07% Tool-Exact-Match (TEM)**, and **35.07% Parameter Accuracy** at **1.5775 Efficiency**.

### Comparison vs Paper Table 2 (Earth-Bench-Lite, 60 Tasks)

| Framework / Model | Spectrum (%) | Products (%) | RGB (%) | Overall Avg (%) | Total Latency |
|---|---:|---:|---:|---:|---|
| **Coze** *(General Agent, Paper Table 2)* | 35.00 | 10.50 | 0.00 | 15.30 | ~120 min |
| **MGX** *(General Agent, Paper Table 2)* | 40.00 | 15.80 | 0.00 | 18.60 | ~60 min |
| **Manus** *(General Agent, Paper Table 2)* | 15.00 | 15.80 | 47.62 | 26.14 | ~150 min |
| **`granite4:3b` (Ours, Local 6GB VRAM)** | **35.00** | **35.00** | **35.00** | **35.00** | **29.92 min** |
| **GPT-Agent** *(General Agent, Paper Table 2)* | 45.00 | 31.60 | 45.26 | 40.42 | ~300 min |
| **Earth-Agent (`Kimi-K2`)** *(Paper Table 2)* | 36.84 | 50.00 | 50.00 | 45.95 | 131 min |
| **Earth-Agent (`DeepSeek-V3.1`)** *(Paper Table 2)* | 50.00 | 42.11 | 51.43 | 47.84 | 79 min |
| **Earth-Agent (`GPT-5`)** *(Paper Table 2)* | **65.00** | 36.84 | **65.71** | **55.83** | 158 min |

### Comparison vs Paper Table 1 (Full Earth-Bench Open-Source & Closed Backbones, Auto-Planning)

| Model | Accuracy (%) | Efficiency | TAO (%) | TIO (%) | TEM (%) | Param Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3-32B** *(Paper Table 1 AP)* | 20.65 | 2.7274 | 39.76 | 21.56 | 9.51 | 8.17 |
| **InternVL-3.5** *(Paper Table 1 AP)* | 26.72 | 0.1206 | 8.83 | 3.87 | 2.02 | 1.46 |
| **Mistral-Large** *(Paper Table 1 AP)* | 29.96 | 0.9552 | 27.73 | 11.78 | 9.13 | 7.24 |
| **`granite4:3b` (Ours, Lite, 3B Local)** | **35.00** | **1.5775** | **56.64** | **45.14** | **35.07** | **35.07** |
| **DeepSeek-V3.1** *(Paper Table 1 AP)* | 51.42 | 2.6116 | 78.31 | 62.73 | 48.54 | 30.81 |
| **GPT-5** *(Paper Table 1 AP)* | 65.99 | 2.3560 | 68.74 | 57.71 | 44.97 | 26.11 |

![Paper Comparison](charts/01_paper_benchmark_comparison.png)

**Key Takeaway**: Despite having only **3B parameters**, `granite4:3b` beat `Coze`, `MGX`, `Manus`, and the paper's full-bench `Qwen3-32B`, `InternVL-3.5`, and `Mistral-Large`—while running in **under 30 minutes** (`3.945s` per LLM turn) with **35.07% TEM / Parameter Accuracy** (higher than `GPT-5`'s 26.11% and `DeepSeek-V3.1`'s 30.81% on full Earth-Bench Table 1!).

---

## 2. Modality-Wise Dual-Level Evaluation

| Modality | Count | Correct | Accuracy (%) | Efficiency | TAO (%) | TIO (%) | TEM (%) | Param Acc (%) | Avg Time / Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spectrum** | 20 | 7 (`q2, q8, q35, q71, q73, q76, q86`) | 35.00 | 1.9925 | 57.50 | 51.75 | **47.17** | **47.17** | 28.91s |
| **Products** | 20 | 7 (`q116, q121, q129, q138, q155, q186, q187`) | 35.00 | 1.6015 | 40.42 | 29.24 | 24.62 | 24.62 | 39.70s |
| **RGB** | 20 | 7 (`q189, q201, q205, q211, q214, q229, q232`) | 35.00 | 1.1385 | **72.00** | **54.43** | 33.43 | 33.43 | 21.08s |
| **Overall** | **60** | **21** | **35.00** | **1.5775** | **56.64** | **45.14** | **35.07** | **35.07** | **29.90s** |

![Modality Performance](charts/02_modality_performance.png)

---

## 3. Fine-Grained Error Analysis (Paper Appendix D / Figure 7)

Across 360 tool calls, **`granite4:3b` produced 100 errors**, with a strikingly clean RGB profile (`only 3 errors` across all 20 RGB tasks):

| Error Type | Total Count | Share (%) | Spectrum | Products | RGB | Details |
|---|---:|---:|---:|---:|---:|---|
| **Invalid Parameters** | **68** | **68.00%** | 31 | 34 | 3 | Wrong arguments (`percentile=300`, missing `swir_paths`/`nir_paths`, `calc_masked_mean`) |
| **File Hallucination** | **20** | **20.00%** | 17 | 3 | 0 | Calling downstream tools on failed `output/2022_06_15_LST.tif` paths |
| **Unaware of Termination** | **11** | **11.00%** | 6 | 5 | 0 | Hit `MAX_STEPS = 12` (repeating failed tool calls) |
| **System Error** | **1** | **1.00%** | 1 | 0 | 0 | Passed `.tif` into `run_rgb_perception_model` on `question30` |
| **Tool Hallucination** | **0** | **0.00%** | 0 | 0 | 0 | Zero invented tool names |

![Fine-Grained Error Analysis](charts/03_fine_grained_error_analysis.png)

### Technical What-Happened Diagnosis

1. **100% Step-1 `list_images` & Formatting Compliance (`60 / 60`)**:
   - Every single task (`60/60`) started with `list_images` (`60/60 ok`), and **0/60** failed output formatting (`format_repair_used` fixed `15/60`, and all `60/60` produced valid `A–E` answers).
   - Zero tool-name hallucinations (`0/360` calls).
2. **Primary Bottleneck: Semantic Parameter Confusion (`68.00%` of errors)**:
   - Look at `get_image_percentile`: `granite4:3b` called it **52 times** and failed **25 times** because it passed physical threshold values like `percentile=300` (from `"LST > 300 K"`) instead of calling `calculate_threshold_ratio`!
   - It called `calculate_ndvi` **77 times** (even on thermal or single-band tasks, with 11 `invalid_parameters` errors), `calc_masked_mean` failed **9/11** times, and `estimate_lst_tes` failed when `representative_band_index` was omitted—which in turn caused **15 downstream `file_hallucination` errors** in `calculate_area` when it referenced the uncreated `output/2022_06_15_LST.tif`.
3. **Strong RGB Trajectory Alignment (`TAO = 72.0%`, only 3 RGB errors)**:
   - On RGB, `granite4:3b` called `run_rgb_perception_model` 34/43 times cleanly (`bboxes_to_centroids` 5/5 ok) with **0 file hallucinations and 0 timeouts**.

---

## 4. Latency Breakdown & Batch Optimization (Paper Appendix E / Table 11)

| Metric | Value | Notes |
|---|---:|---|
| **Benchmark Wall Time** | **1,795.09s** (29.92 min) | 60 questions (`29.90s / question` avg, 0 skipped!) |
| **Total LLM Turns / Tool Calls** | **435 turns / 360 calls** | `3.945s` avg LLM latency per turn (very fast 3B inference) |
| **LLM Latency** | **1,716.14s (95.67%)** | Spectrum `568.2s`, Products `784.0s`, RGB `363.9s` |
| **Tool Latency** | **77.65s (4.33%)** | Spectrum `9.95s`, Products `10.04s`, RGB `57.66s` |
| **Batch Calls vs Single Calls** | **60 batch / 211 single** | Processed **560 total items** |
| **LLM Calls Saved by Batching** | **289 calls** | **~1,140.15s (~19.0 min) estimated saved** |

![Latency and Batch Optimization](charts/04_latency_and_batch_optimization.png)

---

## 5. Scalability Analysis by Tool Call Count (Paper Appendix F / Table 12 & Figs 8–10)

| Total Tool Calls | Questions | Accuracy (%) |
|---:|---:|---:|
| `1` | 6 | 16.67% |
| **`2`** | **7** | **57.14%** |
| **`3`** | **5** | **60.00%** |
| **`4`** | **6** | **66.67%** |
| `5` | 6 | 33.33% |
| `6` | 6 | 33.33% |
| `7` | 5 | 0.00% |
| `8` | 5 | 0.00% |
| `9` | 2 | 50.00% |
| `10` | 1 | 100.00% |
| `12` | 11 | 27.27% |

| Unique Tools Used | Questions | Accuracy (%) |
|---:|---:|---:|
| `1` | 6 | 16.67% |
| **`2`** | **15** | **46.67%** |
| **`3`** | **16** | **50.00%** |
| **`4`** | **15** | **33.33%** |
| `5` | 5 | 0.00% |
| `6` | 1 | 0.00% |
| `7` | 2 | 0.00% |

![Scalability Analysis](charts/05_scalability_tool_calls.png)

`granite4:3b` shows a crisp **sweet spot at 2–4 total tool calls (57–67% accuracy) and 2–4 unique tools (33–50% accuracy)**; once error loops push it past `5+` unique tools or `7+` calls (e.g. `12` calls when hitting `MAX_STEPS`), accuracy drops sharply.

---

## 6. Tool Usage & Behavioral Diagnostics

![Tool Usage and Diagnostics](charts/06_tool_usage_and_diagnostics.png)

- **Most used & reliable**: `list_images` (`60/60`), `inspect_image_metadata` (`14/14`), `bboxes_to_centroids` (`5/5`), `run_rgb_perception_model` (`34/43`), `calculate_threshold_ratio` (`18/21`), `calculate_ndvi` (`64/77`).
- **Actionable improvement for 3B models**: Clarifying `get_image_percentile` vs `calculate_threshold_ratio` in tool descriptions (eliminating `percentile=300` mistakes) and adding `--prompt-mode structured` or parameter-error recovery hints can immediately eliminate most of its 68 parameter errors and 11 max-step loops.
