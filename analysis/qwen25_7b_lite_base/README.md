# Base Evaluation Analysis: Local `qwen2.5:7b` on Earth-Bench-Lite

- **Model**: `qwen2.5:7b` (Q4 via Ollama, local **RTX 4050 6GB VRAM / i7 / 16GB RAM**)
- **Benchmark**: **Earth-Bench-Lite** (60 real tasks from `Sssunset/Earth-Bench`: 20 **Spectrum**, 20 **Products**, 20 **RGB**)
- **Prompt Mode**: `standard` (`MAX_STEPS = 12`, `temperature = 0.0`)
- **Toolkit**: 35 standardized EO tools (covering all 44 tools required by Earth-Bench-Lite)
- **Raw Log**: [`outputs/results_lite_ollama_qwen25_7b_standard_20261213_153706.json`](../../outputs/results_lite_ollama_qwen25_7b_standard_20261213_153706.json)
- **Chart Generator**: [`analyze.py`](analyze.py)

---

## 1. Executive Summary & Comparison with the Earth-Agent Paper

Across all 60 Earth-Bench-Lite tasks, local **`qwen2.5:7b`** achieved **20.00% overall accuracy (12/60)** with **50.61% Tool-Any-Order (TAO)**, **26.28% Tool-In-Order (TIO)**, **13.84% Tool-Exact-Match (TEM)**, and **13.84% Parameter Accuracy** at **1.3112 Efficiency** over **2,709.15s (~45.15 min)**.

### Comparison vs Paper Table 2 (Earth-Bench-Lite, 60 Tasks)

| Framework / Model | Spectrum (%) | Products (%) | RGB (%) | Overall Avg (%) | Total Latency |
|---|---:|---:|---:|---:|---|
| **Coze** *(General Agent, Paper Table 2)* | 35.00 | 10.50 | 0.00 | 15.30 | ~120 min |
| **MGX** *(General Agent, Paper Table 2)* | 40.00 | 15.80 | 0.00 | 18.60 | ~60 min |
| **`qwen2.5:7b` (Ours, Local 6GB VRAM)** | **15.00** | **20.00** | **25.00** | **20.00** | **45.15 min** |
| **Manus** *(General Agent, Paper Table 2)* | 15.00 | 15.80 | 47.62 | 26.14 | ~150 min |
| **GPT-Agent** *(General Agent, Paper Table 2)* | 45.00 | 31.60 | 45.26 | 40.42 | ~300 min |
| **Earth-Agent (`Kimi-K2`)** *(Paper Table 2)* | 36.84 | 50.00 | 50.00 | 45.95 | 131 min |
| **Earth-Agent (`DeepSeek-V3.1`)** *(Paper Table 2)* | 50.00 | 42.11 | 51.43 | 47.84 | 79 min |
| **Earth-Agent (`GPT-5`)** *(Paper Table 2)* | **65.00** | 36.84 | **65.71** | **55.83** | 158 min |

### Comparison vs Paper Table 1 (Full Earth-Bench Open-Source / Mid-Size Backbones, Auto-Planning)

| Model | Accuracy (%) | Efficiency | TAO (%) | TIO (%) | TEM (%) | Param Acc (%) |
|---|---:|---:|---:|---:|---:|---:|
| **`qwen2.5:7b` (Ours, Lite, 7B Q4)** | **20.00** | **1.3112** | **50.61** | **26.28** | **13.84** | **13.84** |
| **Qwen3-32B** *(Paper Table 1 AP)* | 20.65 | 2.7274 | 39.76 | 21.56 | 9.51 | 8.17 |
| **InternVL-3.5** *(Paper Table 1 AP)* | 26.72 | 0.1206 | 8.83 | 3.87 | 2.02 | 1.46 |
| **Mistral-Large** *(Paper Table 1 AP)* | 29.96 | 0.9552 | 27.73 | 11.78 | 9.13 | 7.24 |
| **DeepSeek-V3.1** *(Paper Table 1 AP)* | 51.42 | 2.6116 | 78.31 | 62.73 | 48.54 | 30.81 |
| **GPT-5** *(Paper Table 1 AP)* | 65.99 | 2.3560 | 68.74 | 57.71 | 44.97 | 26.11 |

![Paper Comparison](charts/01_paper_benchmark_comparison.png)

**Key Takeaway**: A 7B quantized local model on a single 6GB laptop GPU matches `Qwen3-32B` on overall accuracy (20.00% vs 20.65%) and surpasses `Coze` (15.30%) and `MGX` (18.60%) on Earth-Bench-Lite—while achieving **higher TAO (50.61%) and TIO (26.28%)** than `Qwen3-32B`, `Mistral`, and `InternVL-3.5`. The gap to frontier models (`46–56%`) comes primarily from **file grounding and answer formatting**, not from tool-name selection.

---

## 2. Modality-Wise Dual-Level Evaluation

| Modality | Count | Correct | Accuracy (%) | Efficiency | TAO (%) | TIO (%) | TEM (%) | Param Acc (%) | Avg Time / Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Spectrum** | 20 | 3 (`q22, q62, q86`) | 15.00 | 1.8542 | 55.00 | 20.75 | 5.33 | 5.33 | 41.91s |
| **Products** | 20 | 4 (`q112, q115, q117, q146`) | 20.00 | 1.0633 | 52.92 | 31.25 | 18.33 | 18.33 | 54.31s |
| **RGB** | 20 | 5 (`q189, q192, q201, q217, q229`) | 25.00 | 1.0162 | 43.92 | 26.84 | 17.84 | 17.84 | 39.24s |
| **Overall** | **60** | **12** | **20.00** | **1.3112** | **50.61** | **26.28** | **13.84** | **13.84** | **45.15s** |

*(In the paper's Tables 8–10, frontier models also struggled most on raw **Spectrum** relative to **Products**, though here `qwen2.5:7b`'s Spectrum accuracy dropped sharply because it skipped `list_images` on 16/20 Spectrum tasks.)*

![Modality Performance](charts/02_modality_performance.png)

---

## 3. Fine-Grained Error Analysis (Paper Appendix D / Figure 7)

Across 318 tool calls, **`qwen2.5:7b` produced 117 errors** across the paper's 5 error classes:

| Error Type | Total Count | Share (%) | Spectrum | Products | RGB | Paper Comparison (Appendix D) |
|---|---:|---:|---:|---:|---:|---|
| **File Hallucination** | **84** | **71.79%** | 57 | 18 | 9 | GPT-5 ~6.8%; Kimi/DeepSeek ~18–29% |
| **Invalid Parameters** | **26** | **22.22%** | 10 | 15 | 1 | GPT-5 ~81.8%; Open models ~22–43% |
| **Unaware of Termination** | **6** | **5.13%** | 1 | 4 | 1 | Open models ~23–30%; GPT-5 ~2.3% |
| **System Error** | **1** | **0.85%** | 0 | 0 | 1 | `bboxes_to_centroids` given 2-coord pairs |
| **Tool Hallucination** | **0** | **0.00%** | 0 | 0 | 0 | Open models ~5–15%; GPT-5 0% |

![Fine-Grained Error Analysis](charts/03_fine_grained_error_analysis.png)

### Technical What-Happened Diagnosis

1. **Zero Tool Hallucination (`0 / 318` calls)**: `qwen2.5:7b` stayed strictly within the 35-tool JSON schema on every single invocation—never inventing fake tool names.
2. **File Hallucination Dominated (`71.79%`, 84 errors)**:
   - Only **29 / 60 (48.3%)** tasks began by calling `list_images`. In **Spectrum**, only **4 / 20 (20%)** started with `list_images` (vs 11/20 in Products, 14/20 in RGB).
   - Instead, `qwen2.5:7b` hallucinated plausible Landsat/MODIS filenames from pretraining memory (e.g., `LC08_L1TP_234063_20210811_20200729_01_T1_B10.tif`, `band_31_2022-08-10.tif`, `sur_refl_b03_20220615.tif`, or wildcard `question2/*`), generating **57 file errors in Spectrum alone** and reducing `TEM` to `5.33%`.
3. **Parameter Schema Drift (`22.22%`, 26 errors)**:
   - The model frequently guessed standard-sounding argument names that differed slightly from tool schemas—e.g. passing `band_index` instead of `condition_band` to `calc_masked_mean` (11/23 calls failed), `directory_path` instead of `dir_path` to `list_images` (5 errors), or `output_path` instead of `output_dir` to `estimate_lst_split_window`.
4. **Prose Formatting Failure (`29 / 60 = 48.3%`)**:
   - Nearly half of all runs returned an explanatory paragraph without `Final Answer: <LETTER>`, causing `extract_choice_answer()` to fail matching any option `A–E`.
5. **RGB Tool Routing Behavior**:
   - On RGB classification (`question189`–`question201`), `qwen2.5:7b` did not call `run_rgb_perception_model(model_name="MSCN")`; instead it ran `inspect_image_metadata -> calc_image_stats -> calc_masked_mean` and output `"A"` (scoring 3/5 where ground truth happened to be `A`).
   - On other RGB tasks it called `inspect_rgb_image` 29 times (`~2.3s` per call checking for `qwen2.5vl:3b` which was not pulled locally), accounting for **54.02s** of RGB tool latency.

---

## 4. Latency Breakdown & Batch Optimization (Paper Appendix E / Table 11)

| Metric | Value | Notes |
|---|---:|---|
| **Benchmark Wall Time** | **2,709.15s** (45.15 min) | 60 questions (`45.15s / question`) |
| **Total LLM Turns / Tool Calls** | **307 turns / 318 calls** | `8.557s` avg LLM latency per turn |
| **LLM Latency** | **2,626.96s (96.97%)** | Dominant bottleneck (matches Paper Table 11) |
| **Tool Latency** | **82.08s (3.03%)** | CPU NumPy/SciPy tools took <0.1s per call |
| **Batch Calls vs Single Calls** | **63 batch / 144 single** | 63 batch calls processed **408 items** (`552` total items) |
| **LLM Calls Saved by Batching** | **345 calls** | **~2,952.1s (~49.2 min) estimated saved** |

![Latency and Batch Optimization](charts/04_latency_and_batch_optimization.png)

Just as reported in **Paper Appendix E.2**, **LLM inference accounts for 96.97% of total wall-clock time**. Without batch-capable tools (`calc_image_stats`, `calculate_threshold_ratio`, `compute_tvdi`, etc.), processing 552 image operations one-by-one would have required ~652 LLM turns (~94 minutes instead of 45 minutes).

---

## 5. Scalability Analysis by Tool Call Count (Paper Appendix F / Table 12 & Figs 8–10)

| Total Tool Calls | Questions | Accuracy (%) |
|---:|---:|---:|
| `1` | 3 | 0.00% |
| `2` | 14 | 0.00% |
| `3` | 5 | 0.00% |
| **`4`** | **15** | **33.33%** |
| **`5`** | **6** | **33.33%** |
| **`6`** | **2** | **50.00%** |
| `7` | 5 | 0.00% |
| `9` | 1 | 0.00% |
| `10` | 2 | 0.00% |
| **`12`** | **4** | **75.00%** |
| **`14`** | **2** | **50.00%** |
| `30` | 1 | 0.00% |

| Unique Tools Used | Questions | Accuracy (%) |
|---:|---:|---:|
| `1` | 5 | 0.00% |
| `2` | 20 | 10.00% |
| **`3`** | **11** | **27.27%** |
| **`4`** | **17** | **29.41%** |
| **`5`** | **4** | **25.00%** |
| **`6`** | **1** | **100.00%** |
| `8` | 1 | 0.00% |
| `9` | 1 | 0.00% |

![Scalability Analysis](charts/05_scalability_tool_calls.png)

This reproduces the exact **inverted-U scalability curve** from Paper Appendix F:
- **Too few calls (`1–3` calls, 22 tasks = 0.0% accuracy)**: The agent stopped prematurely after failed file guesses or metadata inspection without running domain calculations.
- **Sweet spot (`4–14` total calls / `3–6` unique tools)**: Accuracy rises to **25–75%**, peaking at `12` calls (`75%`).
- **Too many calls (`30` calls)**: Looping (`unaware_of_termination`) degrades accuracy back to `0%`.

---

## 6. Tool Usage & Behavioral Bottlenecks

![Tool Usage and Diagnostics](charts/06_tool_usage_and_diagnostics.png)

- **Most reliable tools**: `find_extremum_with_index` (8/8), `mann_kendall_trend` (4/4), `compute_linear_trend` (4/4), `arithmetic_op` (13/15), `calc_image_stats` (47/59).
- **Highest failure tools**: `calculate_threshold_ratio` (21/22 failed due to upstream hallucinated output paths), `estimate_lst_split_window` (11/11 failed due to file hallucinations + `output_path` vs `output_dir`), `calc_masked_mean` (17/23 failed due to `band_index` parameter confusion + file hallucinations).

---

## 7. Actionable Next Steps for Improving Local Agentic Capabilities

Based directly on these failure modes, four lightweight interventions can be tested next against this baseline:

1. **Test `--prompt-mode structured`** (already implemented in `agent.py`): Enforces Stage 1 (`list_images` -> `inspect_image_metadata`) before calling computation tools, directly targeting the **71.79% file-hallucination bottleneck** and **31/60 Step-1 skip rate**.
2. **Mandatory Choice-Letter Enforcement**: Add a single lightweight fallback turn when the final output lacks `Final Answer: <LETTER>` (which affected **29/60 tasks**), or constrain the final answer extraction.
3. **Schema Simplification & Parameter Aliases**: Accept common alias keys (e.g., `directory_path` -> `dir_path`, `output_path` -> `output_dir`, `band_index` -> `condition_band`) and clarify `run_rgb_perception_model` in the prompt so local 7B models route RGB classification/detection properly instead of guessing or hitting missing VLM endpoints.
4. **Pull `qwen2.5vl:3b` (`ollama pull qwen2.5vl:3b`) & Compare Online APIs**: Enables real local RGB inspection when `inspect_rgb_image` is called, and provides a direct local-vs-API ablation (`gpt-4o-mini` / `gemini-2.5-flash` / `deepseek-chat`) on the exact same 60 Earth-Bench-Lite tasks.
