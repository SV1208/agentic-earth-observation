# Agentic Earth Observation (Local-First Earth-Agent)

A minimal, modular implementation of **Earth-Agent** ([arXiv:2509.23141v3](https://arxiv.org/abs/2509.23141)) built to evaluate and improve **local LLM agentic capabilities** on multi-modal Earth Observation (EO) tasks using consumer hardware (**RTX 4050 6GB VRAM, i7, 16GB RAM**).

Instead of loading 104 tools and multiple heavy vision models into VRAM, this project adapts **35 lightweight, CPU-friendly EO tools** (covering all 44 tools required by Earth-Bench-Lite) behind a **swappable OpenAI-compatible LLM connector** (local Ollama first, online APIs anytime) and evaluates on the **60-task Earth-Bench-Lite subset** selectively fetched from [`Sssunset/Earth-Bench`](https://huggingface.co/datasets/Sssunset/Earth-Bench).

---

## Project Structure

```text
2. Agentic-Earth-Observation/
├── config.py                   # Swappable model presets (Ollama & online APIs) and paths
├── llm_connector.py            # Unified OpenAI-compatible connector (chat, tool calling, vision, latency)
├── tools.py                    # @register_tool registry + 35 EO tools across 6 kits + image selection
├── agent.py                    # ReAct-style POMDP loop (standard & structured prompt modes)
├── evaluator.py                # Dual-level metrics (Accuracy, Efficiency, TAO, TIO, TEM, Param Acc + Errors)
├── run.py                      # CLI runner for smoke checks, benchmark runs, and custom queries
├── requirements.txt            # Minimal dependencies (numpy, scipy, pillow, tifffile, requests)
├── .gitignore                  # Ignores __pycache__, outputs/workspace/, and downloaded benchmark images
└── benchmark/
    ├── fetch_earth_bench.py    # Downloads 5-task mini5 or 60-task Earth-Bench-Lite (avoids ~11 GB clone)
    ├── questions.json          # 5-task smoke benchmark
    ├── images/                 # 5-task images
    └── earth_bench_lite/       # 60-task Earth-Bench-Lite (20 Spectrum, 20 Products, 20 RGB)
        ├── questions.json
        └── images/
```

---

## Hardware & Architecture Highlights (6GB VRAM)

- **Zero VRAM conflict with Ollama**: All spectral, product, statistical, and time-series tools run on CPU (`numpy`, `scipy`, `tifffile`, `pillow`), keeping the full 6GB VRAM available for the local Ollama LLM.
- **Batch-capable tools**: Tools like `compute_tvdi`, `estimate_lst_single_channel`, `calc_image_stats`, and `calculate_threshold_ratio` process image batches in one call to cut LLM round-trips and latency.
- **Swappable LLM Connector**: `LLMConnector` uses `/v1/chat/completions` for both local Ollama (`http://localhost:11434/v1`) and online APIs (OpenAI, Gemini, DeepSeek), with a fallback text tool-call parser for smaller local models.
- **Dual-Level & Paper-Style Research Evaluation**: Tracks End-to-End (`Accuracy`, `Efficiency`), Step-by-Step trajectory alignment (`TAO`, `TIO`, `TEM`, `Param Accuracy`), **Fine-Grained Error Analysis** (Appendix D), **Latency Breakdown & Batch Optimization** (Appendix E), and **Scalability by Tool Call Count** (Appendix F).

---

## 35 Standard EO Tools

| Category | Tools |
|---|---|
| **Selection (2)** | `list_images`, `inspect_image_metadata` |
| **Index (5)** | `calculate_ndvi`, `calculate_ndwi`, `calculate_ndbi`, `calculate_ndsi`, `compute_tvdi` |
| **Inversion (7)** | `estimate_lst_single_channel`, `estimate_lst_split_window`, `estimate_lst_ttm`, `estimate_lst_tes`, `compute_pwv_band_ratio`, `compute_ati`, `calc_lst_by_ndvi` |
| **Perception & Geometry (8)** | `run_rgb_perception_model`, `threshold_segmentation`, `detect_change_mask`, `count_connected_components`, `inspect_rgb_image`, `bboxes_to_centroids`, `centroid_distance_extremes`, `calculate_bbox_area` |
| **Analysis (3)** | `compute_linear_trend`, `mann_kendall_trend`, `count_spikes` |
| **Statistics & Raster Math (10)** | `calc_image_stats`, `calculate_threshold_ratio`, `subtract_images`, `calculate_area`, `calc_masked_mean`, `evaluate_multi_band_conditions`, `image_division_mean`, `get_image_percentile`, `find_extremum_with_index`, `arithmetic_op` |

---

## Setup (`7-sem-minor` Conda Environment)

```bat
conda activate 7-sem-minor
cd "C:\Users\Shivanshu\Desktop\minor_sem_7\2. Agentic-Earth-Observation"
pip install -r requirements.txt
```

### Pull Local Ollama Models

```bat
ollama pull qwen2.5:7b
```
*(Optional for RGB visual inspection on `question191`: `ollama pull qwen2.5vl:3b`)*

### Fetch the Benchmarks

5-task smoke subset (`benchmark/`):
```bat
python benchmark\fetch_earth_bench.py --preset mini5 --max-images 20
python run.py --benchmark mini5 --smoke-check
```

60-task **Earth-Bench-Lite** subset (`benchmark/earth_bench_lite/`, 20 Spectrum + 20 Products + 20 RGB):
```bat
python benchmark\fetch_earth_bench.py --preset lite --max-images 20
python run.py --benchmark lite --smoke-check
```

---

## Usage

### Run on Local Ollama Model

Single task (accepts `question112` or `q112`):
```bat
python run.py --benchmark lite --model ollama_qwen25_7b --question-id question112
```

All 60 Earth-Bench-Lite tasks (saves full trajectories, timings, and metrics to `outputs/`):
```bat
python run.py --benchmark lite --model ollama_qwen25_7b
```

Compare prompt strategies for agentic capability research (`standard` vs `structured`):
```bat
python run.py --model ollama_qwen25_7b --prompt-mode structured
```

### Swap to an Online API

```bat
set OPENAI_API_KEY=your_key_here
python run.py --model openai_gpt4o_mini
```

```bat
set GEMINI_API_KEY=your_key_here
python run.py --model gemini_flash
```

```bat
set DEEPSEEK_API_KEY=your_key_here
python run.py --model deepseek_chat
```

### Run a Custom Multi-Modal Query

```bat
python run.py --model ollama_qwen25_7b --query "Compute linear trend of mean values" --images-dir benchmark/images/question112
```

---

## Extending the Project

- **Add/Swap Models**: Edit `MODEL_PRESETS` in `config.py`, or pass any Ollama tag directly via `--model <tag>`.
- **Add/Modify Tools**: Add a standard Python function decorated with `@register_tool(...)` in `tools.py`.
- **Fetch Different Earth-Bench Tasks**: Run `python benchmark\fetch_earth_bench.py --question-ids question10 question53 ...`.
