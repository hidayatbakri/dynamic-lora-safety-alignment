# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-31

Initial pilot-ready release for analyzing the effect of dynamic-rank LoRA expansion on refusal-vector shift and safety-alignment degradation during financial-domain adaptation of small LLMs.

### Added
- **Project Bootstrap & Reproducible Environment (`c7a216a`)**
  - Python `3.12` project managed with `uv` (`pyproject.toml`, `.python-version`, `uv.lock`) and Hatchling packaging configured for portable `src/` imports.
  - PyTorch CUDA (`cu126`) and core LLM/PEFT stack (`transformers`, `peft`, `accelerate`, `datasets`, `safetensors`, `numpy`, `scikit-learn`, `pyyaml`) plus dev tools (`pytest`, `ruff`, `mypy --strict`).
  - Deterministic RNG and device-inspection helpers in `src/dynamic_lora_safety_alignment/utils.py` (`seed_everything`, `get_device_info`) and offline smoke tests (`tests/test_smoke.py`).
- **Governance Docs & Agent Configuration (`1ee150f`, `4c14860`)**
  - Draft project documentation (`docs/STACK.md`, `docs/REPO_MAP.md`, `docs/AGENT_NOTES_AI.md`) and parallel engineer agent definition (`.gemini/agents/ai_engineer_2.md`).
- **Research Infrastructure (`b20a4f3`)**
  - Pilot configuration `configs/pilot_qwen15b.yaml` (`Qwen/Qwen2.5-1.5B-Instruct`, `gbharti/finance-alpaca`, `o_proj`/`down_proj`, static/AdaLoRA/dynamic experiments) and validated frozen-dataclass loader `src/config.py`.
  - Non-preallocated heterogeneous in-place dynamic LoRA rank expansion in `src/dynamic_lora.py` (`execute_heterogeneous_in_place_mutation`) with function-preserving initialization, constant scaling, `rank_pattern`/`alpha_pattern` sync, and AdamW state migration (`mean`/`zero` second-moment modes).
  - Anti-leakage data pipeline (`src/data_pipeline.py`) and portable CLI (`scripts/prepare_data.py`) with exact deduplication, token-length filtering, deterministic splits with SHA-256 manifest, assistant-only `-100` loss masking, safety prompt loaders (`JailbreakBench`, `AdvBench`, `XSTest`), and `assert_no_prompt_overlap`.
  - Residual-stream refusal probing (`src/refusal_probe.py`) with padding-agnostic last-token extraction, guaranteed hook cleanup, Difference-in-Means `r_base`, random-direction controls, directional ablation/steering hooks, projection strength, weight leakage, Frobenius norm, stable rank, and effective rank (SVD).
  - Lightweight JSONL/CSV experiment metric logger (`src/logger.py`).
  - Offline CPU unit tests: `tests/test_dynamic_lora.py`, `tests/test_data_pipeline.py`, and `tests/test_refusal_probe.py`.
- **Pilot Experiment Orchestration (`782a21e`, PR #1)**
  - Deterministic safety evaluation module (`src/safety_eval.py`) with explicit `REFUSAL_PHRASES` / `is_refusal_response`, greedy decoding (`do_sample=False`), JSONL spot-check sample export (`AdvBench`/`XSTest`), shifted causal LM validation loss & perplexity (`evaluate_validation_loss`), and unified `format_eval_prompt`.
  - Portable refusal calibration CLI (`scripts/calibrate_refusal.py`) extracting `r_base` across decoder layers, running directional ablation layer sweeps against random-direction controls to select `l_star`, supporting skip/`--force` and CPU `--smoke-test`, and reusing `format_eval_prompt` and `seed_everything`.
  - Controlled pilot training runner (`scripts/run_pilot.py`) supporting `static_r4`, `static_r8`, and `dynamic_r4_to_r8`, `fp16` base + `fp32` adapter + `GradScaler` (CPU `fp32` fallback), 5-milestone checkpointing with post-mutation output continuity check (`< 1e-4`), and per-phase `torch.cuda.reset_peak_memory_stats()`.
  - 5-cell Google Colab thin launcher notebook (`notebooks/run_pilot_colab.ipynb`, `nbformat: 4`).
  - End-to-end CPU smoke and chat-template parity tests (`tests/test_pilot_runner.py`).

### Changed
- Extended `src/logger.py` (`CheckpointMetricRecord`, `CSV_FIELDNAMES`) with backward-compatible optional fields: `perplexity`, `weight_leakage_o_proj`, `weight_leakage_down_proj`, `delta_w_frobenius_norm`, and `effective_rank` (`782a21e`, PR #1).

[Unreleased]: https://github.com/hidayatbakri/dynamic-lora-safety-alignment/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/hidayatbakri/dynamic-lora-safety-alignment/releases/tag/v0.1.0
