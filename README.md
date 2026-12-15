# NVIDIA Nemotron 3 Reasoning Challenge

**Bronze Medal** and **2× Gold Notebooks** in the [Kaggle NVIDIA Nemotron Model Reasoning Challenge](https://www.kaggle.com/competitions/nvidia-nemotron-model-reasoning-challenge) — fine-tuning **NVIDIA Nemotron-3-Nano-30B-A3B** via LoRA adapters (`rank ≤ 32`) on ~9,500 logical reasoning puzzles for greedy vLLM evaluation (`temperature = 0.0`).

---

## Overview

The competition evaluated LoRA adapters (`submission.zip` containing `adapter_config.json` and adapter weights) applied to **Nemotron-3-Nano-30B-A3B** across six logical reasoning puzzle families:

- Number Base Conversion
- Gravitational Constant Deduction
- Unit Conversion
- Text Encryption / Cipher
- Bit Manipulation
- Equation Transformation

Evaluation runs deterministically via vLLM greedy decoding (`temperature = 0.0`, `max_tokens = 7680`, `max_model_len = 8192`), extracting the predicted answer from `\boxed{}` (with fallback to the final numeric value) and scoring exact or numerical-tolerance match.

---

## Architecture-Informed LoRA Targeting

**Nemotron-3-Nano-30B-A3B** is a hybrid Mamba-2 / Transformer Mixture-of-Experts model (**31.6B total / 3.2B active parameters** across **52 layers**: 6 Grouped-Query Attention layers interleaved with 46 Mamba-2 SSM layers, plus granular MoE FFNs with 128 routable experts [6 active per token] and 2 always-active shared experts).

Rather than applying uniform LoRA adapters across all linear layers, our targeting strategy draws directly on NVIDIA's quantisation sensitivity analysis ([Nemotron 3 Nano Technical Report, arXiv:2512.20848 §4.2](https://arxiv.org/abs/2512.20848)):

![Nemotron 3 Nano 30B-A3B Architecture-Informed LoRA Targeting](docs/diagrams/nemotron_lora_architecture.svg)

- **Targeted high-ROI modules (`r = 32, α = 32, dropout = 0.0`):**
  - The **6 GQA Self-Attention layers** (`q_proj`, `k_proj`, `v_proj`, `o_proj`) — highest sensitivity to weight perturbations.
  - The **6 Pre-Attention Mamba-2 layers** immediately preceding each attention block (`in_proj`, `out_proj`) — discovered via `model.config.hybrid_override_pattern`.
  - The **2 always-active Shared Experts** per MoE layer — receive dense gradients on every token.
  - The untied **`lm_head`** output projection — adapts next-token calibration directly for greedy decoding (keys normalised between `lm_head` and `backbone.lm_head` for Kaggle Unsloth/vLLM evaluation).
- **Excluded / frozen weights:**
  - The remaining **40 quantisation-robust Mamba-2 layers** (low LoRA ROI).
  - The **128 sparse routable experts** (only 6/128 active per token → sparse gradients and high parameter overhead).
  - The **sigmoid MLP router** (frozen during NVIDIA's RLVR stage to preserve routing stability) and `embed_tokens`.

---

## Fine-Tuning Paradigms & Simple Self-Distillation

We implemented and compared three LoRA fine-tuning strategies alongside deterministic puzzle-analysis solvers, packaging compatible adapters for greedy vLLM scoring:

![Fine-Tuning Paradigms and Simple Self-Distillation Pipeline](docs/diagrams/training_ssd_pipeline.svg)

1. **Deterministic-CoT SFT (`SFTTrainer`):** Code-based solvers generate verified chain-of-thought traces for solvable puzzle categories, warm-starting the model on structured reasoning and `\boxed{}` output formatting. Also included is a reference end-to-end SFT pipeline (`end-to-end-finetuning-for-lb-0-85.ipynb`) using packed sequences and `cut_cross_entropy`.
2. **Verifier RL (`GRPOTrainer`, DAPO):** On-policy group rollouts (`N = 4`, `T = 0.7`, `β = 0.0` without a reference model) scored by composite cosine length-scaled accuracy, `\boxed{}` format, and conciseness rewards. On-policy generation on a 30B model proved slow, and sparse verifier coverage across puzzle families limited stability.
3. **Simple Self-Distillation (`SSDTrainer`, [arXiv:2604.01193](https://arxiv.org/abs/2604.01193)):** Prompt-only online self-generation at `T_train = 1.0` (`filter_empty = True`) followed by standard cross-entropy fine-tuning with `adamw_8bit` and cosine decay. Support compression suppresses distractor tails at "lock" positions—directly sharpening greedy (`T = 0`) next-token accuracy—and supports iterative checkpoint resumption from `submission.zip`.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `nvidia_nemotron_ssd.ipynb` | Colab notebook implementing layer-sensitivity discovery (`hybrid_override_pattern`), deterministic puzzle solvers, `SSDTrainer` self-distillation, `SFTTrainer` / `GRPOTrainer` utilities, `lm_head` key normalisation, and `submission.zip` packaging |
| `nvidia_nemotron_ssd_cloud.ipynb` | Full-dataset cloud GPU variant of the SSD training and submission pipeline |
| `end-to-end-finetuning-for-lb-0-85.ipynb` | Reference end-to-end SFT pipeline (Unsloth / Modal / Kaggle, packed sequences, `r = 32`, `lm_head` LoRA) |
| `analyze_puzzles.py` | Puzzle-type classifier and exploratory analysis across `train.csv` |
| `analyze_bit_perm.py` | Bit-manipulation permutation and bitwise operator analysis |
| `analyze_eq_numeric.py` | Numeric and symbolic equation-transformation rule solver exploration |
| `analyze_deep.py` | Deeper rule-discovery diagnostics across hard puzzle families |
| `examine_puzzles.py` | Inspection utility for equation-transformation and bit-manipulation prompts |
| `Notes.md` | Research notes covering Nemotron 3 Nano architecture, quantisation sensitivity (§4.2), GRPO/RLVR findings, Simple Self-Distillation theory, and competition strategy |
| `docs/generate_diagrams.py` | Zero-dependency Python script regenerating all SVG architecture diagrams |
| `docs/diagrams/*.svg` | Vector architecture and training pipeline diagrams |

---

## Regenerating the Diagrams

`docs/generate_diagrams.py` uses only the Python standard library:

```bash
python3 docs/generate_diagrams.py
```
