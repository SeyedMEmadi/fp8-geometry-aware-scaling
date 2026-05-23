# Rank-Aware Spectral Bounds for Stable FP8 Training

Reference implementation and reproducibility artifacts for the ICML 2026 paper
**"Rank-Aware Spectral Bounds on Attention Logits for Stable Low-Precision Training"**
by Seyed Morteza Emadi (UNC-Chapel Hill, Kenan-Flagler Business School).

The repository contains four self-contained Python scripts that reproduce every
experiment reported in the paper, plus the reference JSON outputs from the runs
that appear in the published figures and tables.

## Method in one paragraph

Standard FP8 training uses *delayed scaling*: scale factors are derived from a
history buffer of past activation maxima. This buffer goes stale whenever
weight dynamics outpace it (loading a higher-precision checkpoint into an FP8
pipeline, resuming training without preserved FP8 state, or stepping through
learning-rate warmup), at which point overflow either clamps or terminates
training. We instead compute per-layer scale factors *predictively* from the
spectral norm of the query-key interaction matrix $W_Q W_K^\top$ via implicit
power iteration. A rank-aware concentration inequality (Proposition 3.4)
provides a principled choice of the calibration factor $\alpha$, and an
optional auto-$\alpha$ procedure tightens $\alpha$ from a short burn-in to
recover utilization for steady-state training. The method is compatible with
fused attention kernels (we never observe activations during the predictive
phase) and adds at most $+4.3\%$ forward-pass time on MHA, or *negative*
overhead on GQA.

## Setup

```bash
pip install -r requirements.txt

# Authenticate with HuggingFace (gated models: Llama-2, Llama-3, Mistral)
huggingface-cli login
```

Tested with Python 3.11, CUDA 12.x, on H100 (80 GB), H200 (141 GB), and B200
(192 GB) GPUs. For Llama-2-13B fine-tuning, the bitsandbytes-backed
PagedAdamW8bit optimizer is automatically used when the package is available;
plain `torch.optim.AdamW` will OOM on a 141 GB H200 NVL because optimizer
state for 13B parameters in fp32 is ~104 GB.

## Reproducing the paper

Each row maps a paper artifact to the command that produces it. Reference
outputs from the runs reported in the paper are in `reference_results/` so
your run can be diffed against them.

| Paper artifact | Command | Reference output |
|---|---|---|
| **Table 4** &mdash; first forward pass after loading pretrained weights | | |
| &nbsp;&nbsp;GPT-2 XL row | `python fp8_transient_gpt2.py --config xxlarge --experiment realistic --hf-model gpt2-xl --alpha 0.08` | `reference_results/transient_gpt2xl.json` |
| &nbsp;&nbsp;Mistral-7B row | `python fp8_transient_llm.py --model mistralai/Mistral-7B-v0.1 --experiment huggingface --alpha 0.04` | `reference_results/transient_mistral_7b.json` |
| &nbsp;&nbsp;Llama-2-13B row | `python fp8_transient_llm.py --model meta-llama/Llama-2-13b-hf --experiment huggingface --alpha 0.03` | `reference_results/transient_llama2_13b.json` |
| &nbsp;&nbsp;Llama-2-70B row | `python fp8_transient_llm.py --model meta-llama/Llama-2-70b-hf --experiment huggingface --alpha 0.02` | `reference_results/transient_llama2_70b.json` |
| **Table 5 / Table 14** &mdash; MMLU fine-tuning on Llama-2-13B (10000 steps); Table 14 is per-subject | `python fp8_mmlu_finetune.py --mode all --steps 10000 --calib-steps 100 --safety-multiplier 1.0` | `reference_results/mmlu_llama2_13b_10k.json` |
| &nbsp;&nbsp;(original 3000-step run, retained for historical reference) | `python fp8_mmlu_finetune.py --mode all --steps 3000 --calib-steps 100 --safety-multiplier 1.0` | `reference_results/mmlu_llama2_13b_3k.json` |
| **Table 6** &mdash; layer-wise isotropy on Mistral-7B | `python verification_experiments.py --model mistralai/Mistral-7B-v0.1 --experiment anisotropy` | `reference_results/verification_mistral_7b.json` |
| **Table 7** &mdash; alpha_min vs context length (pure math, no GPU) | `python verification_experiments.py --experiment alpha_table` | `reference_results/verification_mistral_7b.json` |
| **Table 8** &mdash; long-context overflow at L = 1024 / 4096 / 8192 | `python verification_experiments.py --model mistralai/Mistral-7B-v0.1 --experiment long_context --alpha 0.04` | `reference_results/verification_mistral_7b.json` |
| **Table 12** &mdash; forward-pass overhead measurements | included in each `--experiment overhead` run of the two transient scripts | per-model JSONs above |
| **Appendix spike test** &mdash; 4x weight spike at step 10 (GPT-2 XL) | `python fp8_transient_gpt2.py --config xxlarge --experiment spike --alpha 0.08` | included in `reference_results/transient_gpt2xl.json` |

To run all three verification experiments on Mistral-7B in one shot (matches
the JSON in `reference_results/`):

```bash
python verification_experiments.py \
    --model mistralai/Mistral-7B-v0.1 \
    --experiment all \
    --alpha 0.04 \
    --output ./verification_results
```

## What the four scripts do

- **`fp8_transient_gpt2.py`** &mdash; GPT-2-style synthetic and HuggingFace
  models; includes the controlled spike test, checkpoint resumption,
  learning-rate transitions, bound-quality comparison, and overhead.
- **`fp8_transient_llm.py`** &mdash; HuggingFace 7B+ LLMs (Mistral-7B,
  Llama-2-13B, Llama-2-70B and other models loadable via
  `AutoModelForCausalLM`); handles both standard multi-head attention and the
  GQA variants used by Mistral-7B (4:1) and Llama-2-70B (8:1) via the implicit
  formulation in Section 4.2 of the paper.
- **`fp8_mmlu_finetune.py`** &mdash; Llama-2-13B MMLU fine-tuning across the
  17 STEM subjects, comparing delayed / conservative spectral / auto-alpha
  scaling on identical hyperparameters.
- **`verification_experiments.py`** &mdash; three independent measurements that
  validate the framework: layer-wise isotropy on Mistral-7B (Table 6);
  alpha_min as a function of context length L (Table 7); and direct
  long-context overflow checks (Table 8).

## Repository layout

```
.
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- fp8_transient_gpt2.py
|-- fp8_transient_llm.py
|-- fp8_mmlu_finetune.py
|-- verification_experiments.py
`-- reference_results/
    |-- transient_gpt2xl.json
    |-- transient_mistral_7b.json
    |-- transient_llama2_13b.json
    |-- transient_llama2_70b.json
    |-- mmlu_llama2_13b_3k.json
    |-- mmlu_llama2_13b_10k.json
    `-- verification_mistral_7b.json
```

## Hardware

The reference results were produced on a mix of GPUs: H100 SXM 80 GB
(GPT-2 XL transients), H200 NVL 141 GB (Mistral-7B, Llama-2-13B transients
and MMLU), and B200 (Llama-2-70B). The verification experiments need only a
single 80 GB GPU for Mistral-7B; the alpha_table experiment needs no GPU at
all.

## License

Apache License 2.0 (see `LICENSE`). The paper itself is distributed under
CC BY 4.0 via PMLR.

## Citation

```bibtex
@inproceedings{emadi2026rankaware,
  title     = {Rank-Aware Spectral Bounds on Attention Logits for Stable Low-Precision Training},
  author    = {Emadi, Seyed Morteza},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  year      = {2026},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR}
}
```
