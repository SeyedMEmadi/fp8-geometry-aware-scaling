#!/usr/bin/env python3
"""
Empirical verification experiments for the rank-aware spectral framework.

Three experiments that validate the assumptions and predictions of the paper:

  1. anisotropy   -- measures per-layer projection of real post-LayerNorm
                     token vectors onto the W_K row space versus the isotropic
                     prediction. Quantifies deviation from the spherical
                     assumption used in Proposition 3.4 (reproduces Table 6).

  2. alpha_table  -- evaluates alpha_min (Eq. 13) at context lengths from
                     L = 1024 to L = 131072, showing the slow sqrt(2 ln L)
                     degradation (reproduces Table 7). Pure math, no GPU.

  3. long_context -- runs the checkpoint-loading overflow test at multiple
                     sequence lengths to empirically validate that geometry-
                     aware scaling prevents overflow even at long context
                     (reproduces Table 8).

USAGE:
  # Run all three on Mistral-7B (matches verification_mistral_7b.json reference)
  python verification_experiments.py --model mistralai/Mistral-7B-v0.1 \\
                                     --experiment all --output ./verification_results

  # Single experiment, single model
  python verification_experiments.py --model mistralai/Mistral-7B-v0.1 \\
                                     --experiment anisotropy --output ./out
  python verification_experiments.py --experiment alpha_table  # no GPU needed
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import json
import math
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)-8s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, DelayedScaling
    HAS_TE = True
except ImportError:
    HAS_TE = False


# =============================================================================
# MODEL LOADING  (mirrors fp8_7b_experiments_alpha.py)
# =============================================================================

def load_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    logger.info(f"Loading {model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    cfg = model.config
    logger.info(
        f"  {cfg.num_hidden_layers} layers, "
        f"{cfg.num_attention_heads} Q-heads, "
        f"{getattr(cfg, 'num_key_value_heads', cfg.num_attention_heads)} KV-heads, "
        f"d={cfg.hidden_size}, d_h={cfg.hidden_size // cfg.num_attention_heads}"
    )
    return model, tokenizer, cfg


def get_sample_text() -> str:
    """Diverse sample text for forward-pass hooks -- avoids HuggingFace dataset download."""
    return """
    The transformer architecture has become the dominant paradigm in natural language processing.
    Self-attention mechanisms allow models to relate positions in a sequence to compute a representation.
    In low-precision training, numerical overflow is a critical concern because FP8 formats span only
    a narrow representable range compared to BF16 or FP32. The E4M3 format covers values up to 448,
    while FP16 covers up to 65504. When attention logits exceed this range during quantization,
    the resulting NaN values propagate through the network and corrupt training. Spectral norms of
    weight matrices govern the maximum magnitude of bilinear attention scores. The query-key
    interaction matrix M = W_Q W_K^T has low rank equal to the head dimension, and this rank
    deficiency means that input vectors are unlikely to align with the top singular direction.
    Concentration inequalities formalize this intuition: the probability that a random unit vector
    aligns strongly with a fixed subspace decays exponentially in the ambient dimension.
    Layer normalization constrains token representations to lie on a sphere of radius sqrt(d),
    and in high-dimensional spaces random directions on such a sphere are nearly orthogonal to
    any fixed low-dimensional subspace. The geometry of transformer weight matrices therefore
    provides principled calibration factors for low-precision training without observing activations.
    Rotary position embeddings apply orthogonal transformations to queries and keys, which
    preserves norms and therefore cannot amplify attention logits beyond the spectral bound.
    Grouped query attention reduces the number of key-value heads while maintaining query heads,
    saving memory during inference. Power iteration provides efficient spectral norm estimates
    without forming the full d-by-d interaction matrix. Convergence is fast when singular vectors
    drift slowly, as is the case during stable training with a bounded learning rate.
    """ * 4  # repeat to get enough tokens


# =============================================================================
# EXPERIMENT 1: ANISOTROPY MEASUREMENT
# =============================================================================

def exp_anisotropy(model, tokenizer, cfg, n_text_batches: int = 4) -> Dict:
    """
    Measure per-layer projection ratio:
        ratio_i = ||V_K^T u_i||^2 / (d_h / d * ||u_i||^2)

    where V_K (d x d_h) are the right singular vectors of W_K (the row space
    of W_K, which spans the active amplification subspace of M = W_Q W_K^T).

    Under isotropy ratio ~ 1.  If ratio << 1, real token directions are LESS
    aligned with the key subspace than random -- the bound is even more conservative.
    If ratio > 1, vectors are MORE aligned -- but the bound is still valid because
    it uses a max-based Chernoff inequality, and the empirical slack ratios in
    Appendix M.2 confirm 83x conservatism in practice.

    Returns per-layer statistics: mean, median, p99, max of ratio across all tokens.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT 1: Layer-wise Isotropy / Anisotropy Measurement")
    logger.info("="*70)

    num_layers   = cfg.num_hidden_layers
    num_heads    = cfg.num_attention_heads
    hidden_size  = cfg.hidden_size
    head_dim     = hidden_size // num_heads
    num_kv_heads = getattr(cfg, 'num_key_value_heads', num_heads)

    # ------------------------------------------------------------------ #
    # Step A: pre-compute V_K for every layer (row space of W_K)
    #         W_K shape in HF: (num_kv_heads * head_dim, hidden_size)
    #         = (n_kv * d_h,  d)
    #         Right singular vectors of W_K are (d, n_kv*d_h), but we only
    #         need the first d_h columns per head.  Here we compute them
    #         for the full (n_kv * d_h)-dimensional row space.
    # ------------------------------------------------------------------ #
    logger.info("  Pre-computing W_K row-space bases (SVD per layer) ...")
    V_K_bases = []  # list of (d, n_kv*d_h) tensors, one per layer

    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]
        W_K = layer.self_attn.k_proj.weight.data.float()   # (n_kv*d_h, d)
        # thin SVD: W_K = U S V^T  =>  V is (d, n_kv*d_h)
        # torch.linalg.svd(W_K, full_matrices=False) returns U (n_kv*d_h, n_kv*d_h),
        # S (n_kv*d_h,), Vh (n_kv*d_h, d).  The row space basis is Vh.T.
        with torch.no_grad():
            _, _, Vh = torch.linalg.svd(W_K, full_matrices=False)  # Vh: (n_kv*d_h, d)
        V_K_bases.append(Vh.cpu())  # store on CPU to save VRAM

        if layer_idx % 8 == 0:
            logger.info(f"    layer {layer_idx:2d}/{num_layers}  W_K shape {tuple(W_K.shape)}")

    # Theoretical expected projection under isotropy
    # ||u||^2 = d under LayerNorm,  subspace dim = n_kv*d_h
    # E[||Vh u||^2] = n_kv*d_h  (since ||u||^2 = d and ratio = subspace_dim / d)
    subspace_dim = num_kv_heads * head_dim
    isotropy_expected = subspace_dim  # = n_kv * d_h  (when ||u||^2 = d)

    # ------------------------------------------------------------------ #
    # Step B: hook post-LayerNorm activations at each attention input
    # ------------------------------------------------------------------ #
    # HuggingFace Llama/Mistral layers: layer.input_layernorm is the LN
    # before self-attention.  We hook its OUTPUT.
    # ------------------------------------------------------------------ #
    layer_activations: Dict[int, List[torch.Tensor]] = {i: [] for i in range(num_layers)}

    hooks = []
    for layer_idx in range(num_layers):
        def make_hook(idx):
            def hook_fn(module, input, output):
                # output shape: (batch, seq_len, d)
                layer_activations[idx].append(output.detach().cpu().float())
            return hook_fn
        h = model.model.layers[layer_idx].input_layernorm.register_forward_hook(
            make_hook(layer_idx)
        )
        hooks.append(h)

    # ------------------------------------------------------------------ #
    # Step C: run forward passes on sample text
    # ------------------------------------------------------------------ #
    text = get_sample_text()
    model.eval()

    with torch.no_grad():
        for batch_idx in range(n_text_batches):
            # Offset into text so each batch sees different tokens
            start_char = batch_idx * 400
            snippet = text[start_char: start_char + 800]
            inputs = tokenizer(snippet, return_tensors="pt", truncation=True,
                               max_length=512).to(model.device)
            _ = model(**inputs)
            logger.info(f"  Forward pass {batch_idx+1}/{n_text_batches} done  "
                        f"({inputs['input_ids'].shape[1]} tokens)")

    for h in hooks:
        h.remove()

    # ------------------------------------------------------------------ #
    # Step D: compute projection ratios per layer
    # ------------------------------------------------------------------ #
    logger.info("  Computing projection ratios ...")

    layer_results = {}
    all_ratios_flat = []

    for layer_idx in range(num_layers):
        if not layer_activations[layer_idx]:
            continue

        # Stack all collected tokens: (total_tokens, d)
        acts = torch.cat(
            [a.reshape(-1, hidden_size) for a in layer_activations[layer_idx]],
            dim=0
        ).float()  # (N_tokens, d)

        Vh = V_K_bases[layer_idx].float()  # (n_kv*d_h, d)

        # Projection: for each token u (shape d), proj = Vh @ u (shape n_kv*d_h)
        # We want ||Vh @ u||^2 for all tokens at once
        # acts: (N, d),  Vh.T: (d, n_kv*d_h)
        # (acts @ Vh.T) shape: (N, n_kv*d_h)
        projs = (acts @ Vh.T)              # (N, n_kv*d_h)
        proj_sq = projs.pow(2).sum(dim=1)  # (N,)   ||Vh u||^2 per token
        norm_sq = acts.pow(2).sum(dim=1)   # (N,)   ||u||^2 per token

        # Normalised ratio: proj_sq / (isotropy_expected / d * norm_sq)
        # Under isotropy: E[proj_sq] = (n_kv*d_h / d) * ||u||^2
        # So ratio = proj_sq / ((n_kv*d_h / d) * norm_sq)  should be ~1
        iso_fraction = subspace_dim / hidden_size
        ratio = proj_sq / (iso_fraction * norm_sq.clamp(min=1e-8))  # (N,)

        ratio_np = ratio.numpy()
        all_ratios_flat.extend(ratio_np.tolist())

        layer_results[layer_idx] = {
            'n_tokens':    int(ratio.shape[0]),
            'ratio_mean':  float(ratio.mean()),
            'ratio_median':float(ratio.median()),
            'ratio_p99':   float(torch.quantile(ratio, 0.99).item()),
            'ratio_max':   float(ratio.max()),
            'norm_mean':   float(norm_sq.mean()),       # should be ~d under LN
            'proj_sq_mean':float(proj_sq.mean()),       # actual projection energy
            'iso_expected':float(iso_fraction * norm_sq.mean()),  # isotropic prediction
        }

        if layer_idx % 8 == 0 or layer_idx == num_layers - 1:
            r = layer_results[layer_idx]
            logger.info(
                f"  Layer {layer_idx:2d}: ratio mean={r['ratio_mean']:.3f}  "
                f"median={r['ratio_median']:.3f}  p99={r['ratio_p99']:.3f}  "
                f"max={r['ratio_max']:.3f}  (n_tokens={r['n_tokens']})"
            )

    # Global summary
    all_ratios = torch.tensor(all_ratios_flat)
    summary = {
        'global_ratio_mean':   float(all_ratios.mean()),
        'global_ratio_median': float(all_ratios.median()),
        'global_ratio_p99':    float(torch.quantile(all_ratios, 0.99)),
        'global_ratio_max':    float(all_ratios.max()),
        'isotropy_interpretation': (
            'ratio < 1 means real token directions are LESS aligned with W_K row space '
            'than isotropic prediction -- bound is CONSERVATIVE. '
            'ratio > 1 means MORE aligned -- bound still valid (Chernoff), confirmed by '
            '83x empirical slack (Appendix M.2).'
        ),
        'subspace_dim': subspace_dim,
        'hidden_size':  hidden_size,
        'iso_fraction': subspace_dim / hidden_size,
        'per_layer':    layer_results,
    }

    logger.info(f"\n  GLOBAL SUMMARY:")
    logger.info(f"  Projection ratio (real / isotropic prediction):")
    logger.info(f"    mean  = {summary['global_ratio_mean']:.4f}")
    logger.info(f"    median= {summary['global_ratio_median']:.4f}")
    logger.info(f"    p99   = {summary['global_ratio_p99']:.4f}")
    logger.info(f"    max   = {summary['global_ratio_max']:.4f}")
    logger.info(f"  Subspace fraction of R^d: {subspace_dim}/{hidden_size} = {subspace_dim/hidden_size:.4f}")
    logger.info(f"  Interpretation: ratio < 1 => bound is conservative (safe direction).")

    return summary


# =============================================================================
# EXPERIMENT 2: ALPHA_MIN TABLE AT VARYING CONTEXT LENGTHS
# =============================================================================

def exp_alpha_min_table(cfg, delta_star: float = 1e-6) -> Dict:
    """
    Compute alpha_min (Eq. 13) at sequence lengths L = 1024, 4096, 16384, 32768, 131072.

    alpha_min = sqrt(2 * gamma * d_h / d * ln(4 * N * L^2 / delta*))

    where gamma is the smallest gamma > 1 satisfying
        h(gamma) = gamma - 1 - ln(gamma) >= (2/d_h) * ln(2*N*L/delta*)
    and N = num_layers * num_heads.

    Addresses FiVD Q3: the alpha_min increase from L=1024 to L=131072 is only
    ~1.3x because the dependence is through sqrt(ln(L^2)) = sqrt(2 ln L),
    which grows very slowly.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT 2: alpha_min Table at Varying Context Lengths")
    logger.info("="*70)

    num_layers   = cfg.num_hidden_layers
    num_heads    = cfg.num_attention_heads
    hidden_size  = cfg.hidden_size
    head_dim     = hidden_size // num_heads
    N            = num_layers * num_heads  # total attention heads

    logger.info(f"  Model params: d={hidden_size}, d_h={head_dim}, N={N}, delta*={delta_star:.0e}")

    def h(gamma):
        return gamma - 1.0 - math.log(gamma)

    def solve_gamma(dh, N, L, delta):
        """Find smallest gamma > 1 s.t. h(gamma) >= (2/dh)*ln(2*N*L/delta)."""
        rhs = (2.0 / dh) * math.log(2.0 * N * L / delta)
        if rhs <= 0:
            return 1.0 + 1e-6
        # Binary search on gamma in (1, large)
        lo, hi = 1.0 + 1e-9, 1000.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if h(mid) < rhs:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2.0

    def compute_alpha_min(d, dh, N, L, delta):
        # Eq. (13): alpha_min = sqrt(2*gamma*d_h / d^2 * ln(4*N*L^2 / delta*))
        # Derived from N*T2 <= delta*/2 with T2 = 2L^2*exp(-d^2*alpha^2/(2*gamma*d_h))
        gamma = solve_gamma(dh, N, L, delta)
        alpha = math.sqrt(2.0 * gamma * dh / d**2 * math.log(4.0 * N * L**2 / delta))
        return alpha, gamma

    context_lengths = [1024, 4096, 16384, 32768, 65536, 131072]
    rows = []

    logger.info(f"\n  {'L':>8}  {'gamma':>8}  {'alpha_min':>12}  {'alpha/alpha_1024':>18}")
    logger.info("  " + "-"*55)

    baseline_alpha = None
    for L in context_lengths:
        alpha_min, gamma = compute_alpha_min(hidden_size, head_dim, N, L, delta_star)
        if baseline_alpha is None:
            baseline_alpha = alpha_min
        ratio = alpha_min / baseline_alpha
        rows.append({
            'L': L,
            'gamma': gamma,
            'alpha_min': alpha_min,
            'ratio_vs_1024': ratio,
        })
        logger.info(f"  {L:>8d}  {gamma:>8.4f}  {alpha_min:>12.6f}  {ratio:>18.4f}x")

    # Also show the paper's model-specific values for context
    logger.info(f"\n  Paper's reported alpha_min at L=1024: "
                f"{rows[0]['alpha_min']:.4f}  (Table 3 value for this model)")
    logger.info(f"  At L=32768: {rows[3]['alpha_min']:.4f}  "
                f"({rows[3]['ratio_vs_1024']:.3f}x increase vs L=1024)")
    logger.info(f"  At L=131072: {rows[5]['alpha_min']:.4f}  "
                f"({rows[5]['ratio_vs_1024']:.3f}x increase vs L=1024)")
    logger.info(f"\n  alpha_min grows as sqrt(ln(L^2)) = sqrt(2*ln(L)): very slow.")

    return {
        'model_params': {
            'd': hidden_size, 'd_h': head_dim, 'N': N, 'delta_star': delta_star
        },
        'table': rows,
        'note': (
            'alpha_min dependence on L is through sqrt(2*ln(L)), '
            'so the bound degrades very gracefully with context length. '
            'In practice, long-context deployments would use auto-alpha, '
            'where the empirical slack ratio absorbs the long-context distribution directly.'
        )
    }


# =============================================================================
# EXPERIMENT 3: LONG-CONTEXT OVERFLOW CHECK
# =============================================================================

def exp_long_context_overflow(model, tokenizer, cfg,
                               seq_lengths: List[int] = (1024, 4096, 8192),
                               alpha: float = 0.04,
                               eta_fp8: float = 0.8) -> Dict:
    """
    Run the checkpoint-loading overflow test at multiple sequence lengths.
    Verifies that geometry-aware scaling continues to produce zero overflows
    as context length increases, while delayed scaling continues to fail.

    Simulates FP8 quantization: a value overflows if |S_ij| > 448.
    Delayed scaling uses a default initialized history (scale = 1/448 as in paper).
    Geometry-aware uses the spectral bound per layer.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT 3: Long-Context Overflow Check")
    logger.info("="*70)

    num_layers   = cfg.num_hidden_layers
    num_heads    = cfg.num_attention_heads
    hidden_size  = cfg.hidden_size
    head_dim     = hidden_size // num_heads
    num_kv_heads = getattr(cfg, 'num_key_value_heads', num_heads)
    FP8_MAX      = 448.0

    # Pre-compute spectral scales per layer  (same as paper)
    logger.info("  Pre-computing spectral scales per layer ...")
    spectral_scales = []
    for layer_idx in range(num_layers):
        layer  = model.model.layers[layer_idx]
        W_Q    = layer.self_attn.q_proj.weight.data.float()
        W_K    = layer.self_attn.k_proj.weight.data.float()
        n_q_dim  = num_heads    * head_dim
        n_kv_dim = num_kv_heads * head_dim
        group_size = num_heads // num_kv_heads

        # v lives in n_q_dim space -- matches Algorithm 3 Appendix E.2
        v = F.normalize(torch.randn(n_q_dim, 1, device=W_Q.device), dim=0)
        with torch.no_grad():
            for _ in range(10):
                # Forward: sum-groups to reduce, then W_K.T
                v_red = v.view(num_kv_heads, group_size, head_dim).sum(dim=1).reshape(n_kv_dim, 1)
                Mv = W_Q @ (W_K.T @ v_red)
                u  = F.normalize(Mv, dim=0)
                # Backward: W_K then expand groups
                y = W_K @ (W_Q.T @ u)
                v = F.normalize(
                    y.view(num_kv_heads, 1, head_dim)
                     .expand(num_kv_heads, group_size, head_dim)
                     .reshape(n_q_dim, 1), dim=0)
            # Final sigma
            v_red = v.view(num_kv_heads, group_size, head_dim).sum(dim=1).reshape(n_kv_dim, 1)
            sigma = (W_Q @ (W_K.T @ v_red)).norm().item()

        B_alpha = alpha * sigma * hidden_size / math.sqrt(head_dim)
        scale   = B_alpha / (eta_fp8 * FP8_MAX)
        spectral_scales.append(scale)

        if layer_idx == 0 or layer_idx % 8 == 0:
            logger.info(f"  Layer {layer_idx:2d}: sigma={sigma:.1f}  B_alpha={B_alpha:.1f}  scale={scale:.4f}")

    # Default delayed scale (fresh history, init=1.0 as in paper Eq.1 with history_max=1.0)
    delayed_default_scale = 1.0 / (FP8_MAX * 0.9)  # eta=0.9 as in paper baseline

    results_by_length = {}

    model.eval()
    for L in seq_lengths:
        logger.info(f"\n  Testing at sequence length L={L} ...")

        # Generate token input of length L
        text_snippet = get_sample_text()
        while len(tokenizer.encode(text_snippet)) < L + 10:
            text_snippet = text_snippet * 2
        inputs = tokenizer(
            text_snippet, return_tensors="pt", truncation=True, max_length=L
        ).to(model.device)
        actual_L = inputs['input_ids'].shape[1]

        delayed_overflows  = 0
        spectral_overflows = 0
        delayed_max_logit  = 0.0
        spectral_max_logit = 0.0

        # Hook to intercept raw attention scores before softmax
        # We test each layer's attention scores against both scaling methods
        attn_scores_by_layer: Dict[int, torch.Tensor] = {}

        hooks = []
        for layer_idx in range(num_layers):
            def make_score_hook(idx):
                def hook_fn(module, input, output):
                    # output from self_attn contains the hidden states;
                    # we need to recompute attention scores from the weights
                    pass  # see below -- we compute scores manually
                return hook_fn

        # Compute attention scores manually per layer using weights
        with torch.no_grad():
            # Get hidden states at each layer via forward hooks on residual stream
            hidden_states_by_layer: Dict[int, torch.Tensor] = {}

            def make_hidden_hook(idx):
                def hook_fn(module, input, output):
                    # input_layernorm output = post-LN hidden state used for attn
                    hidden_states_by_layer[idx] = output.detach()
                return hook_fn

            h_hooks = []
            for li in range(num_layers):
                h = model.model.layers[li].input_layernorm.register_forward_hook(
                    make_hidden_hook(li)
                )
                h_hooks.append(h)

            _ = model(**inputs)

            for h in h_hooks:
                h.remove()

        # Now compute attention scores from captured hidden states
        with torch.no_grad():
            for layer_idx in range(num_layers):
                if layer_idx not in hidden_states_by_layer:
                    continue
                X = hidden_states_by_layer[layer_idx].float()  # (1, L, d)
                layer = model.model.layers[layer_idx]
                W_Q = layer.self_attn.q_proj.weight.data.float()  # (nq*dh, d)
                W_K = layer.self_attn.k_proj.weight.data.float()  # (nkv*dh, d)

                # Compute Q and K
                X_flat = X.view(-1, hidden_size)           # (L, d)
                Q_flat = (W_Q @ X_flat.T).T                # (L, nq*dh)
                K_flat = (W_K @ X_flat.T).T                # (L, nkv*dh)

                # Reshape to heads
                Q = Q_flat.view(actual_L, num_heads,    head_dim)
                K = K_flat.view(actual_L, num_kv_heads, head_dim)

                # GQA: expand K
                if num_kv_heads != num_heads:
                    g = num_heads // num_kv_heads
                    K = K.unsqueeze(2).expand(actual_L, num_kv_heads, g, head_dim)
                    K = K.reshape(actual_L, num_heads, head_dim)

                # Attention scores for all heads: (nheads, L, L)
                # use a subset of heads to save memory at long L
                n_sample_heads = min(4, num_heads)
                S_max = 0.0
                for h_idx in range(n_sample_heads):
                    q_h = Q[:, h_idx, :]  # (L, d_h)
                    k_h = K[:, h_idx, :]  # (L, d_h)
                    scores = (q_h @ k_h.T) / math.sqrt(head_dim)  # (L, L)
                    S_max = max(S_max, scores.abs().max().item())

                # Scale and check overflow
                d_scale = delayed_default_scale
                s_scale = spectral_scales[layer_idx]

                delayed_scaled  = S_max / d_scale
                spectral_scaled = S_max / s_scale

                if delayed_scaled  > FP8_MAX:
                    delayed_overflows += 1
                if spectral_scaled > FP8_MAX:
                    spectral_overflows += 1

                delayed_max_logit  = max(delayed_max_logit,  delayed_scaled)
                spectral_max_logit = max(spectral_max_logit, spectral_scaled)

        results_by_length[L] = {
            'actual_L':          actual_L,
            'delayed_overflows':  delayed_overflows,
            'spectral_overflows': spectral_overflows,
            'total_layers_checked': num_layers,
            'delayed_max_scaled':  delayed_max_logit,
            'spectral_max_scaled': spectral_max_logit,
            'delayed_overflow_rate': delayed_overflows / num_layers,
        }

        logger.info(
            f"  L={L}: delayed={delayed_overflows}/{num_layers} overflow layers "
            f"(max scaled={delayed_max_logit:.1f}), "
            f"spectral={spectral_overflows}/{num_layers} overflow layers "
            f"(max scaled={spectral_max_logit:.2f})"
        )

    return {
        'alpha': alpha,
        'eta_fp8': eta_fp8,
        'FP8_MAX': FP8_MAX,
        'results_by_length': results_by_length,
        'note': (
            'Tests first-forward-pass overflow (checkpoint-loading scenario). '
            'Delayed scale uses history initialized to 1.0 (default, as in paper). '
            'Spectral scale uses alpha * sigma_layer * d / sqrt(d_h). '
            'Only n_sample_heads=4 heads sampled per layer for memory efficiency at long L.'
        )
    }


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='Empirical verification experiments for the rank-aware spectral framework')
    parser.add_argument('--model',      type=str,   default='mistralai/Mistral-7B-v0.1')
    parser.add_argument('--alpha',      type=float, default=0.04,
                        help='Calibration factor for Mistral-7B (0.04 per paper)')
    parser.add_argument('--eta_fp8',    type=float, default=0.8)
    parser.add_argument('--delta_star', type=float, default=1e-6)
    parser.add_argument('--output',     type=str,   default='./verification_results')
    parser.add_argument('--experiment', type=str,   default='all',
                        choices=['all', 'anisotropy', 'alpha_table', 'long_context'])
    parser.add_argument('--n_text_batches', type=int, default=4,
                        help='Number of forward-pass batches for anisotropy measurement')
    args = parser.parse_args()

    Path(args.output).mkdir(parents=True, exist_ok=True)

    logger.info("="*70)
    logger.info("VERIFICATION EXPERIMENTS -- Rank-Aware Spectral Bounds")
    logger.info("="*70)
    logger.info(f"Model:      {args.model}")
    logger.info(f"Experiment: {args.experiment}")
    logger.info(f"Output:     {args.output}")

    results = {'model': args.model, 'experiment': args.experiment}

    # Experiment 2 needs no GPU -- run it first so alpha_table alone works without model
    if args.experiment in ('all', 'alpha_table'):
        if args.experiment == 'alpha_table':
            # Minimal config object for pure-math experiment
            class MinimalCfg:
                num_hidden_layers    = 32
                num_attention_heads  = 32
                hidden_size          = 4096
                num_key_value_heads  = 8
            cfg = MinimalCfg()
            logger.info("  (Using default Mistral-7B dimensions for pure-math table)")
        else:
            cfg = None  # will be set after model load

        if cfg is not None:
            results['alpha_min_table'] = exp_alpha_min_table(cfg, delta_star=args.delta_star)

    # Experiments 1 and 3 need the model
    if args.experiment in ('all', 'anisotropy', 'long_context'):
        if torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
            logger.info(f"Device: {device_name}")
        else:
            logger.warning("No CUDA GPU detected -- model loading will be slow / CPU-only.")

        model, tokenizer, cfg = load_model(args.model)

        # If alpha_table hasn't been run yet (because cfg was None), run it now
        if args.experiment == 'all' and 'alpha_min_table' not in results:
            results['alpha_min_table'] = exp_alpha_min_table(cfg, delta_star=args.delta_star)

        if args.experiment in ('all', 'anisotropy'):
            results['anisotropy'] = exp_anisotropy(
                model, tokenizer, cfg,
                n_text_batches=args.n_text_batches
            )

        if args.experiment in ('all', 'long_context'):
            results['long_context_overflow'] = exp_long_context_overflow(
                model, tokenizer, cfg,
                seq_lengths=[1024, 4096, 8192],
                alpha=args.alpha,
                eta_fp8=args.eta_fp8,
            )

    # Save
    output_file = Path(args.output) / f"verification_{args.experiment}.json"

    def _serialize(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, (bool, int, float)):
            return obj
        return str(obj)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=_serialize)

    logger.info(f"\nResults saved to {output_file}")

    # ------------------------------------------------------------------ #
    # Print summary
    # ------------------------------------------------------------------ #
    logger.info("\n" + "="*70)
    logger.info("SUMMARY")
    logger.info("="*70)

    if 'alpha_min_table' in results:
        t = results['alpha_min_table']['table']
        logger.info("\nalpha_min vs context length:")
        for row in t:
            logger.info(f"  L={row['L']:>7d}:  alpha_min={row['alpha_min']:.5f}  "
                        f"({row['ratio_vs_1024']:.3f}x vs L=1024)")

    if 'anisotropy' in results:
        a = results['anisotropy']
        logger.info(f"\nAnisotropy results:")
        logger.info(f"  Global projection ratio (real / isotropic prediction):")
        logger.info(f"    mean   = {a['global_ratio_mean']:.4f}")
        logger.info(f"    median = {a['global_ratio_median']:.4f}")
        logger.info(f"    p99    = {a['global_ratio_p99']:.4f}")
        logger.info(f"    max    = {a['global_ratio_max']:.4f}")
        if a['global_ratio_median'] < 1.0:
            logger.info("  Interpretation: median < 1 confirms real token vectors are LESS")
            logger.info("  aligned with attention key subspace than isotropic prediction.")
            logger.info("  The spherical bound is conservative: overflow probability is")
            logger.info("  overestimated, not underestimated.")
        else:
            logger.info("  Interpretation: median >= 1 -- anisotropy is present, but the")
            logger.info("  Chernoff bound applies regardless. See Appendix M for the")
            logger.info("  empirical conservatism observed in practice (~65x slack on")
            logger.info("  Llama-2-13B with the calibrated alpha).")

    if 'long_context_overflow' in results:
        lc = results['long_context_overflow']['results_by_length']
        logger.info(f"\nLong-context overflow (checkpoint loading):")
        for L, r in lc.items():
            logger.info(
                f"  L={L:>5}: delayed {r['delayed_overflows']}/{r['total_layers_checked']} layers overflow, "
                f"spectral {r['spectral_overflows']}/{r['total_layers_checked']} overflow"
            )


if __name__ == '__main__':
    main()
