#!/usr/bin/env python3
"""
FP8 MMLU fine-tuning experiment on Llama-2-13B (17 STEM subjects).

Compares three FP8 scaling strategies under identical hyperparameters:
  delayed       -- standard history-based delayed scaling
  spectral      -- conservative geometry-aware scaling (alpha from Proposition 3.4)
  spectral_auto -- auto-alpha calibration after a 100-step burn-in

Reproduces Table 5 (training metrics and average MMLU accuracy),
Table 14 (per-subject accuracy), the training-loss curves figure, and the
auto-alpha calibration statistics in the Appendix.

USAGE:
    # 10000-step camera-ready run (matches mmlu_llama2_13b_10k.json reference)
    python fp8_mmlu_finetune.py --mode all --steps 10000 --calib-steps 100 \\
                                --safety-multiplier 1.0

    # Quick smoke test
    python fp8_mmlu_finetune.py --mode spectral_auto --steps 500

NOTE:
    The optimizer state for a 13B model in fp32 AdamW (~104 GB) exceeds a
    141 GB H200 NVL once weights and gradients are also resident. This script
    uses PagedAdamW8bit from bitsandbytes (~26 GB optimizer state) when the
    package is installed, and falls back to torch.optim.AdamW otherwise.
"""

import os
import sys
import json
import math
import time
import random
import argparse
import logging
from pathlib import Path
from typing import Optional, Tuple, Dict, List, Any
from dataclasses import dataclass, field
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
# Camera-ready (10k-step) variant: optimizer state for 13B params under fp32 AdamW
# (~104 GB) exceeds a 141 GB H200 NVL once weights + grads are also resident.
# Switch to PagedAdamW8bit -- drops optimizer state to ~26 GB and uses unified
# memory to absorb transient allocation spikes.
try:
    from bitsandbytes.optim import PagedAdamW8bit as AdamW
    _OPTIMIZER_NAME = "PagedAdamW8bit (bitsandbytes)"
except ImportError:
    from torch.optim import AdamW
    _OPTIMIZER_NAME = "torch.optim.AdamW (fallback; may OOM on 13B+)"
from torch.optim.lr_scheduler import CosineAnnealingLR

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)-8s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Check for dependencies
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.error("transformers not found. Install with: pip install transformers")

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False
    logger.error("datasets not found. Install with: pip install datasets")

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, DelayedScaling
    HAS_TE = True
except ImportError:
    HAS_TE = False
    logger.info("Transformer Engine not available - using FP8 simulation")


# =============================================================================
# CONSTANTS
# =============================================================================

FP8_E4M3_MAX = 448.0
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# =============================================================================
# AUTO-α CALIBRATION PARAMETERS
# =============================================================================

@dataclass
class AutoAlphaConfig:
    """
    Configuration for auto-α calibration.
    
    The key insight: let the data determine α, then add a safety margin.
    
    Algorithm:
    1. During burn-in, collect slack ratios r_t = actual_max / B_max
    2. Compute α_emp = quantile_q(ratios) 
    3. Apply safety multiplier: α_final = α_emp × safety_multiplier
    
    The safety_multiplier (default 3×) provides headroom for:
    - Distribution shift during training
    - Batch-to-batch variance not captured in calibration
    - Tail events beyond the calibration quantile
    
    No arbitrary floor needed—the margin is the safety mechanism.
    """
    # Burn-in steps to absorb transients
    calib_steps: int = 100
    
    # Quantile for empirical α selection (0.9999 = 99.99th percentile)
    quantile: float = 0.9999
    
    # Safety multiplier applied to empirical α
    # 2× = aggressive (higher utilization, less headroom)
    # 3× = balanced (good utilization, reasonable headroom)  
    # 5× = conservative (lower utilization, more headroom)
    safety_multiplier: float = 3.0


# =============================================================================
# FP8 QUANTIZATION SIMULATION
# =============================================================================

def quantize_fp8_e4m3(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Simulate FP8 E4M3 quantization.
    
    E4M3 format: 1 sign bit, 4 exponent bits, 3 mantissa bits
    - Range: ±448
    - Precision: 3 mantissa bits = 8 quantization levels per power of 2
    """
    scaled = x / scale
    clamped = torch.clamp(scaled, -FP8_E4M3_MAX, FP8_E4M3_MAX)
    quantized = torch.round(clamped * 8) / 8
    return quantized * scale


# =============================================================================
# FULL MMLU STEM SUBJECTS (17 subjects, ~2700 training examples)
# =============================================================================

MMLU_STEM_SUBJECTS = [
    # Mathematics (5 subjects)
    "abstract_algebra",
    "college_mathematics",
    "elementary_mathematics",
    "high_school_mathematics",
    "high_school_statistics",
    
    # Physics (3 subjects)
    "astronomy",
    "college_physics",
    "high_school_physics",
    
    # Computer Science (3 subjects)
    "college_computer_science",
    "computer_security",
    "high_school_computer_science",
    
    # Chemistry (2 subjects)
    "college_chemistry",
    "high_school_chemistry",
    
    # Biology (2 subjects)
    "college_biology",
    "high_school_biology",
    
    # Engineering (2 subjects)
    "electrical_engineering",
    "machine_learning",
]


# =============================================================================
# ROTARY POSITIONAL EMBEDDINGS (RoPE)
# =============================================================================

class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding for Llama."""
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        self._build_cache(max_seq_len)
    
    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('cos_cached', emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer('sin_cached', emb.sin()[None, None, :, :], persistent=False)
    
    def forward(self, x: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(x.dtype)
        )


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, 
                          cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# =============================================================================
# SPECTRAL TRACKER WITH CALIBRATION SUPPORT
# =============================================================================

class InteractionSpectralTracker(nn.Module):
    """
    Track spectral norm of M = W_Q @ W_K.T via power iteration.
    Extended to support auto-α calibration.
    
    Note on DDP: In Distributed Data Parallel settings, the persistent vectors
    (u, v) may diverge across GPUs. For strict theoretical correctness, consider
    synchronizing these vectors periodically using all_reduce. In practice, the
    local approximation is usually acceptable since singular vectors converge
    to similar directions across batches.
    """
    
    def __init__(self, dim: int, n_iter: int = 1, ema_decay: float = 0.0):
        super().__init__()
        self.dim = dim
        self.n_iter = n_iter
        self.ema_decay = ema_decay
        
        self.register_buffer('u', F.normalize(torch.randn(dim, 1), dim=0))
        self.register_buffer('v', F.normalize(torch.randn(dim, 1), dim=0))
        self.register_buffer('sigma_ema', torch.tensor(0.0))
        self.register_buffer('initialized', torch.tensor(False))
        self.sigma = None
    
    @torch.no_grad()
    def update(self, W_Q: torch.Tensor, W_K: torch.Tensor) -> torch.Tensor:
        """Standard MHA: W_Q and W_K have same dimensions."""
        device = W_Q.device
        W_Q = W_Q.float()
        W_K = W_K.float()
        u = self.u.to(device).float()
        v = self.v.to(device).float()
        
        for _ in range(self.n_iter):
            Mv = W_Q @ (W_K.T @ v)
            u_new = F.normalize(Mv, dim=0)
            MTu = W_K @ (W_Q.T @ u_new)
            v_new = F.normalize(MTu, dim=0)
            u, v = u_new, v_new
        
        self.u.data.copy_(u)
        self.v.data.copy_(v)
        
        Mv = W_Q @ (W_K.T @ v)
        sigma_raw = Mv.norm()
        
        if self.ema_decay == 0:
            self.sigma = sigma_raw
            return self.sigma
        
        if not self.initialized:
            self.sigma_ema.data.copy_(sigma_raw)
            self.initialized.fill_(True)
        else:
            self.sigma_ema.data.copy_(self.ema_decay * self.sigma_ema + (1 - self.ema_decay) * sigma_raw)
        
        self.sigma = torch.max(sigma_raw, self.sigma_ema)
        return self.sigma
    
    @torch.no_grad()
    def update_implicit_gqa(
        self, 
        W_Q: torch.Tensor,
        W_K: torch.Tensor,
        n_q: int, 
        n_kv: int, 
        d_head: int
    ) -> torch.Tensor:
        """Implicit GQA: avoids materializing expanded W_K."""
        device = W_Q.device
        W_Q = W_Q.float()
        W_K = W_K.float()
        
        n_q_dim = n_q * d_head
        n_kv_dim = n_kv * d_head
        
        if self.u.shape[0] != n_q_dim:
            self.u = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
            self.v = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        
        u = self.u.to(device).float()
        v = self.v.to(device).float()
        
        group_size = n_q // n_kv
        
        for _ in range(self.n_iter):
            v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
            v_reduced = v_grouped.reshape(n_kv_dim, 1)
            z = W_K.T @ v_reduced
            Mv = W_Q @ z
            u_new = F.normalize(Mv, dim=0)
            
            z_back = W_Q.T @ u_new
            y = W_K @ z_back
            y_grouped = y.view(n_kv, 1, d_head)
            v_expanded = y_grouped.expand(n_kv, group_size, d_head).reshape(n_q_dim, 1)
            v_new = F.normalize(v_expanded, dim=0)
            
            u, v = u_new, v_new
        
        self.u.data.copy_(u)
        self.v.data.copy_(v)
        
        v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
        v_reduced = v_grouped.reshape(n_kv_dim, 1)
        Mv = W_Q @ (W_K.T @ v_reduced)
        sigma_raw = Mv.norm()
        
        if self.ema_decay == 0:
            self.sigma = sigma_raw
            return self.sigma
        
        if not self.initialized:
            self.sigma_ema.data.copy_(sigma_raw)
            self.initialized.fill_(True)
        else:
            self.sigma_ema.data.copy_(self.ema_decay * self.sigma_ema + (1 - self.ema_decay) * sigma_raw)
        
        self.sigma = torch.max(sigma_raw, self.sigma_ema)
        return self.sigma
    
    @torch.no_grad()
    def warmup(self, W_Q: torch.Tensor, W_K: torch.Tensor, n_iter: int = 5):
        """Run multiple iterations for initialization."""
        device = W_Q.device
        W_Q, W_K = W_Q.float(), W_K.float()
        u = self.u.to(device).float()
        v = self.v.to(device).float()
        
        for _ in range(n_iter):
            Mv = W_Q @ (W_K.T @ v)
            u = F.normalize(Mv, dim=0)
            MTu = W_K @ (W_Q.T @ u)
            v = F.normalize(MTu, dim=0)
        
        self.u.data.copy_(u)
        self.v.data.copy_(v)
        self.sigma = (W_Q @ (W_K.T @ v)).norm()
        return self.sigma
    
    @torch.no_grad()
    def warmup_implicit_gqa(
        self, 
        W_Q: torch.Tensor, 
        W_K: torch.Tensor,
        n_q: int,
        n_kv: int,
        d_head: int,
        n_iter: int = 5
    ):
        """Run multiple iterations for initialization (implicit GQA)."""
        device = W_Q.device
        W_Q, W_K = W_Q.float(), W_K.float()
        
        n_q_dim = n_q * d_head
        n_kv_dim = n_kv * d_head
        group_size = n_q // n_kv
        
        u = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        v = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        
        for _ in range(n_iter):
            v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
            v_reduced = v_grouped.reshape(n_kv_dim, 1)
            Mv = W_Q @ (W_K.T @ v_reduced)
            u = F.normalize(Mv, dim=0)
            
            z_back = W_Q.T @ u
            y = W_K @ z_back
            y_grouped = y.view(n_kv, 1, d_head)
            v_expanded = y_grouped.expand(n_kv, group_size, d_head).reshape(n_q_dim, 1)
            v = F.normalize(v_expanded, dim=0)
        
        self.u = nn.Parameter(u, requires_grad=False)
        self.v = nn.Parameter(v, requires_grad=False)
        
        v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
        v_reduced = v_grouped.reshape(n_kv_dim, 1)
        self.sigma = (W_Q @ (W_K.T @ v_reduced)).norm()
        return self.sigma


# =============================================================================
# SLACK RATIO COLLECTOR FOR AUTO-α (with reservoir sampling)
# =============================================================================

class SlackRatioCollector:
    """
    Collects slack ratios r_t = M_t / B_max during calibration phase.
    
    Uses reservoir sampling when max_samples is set, ensuring bounded memory
    usage for long calibration runs while maintaining statistical validity.
    """
    
    def __init__(self, num_layers: int, max_samples_per_layer: int = 10000):
        self.num_layers = num_layers
        self.max_samples = max_samples_per_layer
        self.ratios: List[List[float]] = [[] for _ in range(num_layers)]
        self.counts: List[int] = [0] * num_layers
        self.is_collecting = False
        self._use_reservoir = True
    
    def start_collection(self):
        """Start collecting slack ratios."""
        self.is_collecting = True
        self.ratios = [[] for _ in range(self.num_layers)]
        self.counts = [0] * self.num_layers
        logger.info("Started slack ratio collection for auto-α calibration")
    
    def stop_collection(self):
        """Stop collecting slack ratios."""
        self.is_collecting = False
        total = sum(len(r) for r in self.ratios)
        total_seen = sum(self.counts)
        if total_seen > total:
            logger.info(f"Stopped collection. Samples: {total} (reservoir sampled from {total_seen})")
        else:
            logger.info(f"Stopped collection. Total samples: {total}")
    
    def record(self, layer_idx: int, actual_max: float, predicted_bound: float):
        """Record a slack ratio for a layer."""
        if not self.is_collecting:
            return
        if predicted_bound <= 0:
            return
            
        ratio = actual_max / predicted_bound
        self.counts[layer_idx] += 1
        n = self.counts[layer_idx]
        
        if self._use_reservoir and len(self.ratios[layer_idx]) >= self.max_samples:
            j = random.randint(0, n - 1)
            if j < self.max_samples:
                self.ratios[layer_idx][j] = ratio
        else:
            self.ratios[layer_idx].append(ratio)
    
    def compute_alpha_emp(self, quantile: float = 0.9999, safety_multiplier: float = 3.0) -> Tuple[float, Dict]:
        """Compute empirical α from collected slack ratios."""
        all_ratios = []
        for layer_ratios in self.ratios:
            all_ratios.extend(layer_ratios)
        
        if not all_ratios:
            logger.warning("No slack ratios collected! Using conservative fallback α=0.03")
            return 0.03, {'error': 'no_samples'}
        
        all_ratios = torch.tensor(all_ratios)
        
        q_value = torch.quantile(all_ratios, quantile).item()
        alpha_final = q_value * safety_multiplier
        
        stats = {
            'num_samples': len(all_ratios),
            'total_observations': sum(self.counts),
            'min_ratio': all_ratios.min().item(),
            'max_ratio': all_ratios.max().item(),
            'mean_ratio': all_ratios.mean().item(),
            'std_ratio': all_ratios.std().item(),
            'median_ratio': all_ratios.median().item(),
            'p90_ratio': torch.quantile(all_ratios, 0.90).item(),
            'p99_ratio': torch.quantile(all_ratios, 0.99).item(),
            'p999_ratio': torch.quantile(all_ratios, 0.999).item(),
            'p9999_ratio': torch.quantile(all_ratios, 0.9999).item(),
            'quantile_used': quantile,
            'quantile_value': q_value,
            'safety_multiplier': safety_multiplier,
            'alpha_final': alpha_final,
        }
        
        return alpha_final, stats


# =============================================================================
# FP8 ATTENTION LAYER WITH AUTO-α SUPPORT
# =============================================================================

class FP8AttentionLayer(nn.Module):
    """FP8 attention with delayed, spectral, or auto-α scaling."""
    
    AMAX_HISTORY_SIZE = 16
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        layer_idx: int = 0,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
        mode: str = 'delayed',
        alpha: float = 0.05,
        eta_fp8: float = 0.8,
        n_iter: int = 1,
        ema_decay: float = 0.0,
        simulate_fp8: bool = True,
        slack_collector: Optional[SlackRatioCollector] = None,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.mode = mode
        self.simulate_fp8 = simulate_fp8
        self.slack_collector = slack_collector
        
        self.alpha = alpha
        self.eta_fp8 = eta_fp8
        self.safe_threshold = eta_fp8 * 448
        self.c_struct = hidden_size / math.sqrt(head_dim)
        
        self.alpha_calibrated = False
        self.alpha_frozen = alpha
        
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        self.rotary_emb = RotaryEmbedding(head_dim, max_seq_len=max_seq_len, base=rope_base)
        
        self.register_buffer('amax_history', torch.ones(self.AMAX_HISTORY_SIZE))
        self.history_idx = 0
        
        if mode in ['spectral', 'spectral_auto']:
            self.tracker = InteractionSpectralTracker(
                num_heads * head_dim,
                n_iter=n_iter, 
                ema_decay=ema_decay
            )
        else:
            self.tracker = None
        
        self.overflow_count = 0
        self.last_actual_max = 0.0
        self.last_scaled_max = 0.0
        self.last_scale = 0.0
        self.last_utilization = 0.0
        self.last_predicted_bound = 0.0
        self._last_sigma = None
    
    def get_spectral_scale(self, use_frozen_alpha: bool = False) -> torch.Tensor:
        """Compute scale factor from spectral norm."""
        W_Q = self.q_proj.weight.data
        W_K = self.k_proj.weight.data
        
        if self.num_kv_heads != self.num_heads:
            sigma = self.tracker.update_implicit_gqa(
                W_Q, W_K,
                self.num_heads, self.num_kv_heads, self.head_dim
            )
        else:
            sigma = self.tracker.update(W_Q, W_K)
        
        self._last_sigma = sigma
        
        alpha = self.alpha_frozen if (use_frozen_alpha and self.alpha_calibrated) else self.alpha
        
        bound = alpha * sigma * self.c_struct
        self.last_predicted_bound = bound.item()
        
        scale = bound / self.safe_threshold
        min_scale = torch.tensor(0.1, device=scale.device, dtype=scale.dtype)
        return torch.max(scale, min_scale)
    
    def get_bmax(self) -> float:
        """Get worst-case bound B_max = σ_QK * c_struct (without α)."""
        if self._last_sigma is not None:
            return (self._last_sigma * self.c_struct).item()
        return 0.0
    
    def get_delayed_scale(self) -> float:
        """Compute scale factor from history buffer."""
        amax = self.amax_history.max().item()
        return max(amax / self.safe_threshold, 1e-12)
    
    def warmup_history(self, target_amax: float = 20.0):
        """Warm up history buffer."""
        self.amax_history.fill_(target_amax)
        self.history_idx = self.AMAX_HISTORY_SIZE
    
    def reset_history(self):
        """Reset history buffer."""
        self.amax_history.fill_(1.0)
        self.history_idx = 0
    
    def set_calibrated_alpha(self, alpha: float):
        """Set the calibrated α value."""
        self.alpha_frozen = alpha
        self.alpha_calibrated = True
        logger.debug(f"Layer {self.layer_idx}: α frozen at {alpha:.4f}")
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        
        if self.mode == 'spectral':
            scale = self.get_spectral_scale(use_frozen_alpha=False)
        elif self.mode == 'spectral_auto':
            scale = self.get_spectral_scale(use_frozen_alpha=self.alpha_calibrated)
        else:
            scale = torch.tensor(self.get_delayed_scale(), device=device)
        
        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)
        
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        cos, sin = self.rotary_emb(V, seq_len)
        Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
        
        if self.num_kv_heads != self.num_heads:
            kv_group_size = self.num_heads // self.num_kv_heads
            K = K.repeat_interleave(kv_group_size, dim=1)
            V = V.repeat_interleave(kv_group_size, dim=1)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        if attention_mask is None:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        else:
            scores = scores + attention_mask
        
        finite_mask = scores != float('-inf')
        if finite_mask.any():
            actual_max = scores.abs().masked_fill(~finite_mask, 0).max()
        else:
            actual_max = torch.tensor(0.0, device=device)
        
        scaled_max = actual_max / scale
        
        self.last_actual_max = actual_max.item()
        self.last_scaled_max = scaled_max.item()
        self.last_scale = scale.item() if isinstance(scale, torch.Tensor) else scale
        self.last_utilization = min(self.last_scaled_max / 448.0 * 100, 100.0)
        
        if self.last_scaled_max > 448:
            self.overflow_count += 1
        
        if self.slack_collector is not None and self.mode == 'spectral_auto':
            bmax = self.get_bmax()
            if bmax > 0:
                self.slack_collector.record(self.layer_idx, self.last_actual_max, bmax)
        
        if self.mode == 'delayed':
            self.amax_history[self.history_idx % self.AMAX_HISTORY_SIZE] = self.last_actual_max
            self.history_idx += 1
        
        if self.simulate_fp8:
            scores_for_quant = scores.clone()
            scores_for_quant = scores_for_quant.masked_fill(~finite_mask, 0)
            quantized_scores = quantize_fp8_e4m3(scores_for_quant, scale)
            scores = quantized_scores.masked_fill(~finite_mask, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn_output)
    
    def warmup_trackers(self, n_iter: int = 5):
        """Initialize spectral tracker."""
        if self.mode not in ['spectral', 'spectral_auto'] or self.tracker is None:
            return
        
        W_Q = self.q_proj.weight.data
        W_K = self.k_proj.weight.data
        
        if self.num_kv_heads != self.num_heads:
            self.tracker.warmup_implicit_gqa(
                W_Q, W_K,
                self.num_heads, self.num_kv_heads, self.head_dim,
                n_iter=n_iter
            )
        else:
            self.tracker.warmup(W_Q, W_K, n_iter=n_iter)


# =============================================================================
# MMLU DATASET - FULL STEM VERSION
# =============================================================================

class MMLUDataset(Dataset):
    """MMLU dataset for fine-tuning with full STEM subjects."""
    
    def __init__(
        self, 
        tokenizer, 
        subjects: List[str],
        split: str = 'dev',
        max_length: int = 512,
        max_examples_per_subject: Optional[int] = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        logger.info(f"Loading MMLU {split} split for {len(subjects)} subjects")
        
        for subject in subjects:
            try:
                ds = load_dataset("cais/mmlu", subject)
                data = ds[split] if split in ds else ds['validation']
                
                count = 0
                for item in data:
                    if max_examples_per_subject and count >= max_examples_per_subject:
                        break
                    
                    question = item['question']
                    choices = item['choices']
                    answer_idx = item['answer']
                    
                    choice_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
                    prompt = f"Question: {question}\n\nChoices:\n{choice_text}\n\nAnswer: {chr(65 + answer_idx)}"
                    
                    self.examples.append({
                        'text': prompt,
                        'subject': subject,
                        'answer': answer_idx,
                    })
                    count += 1
                    
                logger.info(f"  {subject}: {count} examples")
                
            except Exception as e:
                logger.warning(f"  Failed to load {subject}: {e}")
        
        logger.info(f"Total training examples: {len(self.examples)}")
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        encoding = self.tokenizer(
            example['text'],
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': encoding['input_ids'].squeeze(0).clone(),
        }


# =============================================================================
# FP8 MODEL WRAPPER WITH AUTO-α CALIBRATION
# =============================================================================

class FP8LlamaWrapper(nn.Module):
    """Wraps a HuggingFace Llama model with FP8 attention layers."""
    
    def __init__(
        self,
        model,
        config,
        mode: str = 'delayed',
        alpha: float = 0.03,
        eta_fp8: float = 0.8,
        n_iter: int = 1,
        ema_decay: float = 0.0,
        history_init: str = 'warm',
        full_model: bool = True,
        simulate_fp8: bool = True,
        auto_alpha_config: Optional[AutoAlphaConfig] = None,
    ):
        super().__init__()
        
        self.model = model
        self.config = config
        self.mode = mode
        self.history_init = history_init
        self.full_model = full_model
        self.simulate_fp8 = simulate_fp8
        self.auto_alpha_config = auto_alpha_config or AutoAlphaConfig()
        
        num_layers = config.num_hidden_layers
        num_heads = config.num_attention_heads
        hidden_size = config.hidden_size
        head_dim = hidden_size // num_heads
        num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
        rope_base = getattr(config, 'rope_theta', 10000.0)
        
        self.slack_collector = SlackRatioCollector(num_layers) if mode == 'spectral_auto' else None
        
        logger.info(f"Creating FP8 attention layers: mode={mode}, α={alpha}")
        logger.info(f"  {num_layers} layers, {num_heads} Q-heads, {num_kv_heads} KV-heads")
        logger.info(f"  full_model={full_model}, simulate_fp8={simulate_fp8}")
        
        self.fp8_attns = nn.ModuleList()
        
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            
            fp8_attn = FP8AttentionLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                layer_idx=layer_idx,
                rope_base=rope_base,
                mode=mode,
                alpha=alpha,
                eta_fp8=eta_fp8,
                n_iter=n_iter,
                ema_decay=ema_decay,
                simulate_fp8=simulate_fp8,
                slack_collector=self.slack_collector,
            ).to(model.device).to(model.dtype)
            
            fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
            fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
            fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
            fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
            
            if mode in ['spectral', 'spectral_auto']:
                fp8_attn.warmup_trackers(n_iter=10)
            
            if mode == 'delayed':
                if history_init == 'warm':
                    fp8_attn.warmup_history(target_amax=20.0)
                else:
                    fp8_attn.reset_history()
            
            self.fp8_attns.append(fp8_attn)
        
        for layer in model.model.layers:
            for param in layer.self_attn.parameters():
                param.requires_grad = False
        
        self.step_overflow_count = 0
        self.step_utilization = []
        
        self.calibration_complete = False
        self.calibrated_alpha = alpha
        self.calibration_stats = {}
    
    def start_calibration(self):
        """Start collecting slack ratios."""
        if self.mode != 'spectral_auto':
            logger.warning("Calibration only available in spectral_auto mode")
            return
        self.slack_collector.start_collection()
    
    def complete_calibration(self, model_name: str = 'default') -> float:
        """Complete calibration and compute final α."""
        if self.mode != 'spectral_auto':
            return self.calibrated_alpha
        
        self.slack_collector.stop_collection()
        
        alpha_final, stats = self.slack_collector.compute_alpha_emp(
            quantile=self.auto_alpha_config.quantile,
            safety_multiplier=self.auto_alpha_config.safety_multiplier,
        )
        
        conservative_alpha = 0.03
        utilization_factor = conservative_alpha / alpha_final if alpha_final > 0 else 1.0
        
        logger.info(f"\n{'='*60}")
        logger.info("AUTO-α CALIBRATION COMPLETE")
        logger.info(f"{'='*60}")
        logger.info(f"  Samples collected:     {stats.get('num_samples', 0)}")
        logger.info(f"  Slack ratio range:     [{stats.get('min_ratio', 0):.6f}, {stats.get('max_ratio', 0):.6f}]")
        logger.info(f"  Slack ratio mean:      {stats.get('mean_ratio', 0):.6f}")
        logger.info(f"  Slack ratio std:       {stats.get('std_ratio', 0):.6f}")
        logger.info(f"  Slack ratio P99.99:    {stats.get('p9999_ratio', 0):.6f}")
        logger.info(f"  ")
        logger.info(f"  Quantile ({stats.get('quantile_used', 0.9999):.4f}):    {stats.get('quantile_value', 0):.6f}")
        logger.info(f"  Safety multiplier:     {stats.get('safety_multiplier', 0):.1f}×")
        logger.info(f"  α_final:               {alpha_final:.6f}")
        logger.info(f"  ")
        logger.info(f"  Expected utilization:  {utilization_factor:.1f}× improvement over conservative")
        logger.info(f"{'='*60}")
        
        self.calibration_stats = {
            **stats,
            'utilization_factor': utilization_factor,
        }
        
        for attn in self.fp8_attns:
            attn.set_calibrated_alpha(alpha_final)
        
        self.calibration_complete = True
        self.calibrated_alpha = alpha_final
        
        return alpha_final
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """Forward pass using FP8 attention layers."""
        
        self.step_overflow_count = 0
        self.step_utilization = []
        
        hidden_states = self.model.model.embed_tokens(input_ids)
        
        for layer_idx, layer in enumerate(self.model.model.layers):
            normed_hidden = layer.input_layernorm(hidden_states)
            attn_output = self.fp8_attns[layer_idx](normed_hidden)
            
            self.step_overflow_count += self.fp8_attns[layer_idx].overflow_count
            self.step_utilization.append(self.fp8_attns[layer_idx].last_utilization)
            
            self.fp8_attns[layer_idx].overflow_count = 0
            
            hidden_states = hidden_states + attn_output
            
            residual = hidden_states
            hidden_states = layer.post_attention_layernorm(hidden_states)
            hidden_states = layer.mlp(hidden_states) + residual
        
        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            ignore_index = getattr(self.model.config, 'pad_token_id', None)
            if ignore_index is None:
                ignore_index = -100
            
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=ignore_index
            )
        
        return {'loss': loss, 'logits': logits}
    
    def get_statistics(self) -> Dict[str, float]:
        """Get current step statistics."""
        return {
            'overflow_count': self.step_overflow_count,
            'mean_utilization': sum(self.step_utilization) / len(self.step_utilization) if self.step_utilization else 0,
            'max_utilization': max(self.step_utilization) if self.step_utilization else 0,
            'min_utilization': min(self.step_utilization) if self.step_utilization else 0,
        }
    
    def get_trainable_parameters(self):
        """Return trainable parameters."""
        if self.full_model:
            yield from self.model.model.embed_tokens.parameters()
            for layer in self.model.model.layers:
                yield from layer.input_layernorm.parameters()
                yield from layer.post_attention_layernorm.parameters()
                yield from layer.mlp.parameters()
            yield from self.model.model.norm.parameters()
            yield from self.model.lm_head.parameters()
        
        for attn in self.fp8_attns:
            yield from attn.parameters()
    
    def parameters(self):
        return self.get_trainable_parameters()


# =============================================================================
# TRAINING WITH AUTO-α CALIBRATION
# =============================================================================

@dataclass
class TrainingConfig:
    """Training configuration."""
    num_steps: int = 1000
    batch_size: int = 4
    learning_rate: float = 1e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    warmup_steps: int = 100
    log_interval: int = 10
    save_interval: int = 500
    seq_length: int = 512
    calib_steps: int = 100


def train_model(
    model: FP8LlamaWrapper,
    train_dataset: MMLUDataset,
    config: TrainingConfig,
    output_dir: Path,
    mode: str,
    model_name: str = 'default',
) -> Dict[str, Any]:
    """Train the model with optional auto-α calibration."""
    
    logger.info(f"\n{'='*70}")
    logger.info(f"TRAINING: {mode} scaling")
    logger.info(f"{'='*70}")
    logger.info(f"Steps: {config.num_steps}, Batch: {config.batch_size}, LR: {config.learning_rate}")
    logger.info(f"Training examples: {len(train_dataset)}")
    
    if mode == 'spectral_auto':
        logger.info(f"Auto-α calibration: {config.calib_steps} burn-in steps")
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    logger.info(f"Optimizer: {_OPTIMIZER_NAME}")

    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_steps)
    
    model.train()
    
    history = {
        'steps': [],
        'loss': [],
        'overflow_count': [],
        'mean_utilization': [],
    }
    
    total_overflow_steps = 0
    total_overflows = 0
    data_iter = iter(dataloader)
    
    if mode == 'spectral_auto':
        model.start_calibration()
    
    start_time = time.time()
    
    for step in range(config.num_steps):
        if mode == 'spectral_auto' and step == config.calib_steps and not model.calibration_complete:
            model.complete_calibration(model_name)
        
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)
        
        input_ids = batch['input_ids'].cuda()
        labels = batch['labels'].cuda()
        
        outputs = model(input_ids, labels=labels)
        loss = outputs['loss']
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
        optimizer.step()
        scheduler.step()
        
        stats = model.get_statistics()
        
        if stats['overflow_count'] > 0:
            total_overflow_steps += 1
            total_overflows += stats['overflow_count']
        
        history['steps'].append(step)
        history['loss'].append(loss.item())
        history['overflow_count'].append(stats['overflow_count'])
        history['mean_utilization'].append(stats['mean_utilization'])
        
        if step % config.log_interval == 0:
            elapsed = time.time() - start_time
            calib_status = ""
            if mode == 'spectral_auto':
                if step < config.calib_steps:
                    calib_status = " [CALIBRATING]"
                elif step == config.calib_steps:
                    calib_status = f" [α={model.calibrated_alpha:.4f}]"
            
            logger.info(
                f"Step {step:4d} | Loss: {loss.item():.4f} | "
                f"Overflow: {stats['overflow_count']} | "
                f"Util: {stats['mean_utilization']:.1f}% | "
                f"Time: {elapsed:.1f}s{calib_status}"
            )
    
    total_time = time.time() - start_time
    final_loss = sum(history['loss'][-10:]) / 10
    
    if mode == 'spectral_auto' and model.calibration_complete:
        post_calib_util = history['mean_utilization'][config.calib_steps:]
        mean_post_util = sum(post_calib_util) / len(post_calib_util) if post_calib_util else 0
    else:
        mean_post_util = sum(history['mean_utilization']) / len(history['mean_utilization'])
    
    logger.info(f"\nTraining complete:")
    logger.info(f"  Final loss:            {final_loss:.4f}")
    logger.info(f"  Total overflow steps:  {total_overflow_steps}/{config.num_steps}")
    logger.info(f"  Total overflows:       {total_overflows}")
    logger.info(f"  Mean utilization:      {mean_post_util:.1f}%")
    logger.info(f"  Training time:         {total_time:.1f}s")
    
    if mode == 'spectral_auto':
        logger.info(f"  Calibrated α:          {model.calibrated_alpha:.4f}")
    
    return {
        'final_loss': final_loss,
        'total_overflow_steps': total_overflow_steps,
        'total_overflows': total_overflows,
        'training_time': total_time,
        'mean_utilization': mean_post_util,
        'calibrated_alpha': model.calibrated_alpha if mode == 'spectral_auto' else None,
        'calibration_stats': model.calibration_stats if mode == 'spectral_auto' else {},
        'history': history,
    }


# =============================================================================
# EVALUATION
# =============================================================================

def evaluate_mmlu_simple(
    model: FP8LlamaWrapper,
    tokenizer,
    subjects: List[str],
) -> Dict[str, float]:
    """Simple MMLU evaluation."""
    logger.info(f"\nEvaluating on {len(subjects)} MMLU subjects")
    
    model.eval()
    results = {}
    total_correct = 0
    total_count = 0
    
    for subject in subjects:
        try:
            ds = load_dataset("cais/mmlu", subject)
            test_data = ds['test']
            
            correct = 0
            total = 0
            
            with torch.no_grad():
                for item in test_data:
                    question = item['question']
                    choices = item['choices']
                    answer_idx = item['answer']
                    
                    choice_text = "\n".join([f"{chr(65+i)}. {c}" for i, c in enumerate(choices)])
                    prompt = f"Question: {question}\n\nChoices:\n{choice_text}\n\nAnswer:"
                    
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                    
                    outputs = model(inputs['input_ids'])
                    logits = outputs['logits']
                    
                    next_token_logits = logits[0, -1, :]
                    
                    num_choices = len(choices)
                    choice_tokens = [tokenizer.encode(f" {chr(65+i)}", add_special_tokens=False)[-1] for i in range(num_choices)]
                    choice_logits = next_token_logits[choice_tokens]
                    predicted = choice_logits.argmax().item()
                    
                    if predicted == answer_idx:
                        correct += 1
                    total += 1
            
            accuracy = correct / total * 100 if total > 0 else 0
            results[subject] = accuracy
            total_correct += correct
            total_count += total
            logger.info(f"  {subject}: {accuracy:.1f}% ({correct}/{total})")
            
        except Exception as e:
            logger.warning(f"  Failed to evaluate {subject}: {e}")
            results[subject] = 0.0
    
    if total_count > 0:
        results['average'] = total_correct / total_count * 100
        logger.info(f"  OVERALL: {results['average']:.1f}% ({total_correct}/{total_count})")
    
    return results


# =============================================================================
# MAIN EXPERIMENT
# =============================================================================

def run_experiment(args):
    """Run the full MMLU fine-tuning experiment."""
    
    logger.info("="*70)
    logger.info("FP8 MMLU FULL STEM FINE-TUNING EXPERIMENT")
    logger.info("="*70)
    logger.info(f"Model:            {args.model}")
    logger.info(f"Mode:             {args.mode}")
    logger.info(f"Steps:            {args.steps}")
    logger.info(f"Alpha (initial):  {args.alpha}")
    logger.info(f"Calib steps:      {args.calib_steps}")
    logger.info(f"Quantile:         {args.quantile}")
    logger.info(f"Safety mult:      {args.safety_multiplier}×")
    logger.info(f"History init:     {args.history_init}")
    logger.info(f"Full model:       {args.full_model}")
    logger.info(f"Simulate FP8:     {args.simulate_fp8}")
    logger.info(f"Subjects:         {len(MMLU_STEM_SUBJECTS)} STEM subjects")
    logger.info(f"Output:           {args.output}")
    logger.info(f"Device:           {torch.cuda.get_device_name()}")
    logger.info("="*70)
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"\nLoading tokenizer: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load dataset with ALL STEM subjects
    train_dataset = MMLUDataset(
        tokenizer,
        subjects=MMLU_STEM_SUBJECTS,
        split='auxiliary_train',  # Use auxiliary_train for more data
        max_length=args.seq_length,
    )
    
    # Fallback to validation if auxiliary_train doesn't exist
    if len(train_dataset) == 0:
        logger.info("auxiliary_train not available, falling back to validation split")
        train_dataset = MMLUDataset(
            tokenizer,
            subjects=MMLU_STEM_SUBJECTS,
            split='validation',
            max_length=args.seq_length,
        )
    
    train_config = TrainingConfig(
        num_steps=args.steps,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seq_length=args.seq_length,
        log_interval=args.log_interval,
        calib_steps=args.calib_steps,
    )
    
    auto_alpha_config = AutoAlphaConfig(
        calib_steps=args.calib_steps,
        quantile=args.quantile,
        safety_multiplier=args.safety_multiplier,
    )
    
    results = {
        'model': args.model,
        'steps': args.steps,
        'alpha_initial': args.alpha,
        'calib_steps': args.calib_steps,
        'quantile': args.quantile,
        'safety_multiplier': args.safety_multiplier,
        'history_init': args.history_init,
        'full_model': args.full_model,
        'simulate_fp8': args.simulate_fp8,
        'subjects': MMLU_STEM_SUBJECTS,
        'num_training_examples': len(train_dataset),
    }
    
    if args.mode == 'all':
        modes = ['delayed', 'spectral', 'spectral_auto']
    else:
        modes = [args.mode]
    
    for mode in modes:
        logger.info(f"\n{'#'*70}")
        logger.info(f"# MODE: {mode.upper()}")
        logger.info(f"{'#'*70}")
        
        logger.info(f"\nLoading fresh model for {mode} scaling...")
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
            device_map="auto",
        )
        
        if args.full_model:
            base_model.gradient_checkpointing_enable()
            logger.info("Gradient checkpointing enabled")
        
        config = base_model.config
        
        fp8_model = FP8LlamaWrapper(
            base_model,
            config,
            mode=mode,
            alpha=args.alpha,
            eta_fp8=args.eta_fp8,
            history_init=args.history_init,
            full_model=args.full_model,
            simulate_fp8=args.simulate_fp8,
            auto_alpha_config=auto_alpha_config,
        )
        
        if not args.eval_only:
            train_results = train_model(
                fp8_model,
                train_dataset,
                train_config,
                output_dir,
                mode,
                model_name=args.model,
            )
            results[f'{mode}_training'] = train_results
        
        eval_results = evaluate_mmlu_simple(
            fp8_model,
            tokenizer,
            MMLU_STEM_SUBJECTS,
        )
        results[f'{mode}_eval'] = eval_results
        
        del fp8_model
        del base_model
        torch.cuda.empty_cache()
        logger.info(f"GPU memory freed after {mode} mode")
    
    # Summary
    logger.info(f"\n{'='*70}")
    logger.info("SUMMARY: COMPARISON OF SCALING METHODS")
    logger.info(f"{'='*70}")
    
    if not args.eval_only:
        logger.info("\nTraining Results:")
        headers = ['Metric'] + [m.upper() for m in modes]
        logger.info(f"  {headers[0]:<25}" + "".join(f"{h:>15}" for h in headers[1:]))
        logger.info(f"  {'-'*25}" + "-"*15*len(modes))
        
        metrics = ['final_loss', 'total_overflow_steps', 'mean_utilization', 'calibrated_alpha']
        for metric in metrics:
            values = []
            for mode in modes:
                v = results.get(f'{mode}_training', {}).get(metric, 'N/A')
                if isinstance(v, float):
                    values.append(f"{v:.4f}" if metric != 'mean_utilization' else f"{v:.1f}%")
                else:
                    values.append(str(v) if v is not None else 'N/A')
            logger.info(f"  {metric:<25}" + "".join(f"{v:>15}" for v in values))
    
    logger.info("\nMMLU STEM Accuracy (%):")
    logger.info(f"  {'Method':<20} {'Accuracy':>12} {'vs Random':>12}")
    logger.info(f"  {'-'*20} {'-'*12} {'-'*12}")
    
    for mode in modes:
        acc = results.get(f'{mode}_eval', {}).get('average', 0)
        diff = acc - 25.0  # Random baseline
        logger.info(f"  {mode.upper():<20} {acc:>11.1f}% {diff:>+11.1f}%")
    
    results_file = output_dir / 'results_fullstem.json'
    
    def json_serializer(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        return str(obj)
    
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=json_serializer)
    
    logger.info(f"\nResults saved to: {results_file}")
    
    return results


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='FP8 MMLU Full STEM Experiment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Compare all three methods
  python fp8_mmlu_fullstem.py --mode all --steps 3000

  # Quick test with auto-α
  python fp8_mmlu_fullstem.py --mode spectral_auto --steps 500

  # Full training run
  python fp8_mmlu_fullstem.py --mode all --steps 5000 --calib-steps 200
        """
    )
    
    parser.add_argument('--model', type=str, default='meta-llama/Llama-2-13b-hf',
                        help='HuggingFace model name')
    parser.add_argument('--mode', type=str, default='spectral_auto',
                        choices=['delayed', 'spectral', 'spectral_auto', 'all'],
                        help='FP8 scaling mode')
    parser.add_argument('--steps', type=int, default=3000,
                        help='Number of fine-tuning steps')
    parser.add_argument('--batch-size', type=int, default=4,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-5,
                        help='Learning rate')
    parser.add_argument('--seq-length', type=int, default=512,
                        help='Maximum sequence length')
    parser.add_argument('--alpha', type=float, default=0.03,
                        help='Initial/conservative α')
    parser.add_argument('--eta-fp8', type=float, default=0.8,
                        help='FP8 safety margin')
    parser.add_argument('--history-init', type=str, default='fresh',
                        choices=['warm', 'fresh'],
                        help='History buffer initialization')
    parser.add_argument('--calib-steps', type=int, default=100,
                        help='Burn-in steps for auto-α')
    parser.add_argument('--quantile', type=float, default=0.9999,
                        help='Quantile for α selection')
    parser.add_argument('--safety-multiplier', type=float, default=1.0,
                        help='Safety multiplier for α')
    parser.add_argument('--full-model', action='store_true', default=False,
                        help='Train full model')
    parser.add_argument('--attention-only', action='store_true', default=False,
                        help='Only train attention')
    parser.add_argument('--simulate-fp8', action='store_true', default=True,
                        help='Simulate FP8')
    parser.add_argument('--no-simulate-fp8', action='store_true',
                        help='Disable FP8 simulation')
    parser.add_argument('--eval-only', action='store_true',
                        help='Skip training')
    parser.add_argument('--output', type=str, default='./results_mmlu_fullstem',
                        help='Output directory')
    parser.add_argument('--log-interval', type=int, default=10,
                        help='Logging interval')
    
    args = parser.parse_args()
    
    if args.attention_only:
        args.full_model = False
    elif not args.full_model:
        args.full_model = True
    if args.no_simulate_fp8:
        args.simulate_fp8 = False
    
    if not HAS_TRANSFORMERS:
        logger.error("transformers library required")
        sys.exit(1)
    
    if not HAS_DATASETS:
        logger.error("datasets library required")
        sys.exit(1)
    
    run_experiment(args)


if __name__ == '__main__':
    main()
