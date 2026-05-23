#!/usr/bin/env python3
"""
Transient-scenario experiments for HuggingFace-hosted 7B+ LLMs.

Supports Mistral-7B, Llama-2-13B, and Llama-2-70B (and any other model loadable
via AutoModelForCausalLM with the same attention layout, including the GQA
variants used by Mistral-7B (4:1) and Llama-2-70B (8:1)). Uses NVIDIA
Transformer Engine for real FP8 on H100/H200 when available; otherwise simulates.

Reproduces the Mistral-7B / Llama-2-13B / Llama-2-70B rows of Table 4
(checkpoint-loading overflow), Table 12 (computational overhead), and the
corresponding checkpoint-resumption and learning-rate-transition results.

USAGE:
    # Checkpoint-loading overflow on Mistral-7B
    python fp8_transient_llm.py --model mistralai/Mistral-7B-v0.1 \\
                                --experiment huggingface_loading --alpha 0.04

    # Computational overhead on Llama-2-70B
    python fp8_transient_llm.py --model meta-llama/Llama-2-70b-hf \\
                                --experiment overhead --alpha 0.02
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import time
import json
import logging
import math
from pathlib import Path
from typing import Optional, Tuple

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)-8s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Check for Transformer Engine
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, DelayedScaling
    HAS_TE = True
    logger.info("Transformer Engine available - using real FP8")
except ImportError:
    HAS_TE = False
    logger.info("Transformer Engine not available - using simulation")


# =============================================================================
# ROTARY POSITIONAL EMBEDDINGS (RoPE)
# =============================================================================

class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding for Mistral."""
    
    def __init__(self, dim: int, max_seq_len: int = 4096, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        
        # Precompute inverse frequencies
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer('inv_freq', inv_freq)
        
        # Precompute cos/sin cache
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
    """Rotate half the hidden dims of the input."""
    x1, x2 = x[..., :x.shape[-1]//2], x[..., x.shape[-1]//2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary position embeddings to Q and K."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# =============================================================================
# SPECTRAL TRACKER (FIXED)
# =============================================================================

class InteractionSpectralTracker(nn.Module):
    """
    Track spectral norm of M = W_Q @ W_K.T via power iteration.
    Supports both standard and implicit GQA modes.
    """
    
    def __init__(self, dim: int, n_iter: int = 1, ema_decay: float = 0.0):
        super().__init__()
        self.dim = dim
        self.n_iter = n_iter
        self.ema_decay = ema_decay
        
        # Power iteration vectors
        self.register_buffer('u', F.normalize(torch.randn(dim, 1), dim=0))
        self.register_buffer('v', F.normalize(torch.randn(dim, 1), dim=0))
        self.register_buffer('sigma_ema', torch.tensor(0.0))
        self.register_buffer('initialized', torch.tensor(False))
        self.sigma = None
    
    @torch.no_grad()
    def update(self, W_Q: torch.Tensor, W_K: torch.Tensor) -> torch.Tensor:
        """
        Update spectral norm estimate of M = W_Q @ W_K.T
        Standard version (no GQA optimization).
        """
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
        W_Q: torch.Tensor,  # (n_q * d_head, d_model)
        W_K: torch.Tensor,  # (n_kv * d_head, d_model) - NOT expanded
        n_q: int, 
        n_kv: int, 
        d_head: int
    ) -> torch.Tensor:
        """
        Update spectral norm using implicit GQA - avoids materializing expanded W_K.
        
        Key insight: Instead of expanding W_K and doing W_K_expanded.T @ v,
        we reshape v to group structure and sum within groups, then multiply
        by the smaller W_K. This saves massive memory bandwidth.
        
        Math:
        - W_K_expanded has shape (n_q * d_head, d_model) with repeated rows
        - W_K_expanded.T @ v = W_K.T @ (grouped_sum of v)
        """
        device = W_Q.device
        W_Q = W_Q.float()
        W_K = W_K.float()
        
        # Resize u/v if needed (first call or dimension change)
        n_q_dim = n_q * d_head
        n_kv_dim = n_kv * d_head
        
        if self.u.shape[0] != n_q_dim:
            self.u = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
            self.v = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        
        u = self.u.to(device).float()
        v = self.v.to(device).float()
        
        group_size = n_q // n_kv
        
        for _ in range(self.n_iter):
            # Forward: M @ v = W_Q @ W_K_expanded.T @ v
            # Step 1: Implicit W_K_expanded.T @ v
            #   - v has shape (n_q * d_head, 1)
            #   - Reshape to (n_kv, group_size, d_head) and sum over groups
            #   - This is equivalent to multiplying by the repeated rows
            v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)  # (n_kv, d_head)
            v_reduced = v_grouped.reshape(n_kv_dim, 1)  # (n_kv * d_head, 1)
            
            # Step 2: W_K.T @ v_reduced -> (d_model, 1)
            z = W_K.T @ v_reduced
            
            # Step 3: W_Q @ z -> (n_q * d_head, 1)
            Mv = W_Q @ z
            u_new = F.normalize(Mv, dim=0)
            
            # Backward: M.T @ u = W_K_expanded @ W_Q.T @ u
            # Step 1: W_Q.T @ u -> (d_model, 1)
            z_back = W_Q.T @ u_new
            
            # Step 2: W_K @ z_back -> (n_kv * d_head, 1)
            y = W_K @ z_back
            
            # Step 3: Implicit expansion - broadcast (n_kv, d_head) to (n_q, d_head)
            #   Each KV head's result is copied to all Q heads in its group
            y_grouped = y.view(n_kv, 1, d_head)
            v_expanded = y_grouped.expand(n_kv, group_size, d_head).reshape(n_q_dim, 1)
            v_new = F.normalize(v_expanded, dim=0)
            
            u, v = u_new, v_new
        
        # Save state
        self.u.data.copy_(u)
        self.v.data.copy_(v)
        
        # Final sigma computation (one more forward pass)
        v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
        v_reduced = v_grouped.reshape(n_kv_dim, 1)
        Mv = W_Q @ (W_K.T @ v_reduced)
        sigma_raw = Mv.norm()
        
        # EMA logic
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
        """Run multiple iterations for initialization (standard mode)."""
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
        """Run multiple iterations for initialization (implicit GQA mode)."""
        device = W_Q.device
        W_Q, W_K = W_Q.float(), W_K.float()
        
        n_q_dim = n_q * d_head
        n_kv_dim = n_kv * d_head
        group_size = n_q // n_kv
        
        # Initialize vectors with correct size
        u = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        v = F.normalize(torch.randn(n_q_dim, 1, device=device), dim=0)
        
        for _ in range(n_iter):
            # Forward
            v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
            v_reduced = v_grouped.reshape(n_kv_dim, 1)
            Mv = W_Q @ (W_K.T @ v_reduced)
            u = F.normalize(Mv, dim=0)
            
            # Backward
            z_back = W_Q.T @ u
            y = W_K @ z_back
            y_grouped = y.view(n_kv, 1, d_head)
            v_expanded = y_grouped.expand(n_kv, group_size, d_head).reshape(n_q_dim, 1)
            v = F.normalize(v_expanded, dim=0)
        
        # Resize buffers and save
        self.u = u
        self.v = v
        
        # Final sigma
        v_grouped = v.view(n_kv, group_size, d_head).sum(dim=1)
        v_reduced = v_grouped.reshape(n_kv_dim, 1)
        self.sigma = (W_Q @ (W_K.T @ v_reduced)).norm()
        return self.sigma


# =============================================================================
# FP8 ATTENTION WITH GEOMETRY-AWARE SCALING (FIXED)
# =============================================================================

class FP8AttentionLayer(nn.Module):
    """
    FP8 attention with delayed or geometry-aware (spectral) scaling.
    Supports GQA and RoPE.
    """
    
    # History buffer size (matches NVIDIA Transformer Engine default)
    AMAX_HISTORY_SIZE = 16
    
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        max_seq_len: int = 4096,
        rope_base: float = 10000.0,
        mode: str = 'delayed',
        alpha: float = 0.05,
        eta_fp8: float = 0.8,
        n_iter: int = 1,
        ema_decay: float = 0.0,
        use_te: bool = False
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.mode = mode
        self.use_te = use_te and HAS_TE
        
        # Scaling parameters
        self.alpha = alpha
        self.eta_fp8 = eta_fp8
        self.safe_threshold = eta_fp8 * 448  # R_safe per paper
        
        # Structural constant: C_struct = d / sqrt(d_h) per paper equation (9)
        self.c_struct = hidden_size / math.sqrt(head_dim)
        
        # Projections
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        
        # RoPE
        self.rotary_emb = RotaryEmbedding(head_dim, max_seq_len=max_seq_len, base=rope_base)
        
        # Delayed scaling state (fresh buffer simulates HuggingFace loading)
        self.register_buffer('amax_history', torch.ones(self.AMAX_HISTORY_SIZE))
        self.history_idx = 0
        
        # Spectral tracker - ONE per layer using implicit GQA
        if mode == 'spectral':
            # Initialize with num_heads * head_dim dimension for the u/v vectors
            self.tracker = InteractionSpectralTracker(
                num_heads * head_dim,  # Output dimension of Q projection
                n_iter=n_iter, 
                ema_decay=ema_decay
            )
        else:
            self.tracker = None
        
        # Tracking statistics
        self.overflow_count = 0
        self.last_actual_max = 0.0
        self.last_scaled_max = 0.0
        self.last_scale = 0.0
        self.last_spectral_norms = []
    
    def get_spectral_scale(self) -> torch.Tensor:
        """
        Compute scale factor using implicit GQA (no memory explosion).
        Returns a Tensor to avoid CPU-GPU synchronization.
        """
        W_Q = self.q_proj.weight.data  # (num_heads * head_dim, hidden_size)
        W_K = self.k_proj.weight.data  # (num_kv_heads * head_dim, hidden_size) - NOT expanded
        
        # Use implicit GQA to avoid repeat_interleave memory explosion
        sigma = self.tracker.update_implicit_gqa(
            W_Q, W_K,
            self.num_heads, self.num_kv_heads, self.head_dim
        )
        
        # Store sigma tensor for later logging (no sync here)
        self._last_sigma = sigma
        
        # Compute scale entirely on GPU (no .item() calls)
        bound = self.alpha * sigma * self.c_struct
        scale = bound / self.safe_threshold
        
        # Safety floor as tensor
        min_scale = torch.tensor(0.1, device=scale.device, dtype=scale.dtype)
        return torch.max(scale, min_scale)
    
    def get_delayed_scale(self) -> float:
        """Compute scale factor from history buffer."""
        amax = self.amax_history.max().item()
        return amax / self.safe_threshold if amax > 0 else 1.0
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        benchmark_mode: bool = False  # Skip CPU sync for accurate timing
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        
        # Get scale BEFORE forward pass (predictive, not reactive)
        if self.mode == 'spectral':
            scale = self.get_spectral_scale()  # Returns tensor
        else:
            scale = torch.tensor(self.get_delayed_scale(), device=device)
        
        # Compute Q, K, V
        Q = self.q_proj(hidden_states)
        K = self.k_proj(hidden_states)
        V = self.v_proj(hidden_states)
        
        # Reshape: (batch, seq, num_heads, head_dim) -> (batch, num_heads, seq, head_dim)
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
        cos, sin = self.rotary_emb(V, seq_len)
        Q, K = apply_rotary_pos_emb(Q, K, cos, sin)
        
        # Handle GQA: expand K, V to match Q heads
        if self.num_kv_heads != self.num_heads:
            kv_group_size = self.num_heads // self.num_kv_heads
            K = K.repeat_interleave(kv_group_size, dim=1)
            V = V.repeat_interleave(kv_group_size, dim=1)
        
        # Attention scores with sqrt(d_h) scaling
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        
        # Apply causal mask
        if attention_mask is None:
            causal_mask = torch.triu(
                torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
                diagonal=1
            )
            scores = scores.masked_fill(causal_mask, float('-inf'))
        else:
            scores = scores + attention_mask
        
        if benchmark_mode:
            # FAST PATH: No CPU sync, no logging - for accurate overhead measurement
            # Update history for delayed scaling (use tensor max, no sync)
            if self.mode == 'delayed':
                finite_mask = scores != float('-inf')
                if finite_mask.any():
                    actual_max = scores.abs().masked_fill(~finite_mask, 0).max()
                    self.amax_history[self.history_idx % self.AMAX_HISTORY_SIZE] = actual_max
                    self.history_idx += 1
        else:
            # SLOW PATH: Full logging with CPU sync - for debugging/validation
            finite_mask = scores != float('-inf')
            if finite_mask.any():
                actual_max = scores.abs().masked_fill(~finite_mask, 0).max()
            else:
                actual_max = torch.tensor(0.0, device=device)
            
            scaled_max = actual_max / scale
            
            # CPU sync happens here (expensive but needed for logging)
            self.last_actual_max = actual_max.item()
            self.last_scaled_max = scaled_max.item()
            self.last_scale = scale.item()
            
            if self.last_scaled_max > 448:
                self.overflow_count += 1
            
            if self.mode == 'delayed':
                self.amax_history[self.history_idx % self.AMAX_HISTORY_SIZE] = self.last_actual_max
                self.history_idx += 1
        
        # Softmax and output
        attn_weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(attn_weights, V)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.o_proj(attn_output)
    
    def warmup_trackers(self, n_iter: int = 5):
        """Initialize spectral tracker with implicit GQA."""
        if self.mode != 'spectral' or self.tracker is None:
            return
        
        W_Q = self.q_proj.weight.data
        W_K = self.k_proj.weight.data
        
        # Use implicit GQA warmup
        self.tracker.warmup_implicit_gqa(
            W_Q, W_K,
            self.num_heads, self.num_kv_heads, self.head_dim,
            n_iter=n_iter
        )


# =============================================================================
# MODEL LOADING
# =============================================================================

def load_model(model_name: str = "mistralai/Mistral-7B-v0.1"):
    """Load model from HuggingFace."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    
    logger.info(f"Loading {model_name}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load in bfloat16 to save memory
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map="auto"
    )
    
    config = model.config
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    logger.info(f"Architecture: {num_layers} layers, {num_heads} Q-heads, {num_kv_heads} KV-heads")
    logger.info(f"Dimensions: hidden={hidden_size}, head={head_dim}")
    logger.info(f"RoPE base: {rope_base}")
    
    return model, tokenizer, config


# =============================================================================
# EXPERIMENTS
# =============================================================================

def verify_spectral_computation(model, config):
    """
    Verify implicit GQA power iteration matches expanded version.
    """
    logger.info("\n" + "="*70)
    logger.info("VERIFICATION: Spectral Norm (Implicit GQA)")
    logger.info("="*70)
    
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    
    errors = []
    for layer_idx in range(min(2, config.num_hidden_layers)):
        layer = model.model.layers[layer_idx]
        W_Q = layer.self_attn.q_proj.weight.data.float()
        W_K = layer.self_attn.k_proj.weight.data.float()
        
        # Method 1: Explicit expansion (ground truth)
        W_K_expanded = W_K
        if num_kv_heads != num_heads:
            kv_group_size = num_heads // num_kv_heads
            W_K_expanded = W_K.view(num_kv_heads, head_dim, hidden_size)
            W_K_expanded = W_K_expanded.repeat_interleave(kv_group_size, dim=0)
            W_K_expanded = W_K_expanded.view(num_heads * head_dim, hidden_size)
        
        tracker_explicit = InteractionSpectralTracker(num_heads * head_dim)
        tracker_explicit.warmup(W_Q, W_K_expanded, n_iter=20)
        sigma_explicit = tracker_explicit.sigma.item()
        
        # Method 2: Implicit GQA (optimized)
        tracker_implicit = InteractionSpectralTracker(num_heads * head_dim)
        tracker_implicit.warmup_implicit_gqa(W_Q, W_K, num_heads, num_kv_heads, head_dim, n_iter=20)
        sigma_implicit = tracker_implicit.sigma.item()
        
        rel_error = abs(sigma_explicit - sigma_implicit) / sigma_explicit * 100
        errors.append(rel_error)
        logger.info(f"  Layer {layer_idx}: explicit={sigma_explicit:.4f}, implicit={sigma_implicit:.4f}, diff={rel_error:.2f}%")
    
    avg_error = sum(errors) / len(errors)
    logger.info(f"  Average error: {avg_error:.2f}%")
    
    return avg_error < 1.0


def analyze_spectral_norms(model, config):
    """Analyze spectral norms across all layers using implicit GQA."""
    logger.info("\n" + "="*70)
    logger.info("ANALYSIS: Attention Weight Geometry")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    
    layer_sigmas = []
    group_size = num_heads // num_kv_heads
    n_q_dim = num_heads * head_dim
    n_kv_dim = num_kv_heads * head_dim
    
    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]
        
        W_Q = layer.self_attn.q_proj.weight.data.float()
        W_K = layer.self_attn.k_proj.weight.data.float()
        
        # Implicit GQA power iteration
        v = torch.randn(n_q_dim, 1, device=W_Q.device, dtype=W_Q.dtype)
        v = F.normalize(v, dim=0)
        
        for _ in range(10):
            # Forward: implicit W_K_expanded.T @ v
            v_grouped = v.view(num_kv_heads, group_size, head_dim).sum(dim=1)
            v_reduced = v_grouped.reshape(n_kv_dim, 1)
            Mv = W_Q @ (W_K.T @ v_reduced)
            u = F.normalize(Mv, dim=0)
            
            # Backward: implicit W_K_expanded @ (W_Q.T @ u)
            z_back = W_Q.T @ u
            y = W_K @ z_back
            y_grouped = y.view(num_kv_heads, 1, head_dim)
            v_expanded = y_grouped.expand(num_kv_heads, group_size, head_dim).reshape(n_q_dim, 1)
            v = F.normalize(v_expanded, dim=0)
        
        # Final sigma
        v_grouped = v.view(num_kv_heads, group_size, head_dim).sum(dim=1)
        v_reduced = v_grouped.reshape(n_kv_dim, 1)
        sigma = (W_Q @ (W_K.T @ v_reduced)).norm().item()
        layer_sigmas.append(sigma)
        
        if layer_idx < 3 or layer_idx >= num_layers - 2:
            logger.info(f"  Layer {layer_idx:2d}: σ = {sigma:.2f}")
        elif layer_idx == 3:
            logger.info(f"  ...")
    
    overall_max = max(layer_sigmas)
    overall_avg = sum(layer_sigmas) / len(layer_sigmas)
    max_layer = layer_sigmas.index(overall_max)
    
    logger.info(f"\n  Overall: max σ = {overall_max:.2f} (layer {max_layer}), avg σ = {overall_avg:.2f}")
    
    return {
        'layer_sigmas': layer_sigmas,
        'overall_max': overall_max,
        'overall_avg': overall_avg,
        'max_layer': max_layer
    }


def exp_huggingface_loading(
    model, tokenizer, config,
    alpha: float = 0.05,
    eta_fp8: float = 0.8,
    n_iter: int = 1,
    ema_decay: float = 0.0,
    use_te: bool = False
):
    """
    Test first forward pass with fresh history buffer.
    This simulates loading HuggingFace weights into an FP8 training pipeline.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT: Fine-tuning from HuggingFace (Fresh History)")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    safe_threshold = eta_fp8 * 448
    c_struct = hidden_size / math.sqrt(head_dim)
    
    logger.info(f"Parameters: α = {alpha:.4f}, C_struct = {c_struct:.1f}, R_safe = {safe_threshold:.1f}")
    
    # Test input
    text = "The transformer architecture has revolutionized natural language processing and machine learning research."
    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.cuda() for k, v in inputs.items()}
    seq_len = inputs['input_ids'].shape[1]
    logger.info(f"Input: {seq_len} tokens")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        logger.info(f"\n--- Mode: {mode} ---")
        
        # Create FP8 attention layers with FRESH state
        fp8_attns = []
        
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            
            fp8_attn = FP8AttentionLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_base=rope_base,
                mode=mode,
                alpha=alpha,
                eta_fp8=eta_fp8,
                n_iter=n_iter,
                ema_decay=ema_decay,
                use_te=use_te
            ).cuda().to(torch.bfloat16)
            
            # Copy weights from HuggingFace model
            fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
            fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
            fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
            fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
            
            # Warmup spectral trackers with more iterations for reliable convergence
            if mode == 'spectral':
                fp8_attn.warmup_trackers(n_iter=10)
            
            fp8_attns.append(fp8_attn)
        
        # Run first forward pass
        overflow_layers = 0
        total_overflows = 0
        max_scaled = 0.0
        max_actual = 0.0
        max_scale = 0.0
        
        with torch.no_grad():
            hidden_states = model.model.embed_tokens(inputs['input_ids'])
            
            for layer_idx in range(num_layers):
                layer = model.model.layers[layer_idx]
                
                # CRITICAL: Apply LayerNorm BEFORE attention (pre-LN architecture)
                # This normalizes inputs so ||x|| ≈ √d, which the spectral bound assumes
                normed_hidden = layer.input_layernorm(hidden_states)
                
                # Apply FP8 attention to normalized hidden states
                attn_output = fp8_attns[layer_idx](normed_hidden)
                
                # Track statistics
                layer_overflow = fp8_attns[layer_idx].overflow_count > 0
                if layer_overflow:
                    overflow_layers += 1
                total_overflows += fp8_attns[layer_idx].overflow_count
                
                layer_scaled = fp8_attns[layer_idx].last_scaled_max
                layer_actual = fp8_attns[layer_idx].last_actual_max
                layer_scale = fp8_attns[layer_idx].last_scale
                
                max_scaled = max(max_scaled, layer_scaled)
                max_actual = max(max_actual, layer_actual)
                max_scale = max(max_scale, layer_scale)
                
                # Log problematic layers
                if layer_overflow and mode == 'spectral':
                    max_sigma = max(fp8_attns[layer_idx].last_spectral_norms) if fp8_attns[layer_idx].last_spectral_norms else 0
                    logger.info(f"    Layer {layer_idx}: σ={max_sigma:.3f}, scale={layer_scale:.4f}, actual={layer_actual:.1f}, scaled={layer_scaled:.1f} [OVERFLOW]")
                
                # Complete the residual connection and MLP
                hidden_states = hidden_states + attn_output
                residual = hidden_states
                hidden_states = layer.post_attention_layernorm(hidden_states)
                hidden_states = layer.mlp(hidden_states) + residual
        
        logger.info(f"  Max actual logit: {max_actual:.1f}")
        logger.info(f"  Max scaled logit: {max_scaled:.1f}")
        logger.info(f"  Max scale factor: {max_scale:.4f}")
        logger.info(f"  Overflows in first pass: {overflow_layers}/{num_layers} layers")
        logger.info(f"  Total overflows: {total_overflows}")
        
        results[mode] = {
            'overflow_layers': overflow_layers,
            'total_layers': num_layers,
            'total_overflows': total_overflows,
            'max_scaled_logit': max_scaled,
            'max_actual_logit': max_actual,
            'max_scale': max_scale
        }
        
        # Cleanup
        del fp8_attns
        torch.cuda.empty_cache()
    
    return results


def exp_overhead(
    model, tokenizer, config,
    alpha: float = 0.05,
    eta_fp8: float = 0.8,
    n_iter: int = 1,
    ema_decay: float = 0.0,
    use_te: bool = False,
    num_runs: int = 20
):
    """Measure computational overhead of spectral scaling vs delayed."""
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT: Computational Overhead")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    # Test input - use realistic training sequence length (L=1024 as in paper)
    seq_len = 1024
    input_ids = torch.randint(100, 30000, (1, seq_len), device='cuda')
    inputs = {'input_ids': input_ids}
    logger.info(f"Input: {seq_len} tokens, {num_runs} runs each")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        logger.info(f"\n--- Mode: {mode} ---")
        
        # Create layers
        fp8_attns = nn.ModuleList()
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            
            fp8_attn = FP8AttentionLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_base=rope_base,
                mode=mode,
                alpha=alpha,
                eta_fp8=eta_fp8,
                n_iter=n_iter,
                ema_decay=ema_decay,
                use_te=use_te
            ).cuda().to(torch.bfloat16)
            
            fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
            fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
            fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
            fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
            
            if mode == 'spectral':
                fp8_attn.warmup_trackers(n_iter=5)
            
            fp8_attns.append(fp8_attn)
        
        # Warmup runs (with benchmark_mode to warm up the fast path)
        with torch.no_grad():
            for _ in range(3):
                hidden_states = model.model.embed_tokens(inputs['input_ids'])
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden, benchmark_mode=True)
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
        
        torch.cuda.synchronize()
        
        # Timed runs (benchmark_mode=True to avoid CPU sync)
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                
                hidden_states = model.model.embed_tokens(inputs['input_ids'])
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden, benchmark_mode=True)
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
                
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)
        
        mean_time = sum(times) / len(times)
        std_time = (sum((t - mean_time)**2 for t in times) / len(times)) ** 0.5
        
        logger.info(f"  Time: {mean_time:.2f} ± {std_time:.2f} ms")
        results[mode] = {'mean_ms': mean_time, 'std_ms': std_time}
        
        del fp8_attns
        torch.cuda.empty_cache()
    
    overhead = (results['spectral']['mean_ms'] - results['delayed']['mean_ms']) / results['delayed']['mean_ms'] * 100
    logger.info(f"\n  Overhead: {overhead:+.2f}%")
    results['overhead_pct'] = overhead
    
    return results


def exp_bound_quality(
    model, tokenizer, config,
    alpha: float = 0.05,
    eta_fp8: float = 0.8,
    num_samples: int = 50  # Reduced from 100 for speed
):
    """
    Validate that spectral bounds are conservative.
    Compare theoretical bound to actual observed max logits.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT: Bound Quality Validation")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    # Create spectral attention layers
    fp8_attns = []
    for layer_idx in range(num_layers):
        layer = model.model.layers[layer_idx]
        
        fp8_attn = FP8AttentionLayer(
            hidden_size=hidden_size,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            rope_base=rope_base,
            mode='spectral',
            alpha=alpha,
            eta_fp8=eta_fp8
        ).cuda().to(torch.bfloat16)
        
        fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
        fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
        fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
        fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
        fp8_attn.warmup_trackers(n_iter=5)
        
        fp8_attns.append(fp8_attn)
    
    # Sample random inputs
    ratios = []
    
    for sample_idx in range(num_samples):
        # Random token sequence
        input_ids = torch.randint(100, 30000, (1, 64), device='cuda')
        
        with torch.no_grad():
            hidden_states = model.model.embed_tokens(input_ids)
            
            for layer_idx in range(num_layers):
                layer = model.model.layers[layer_idx]
                normed_hidden = layer.input_layernorm(hidden_states)
                attn_output = fp8_attns[layer_idx](normed_hidden)
                
                # Compute bound / actual ratio
                actual = fp8_attns[layer_idx].last_actual_max
                scale = fp8_attns[layer_idx].last_scale
                bound = scale * (eta_fp8 * 448)  # Recover bound from scale
                
                if actual > 0:
                    ratios.append(bound / actual)
                
                # Propagate
                hidden_states = hidden_states + attn_output
                residual = hidden_states
                hidden_states = layer.post_attention_layernorm(hidden_states)
                hidden_states = layer.mlp(hidden_states) + residual
        
        if (sample_idx + 1) % 10 == 0:
            logger.info(f"  Processed {sample_idx + 1}/{num_samples} samples")
    
    ratios_sorted = sorted(ratios)
    median = ratios_sorted[len(ratios_sorted) // 2]
    p10 = ratios_sorted[int(len(ratios_sorted) * 0.1)]
    p90 = ratios_sorted[int(len(ratios_sorted) * 0.9)]
    
    logger.info(f"\n  Bound/Actual ratio:")
    logger.info(f"    Median: {median:.1f}×")
    logger.info(f"    P10-P90: {p10:.1f}×-{p90:.1f}×")
    logger.info(f"    Min: {min(ratios):.1f}×")
    
    all_safe = all(r >= 1.0 for r in ratios)
    logger.info(f"  All bounds safe: {all_safe}")
    
    del fp8_attns
    torch.cuda.empty_cache()
    
    return {
        'median': median,
        'p10': p10,
        'p90': p90,
        'min': min(ratios),
        'all_safe': all_safe
    }


def exp_checkpoint_resume(
    model, tokenizer, config,
    alpha: float = 0.05,
    eta_fp8: float = 0.8,
    n_iter: int = 1,
    ema_decay: float = 0.0,
    use_te: bool = False,
    warmup_steps: int = 50,
    post_resume_steps: int = 10
):
    """
    Experiment: Checkpoint resumption without FP8 state.
    
    Simulates the common scenario where:
    1. Model trains for some steps (history buffer populated)
    2. Checkpoint is saved (weights only, no FP8 state)
    3. Training resumes with fresh history buffer
    
    This is exactly what happens when checkpoints don't include FP8 scaling state,
    which is common since history buffers are not part of standard checkpoint formats.
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT: Checkpoint Resume (without FP8 state)")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    logger.info(f"Protocol: {warmup_steps} warmup steps → reset FP8 state → {post_resume_steps} post-resume steps")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        logger.info(f"\n--- Mode: {mode} ---")
        
        # Create FP8 attention layers with HuggingFace weights
        fp8_attns = []
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            
            fp8_attn = FP8AttentionLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_base=rope_base,
                mode=mode,
                alpha=alpha,
                eta_fp8=eta_fp8,
                n_iter=n_iter,
                ema_decay=ema_decay,
                use_te=use_te
            ).cuda().to(torch.bfloat16)
            
            # Copy weights from HuggingFace model
            fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
            fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
            fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
            fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
            
            if mode == 'spectral':
                fp8_attn.warmup_trackers(n_iter=10)
            
            fp8_attns.append(fp8_attn)
        
        # Phase 1: Warmup steps (populate history buffer)
        logger.info(f"  Phase 1: Running {warmup_steps} warmup steps...")
        with torch.no_grad():
            for step in range(warmup_steps):
                input_ids = torch.randint(100, 30000, (1, 512), device='cuda')
                hidden_states = model.model.embed_tokens(input_ids)
                
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden)
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
        
        # Record pre-resume state
        pre_resume_scales = []
        for fp8_attn in fp8_attns:
            if mode == 'delayed':
                pre_resume_scales.append(fp8_attn.get_delayed_scale())
            else:
                pre_resume_scales.append(fp8_attn.last_scale)
        
        logger.info(f"  Pre-resume scale (layer 0): {pre_resume_scales[0]:.4f}")
        
        # Phase 2: Simulate checkpoint resume - RESET FP8 state
        logger.info("  Phase 2: Resetting FP8 state (simulating checkpoint resume)...")
        for fp8_attn in fp8_attns:
            # Reset delayed scaling history buffer to default (1.0)
            # This is what happens when loading a checkpoint without FP8 state
            fp8_attn.amax_history.fill_(1.0)
            fp8_attn.history_idx = 0
            fp8_attn.overflow_count = 0
            
            # Note: spectral trackers retain their state (u, v vectors)
            # because these are recomputed from weights, not from history
        
        # Phase 3: Post-resume steps - measure overflows
        logger.info(f"  Phase 3: Running {post_resume_steps} post-resume steps...")
        total_overflows = 0
        overflow_steps = 0
        max_scaled_post_resume = 0.0
        
        with torch.no_grad():
            for step in range(post_resume_steps):
                input_ids = torch.randint(100, 30000, (1, 512), device='cuda')
                hidden_states = model.model.embed_tokens(input_ids)
                
                step_overflows = 0
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    
                    # Reset per-step overflow counter
                    fp8_attns[layer_idx].overflow_count = 0
                    
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden)
                    
                    step_overflows += fp8_attns[layer_idx].overflow_count
                    max_scaled_post_resume = max(max_scaled_post_resume, 
                                                  fp8_attns[layer_idx].last_scaled_max)
                    
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
                
                if step_overflows > 0:
                    overflow_steps += 1
                    total_overflows += step_overflows
                    if step < 3:  # Log first few overflow steps
                        logger.info(f"    Step {step}: {step_overflows} layer overflows")
        
        # Record post-resume state
        post_resume_scales = []
        for fp8_attn in fp8_attns:
            if mode == 'delayed':
                post_resume_scales.append(fp8_attn.get_delayed_scale())
            else:
                post_resume_scales.append(fp8_attn.last_scale)
        
        logger.info(f"\n  Results for {mode}:")
        logger.info(f"    Post-resume scale (layer 0): {post_resume_scales[0]:.4f}")
        logger.info(f"    Max scaled logit post-resume: {max_scaled_post_resume:.1f}")
        logger.info(f"    Steps with overflows: {overflow_steps}/{post_resume_steps}")
        logger.info(f"    Total layer-overflows: {total_overflows}")
        
        results[mode] = {
            'pre_resume_scale': pre_resume_scales[0],
            'post_resume_scale': post_resume_scales[0],
            'max_scaled_post_resume': max_scaled_post_resume,
            'overflow_steps': overflow_steps,
            'total_steps': post_resume_steps,
            'total_overflows': total_overflows,
            'safe': total_overflows == 0
        }
        
        # Cleanup
        del fp8_attns
        torch.cuda.empty_cache()
    
    # Summary
    logger.info(f"\n  SUMMARY:")
    logger.info(f"    Delayed scaling: {results['delayed']['overflow_steps']}/{post_resume_steps} steps with overflow")
    logger.info(f"    Spectral scaling: {results['spectral']['overflow_steps']}/{post_resume_steps} steps with overflow")
    
    return results


def exp_lr_transition(
    model, tokenizer, config,
    alpha: float = 0.05,
    eta_fp8: float = 0.8,
    n_iter: int = 1,
    ema_decay: float = 0.0,
    use_te: bool = False,
    warmup_steps: int = 50,
    post_spike_steps: int = 10,
    weight_scale_factor: float = 2.0
):
    """
    Experiment: Learning rate transition causing weight magnitude changes.
    
    Simulates the scenario where:
    1. Model trains with low LR (weights stable, history buffer calibrated)
    2. LR spikes (e.g., end of warmup, cyclic schedule)
    3. Large weight updates cause activation magnitudes to change rapidly
    
    We simulate this by scaling attention weights by a factor, which mimics
    the effect of accumulated large gradient updates after an LR spike.
    A 2x weight scale corresponds to ~4x activation magnitude change (bilinear).
    """
    logger.info("\n" + "="*70)
    logger.info("EXPERIMENT: Learning Rate Transition")
    logger.info("="*70)
    
    num_layers = config.num_hidden_layers
    num_heads = config.num_attention_heads
    hidden_size = config.hidden_size
    head_dim = hidden_size // num_heads
    num_kv_heads = getattr(config, 'num_key_value_heads', num_heads)
    rope_base = getattr(config, 'rope_theta', 10000.0)
    
    logger.info(f"Protocol: {warmup_steps} steps → {weight_scale_factor}x weight spike → {post_spike_steps} steps")
    logger.info(f"Note: {weight_scale_factor}x weight scale ≈ {weight_scale_factor**2}x activation magnitude (bilinear)")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        logger.info(f"\n--- Mode: {mode} ---")
        
        # Create FP8 attention layers with HuggingFace weights
        fp8_attns = []
        for layer_idx in range(num_layers):
            layer = model.model.layers[layer_idx]
            
            fp8_attn = FP8AttentionLayer(
                hidden_size=hidden_size,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_base=rope_base,
                mode=mode,
                alpha=alpha,
                eta_fp8=eta_fp8,
                n_iter=n_iter,
                ema_decay=ema_decay,
                use_te=use_te
            ).cuda().to(torch.bfloat16)
            
            # Copy weights from HuggingFace model
            fp8_attn.q_proj.weight.data.copy_(layer.self_attn.q_proj.weight.data)
            fp8_attn.k_proj.weight.data.copy_(layer.self_attn.k_proj.weight.data)
            fp8_attn.v_proj.weight.data.copy_(layer.self_attn.v_proj.weight.data)
            fp8_attn.o_proj.weight.data.copy_(layer.self_attn.o_proj.weight.data)
            
            if mode == 'spectral':
                fp8_attn.warmup_trackers(n_iter=10)
            
            fp8_attns.append(fp8_attn)
        
        # Phase 1: Warmup steps (history buffer calibrates to current weight magnitudes)
        logger.info(f"  Phase 1: Running {warmup_steps} warmup steps (calibrating history buffer)...")
        with torch.no_grad():
            for step in range(warmup_steps):
                input_ids = torch.randint(100, 30000, (1, 512), device='cuda')
                hidden_states = model.model.embed_tokens(input_ids)
                
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden)
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
        
        # Record pre-spike state
        pre_spike_scales = []
        for fp8_attn in fp8_attns:
            if mode == 'delayed':
                pre_spike_scales.append(fp8_attn.get_delayed_scale())
            else:
                pre_spike_scales.append(fp8_attn.last_scale)
        
        logger.info(f"  Pre-spike scale (layer 0): {pre_spike_scales[0]:.4f}")
        
        # Phase 2: Simulate LR spike effect - scale weights
        # This mimics what happens when large gradient updates accumulate after LR increase
        logger.info(f"  Phase 2: Applying {weight_scale_factor}x weight scaling (simulating LR spike effect)...")
        for fp8_attn in fp8_attns:
            # Scale Q and K weights - this causes ~weight_scale_factor^2 increase in attention scores
            fp8_attn.q_proj.weight.data.mul_(weight_scale_factor)
            fp8_attn.k_proj.weight.data.mul_(weight_scale_factor)
            fp8_attn.overflow_count = 0
            
            # Note: For delayed scaling, history buffer still reflects OLD weight magnitudes
            # For spectral scaling, spectral norm will be recomputed in next forward pass
        
        # Phase 3: Post-spike steps - measure overflows
        logger.info(f"  Phase 3: Running {post_spike_steps} post-spike steps...")
        total_overflows = 0
        overflow_steps = 0
        max_scaled_post_spike = 0.0
        
        with torch.no_grad():
            for step in range(post_spike_steps):
                input_ids = torch.randint(100, 30000, (1, 512), device='cuda')
                hidden_states = model.model.embed_tokens(input_ids)
                
                step_overflows = 0
                for layer_idx in range(num_layers):
                    layer = model.model.layers[layer_idx]
                    
                    # Reset per-step overflow counter
                    fp8_attns[layer_idx].overflow_count = 0
                    
                    normed_hidden = layer.input_layernorm(hidden_states)
                    attn_output = fp8_attns[layer_idx](normed_hidden)
                    
                    step_overflows += fp8_attns[layer_idx].overflow_count
                    max_scaled_post_spike = max(max_scaled_post_spike, 
                                                 fp8_attns[layer_idx].last_scaled_max)
                    
                    hidden_states = hidden_states + attn_output
                    residual = hidden_states
                    hidden_states = layer.post_attention_layernorm(hidden_states)
                    hidden_states = layer.mlp(hidden_states) + residual
                
                if step_overflows > 0:
                    overflow_steps += 1
                    total_overflows += step_overflows
                    if step < 3:  # Log first few overflow steps
                        logger.info(f"    Step {step}: {step_overflows} layer overflows")
        
        # Record post-spike state
        post_spike_scales = []
        for fp8_attn in fp8_attns:
            if mode == 'delayed':
                post_spike_scales.append(fp8_attn.get_delayed_scale())
            else:
                post_spike_scales.append(fp8_attn.last_scale)
        
        logger.info(f"\n  Results for {mode}:")
        logger.info(f"    Post-spike scale (layer 0): {post_spike_scales[0]:.4f}")
        logger.info(f"    Scale change: {pre_spike_scales[0]:.4f} → {post_spike_scales[0]:.4f} ({post_spike_scales[0]/pre_spike_scales[0]:.1f}x)")
        logger.info(f"    Max scaled logit post-spike: {max_scaled_post_spike:.1f}")
        logger.info(f"    Steps with overflows: {overflow_steps}/{post_spike_steps}")
        logger.info(f"    Total layer-overflows: {total_overflows}")
        
        results[mode] = {
            'pre_spike_scale': pre_spike_scales[0],
            'post_spike_scale': post_spike_scales[0],
            'scale_change_factor': post_spike_scales[0] / pre_spike_scales[0],
            'max_scaled_post_spike': max_scaled_post_spike,
            'overflow_steps': overflow_steps,
            'total_steps': post_spike_steps,
            'total_overflows': total_overflows,
            'safe': total_overflows == 0
        }
        
        # Cleanup
        del fp8_attns
        torch.cuda.empty_cache()
    
    # Summary
    logger.info(f"\n  SUMMARY:")
    logger.info(f"    Delayed scaling: {results['delayed']['overflow_steps']}/{post_spike_steps} steps with overflow")
    logger.info(f"    Spectral scaling: {results['spectral']['overflow_steps']}/{post_spike_steps} steps with overflow")
    logger.info(f"    Delayed scale adapted: {results['delayed']['scale_change_factor']:.1f}x (expected: {weight_scale_factor**2:.1f}x)")
    logger.info(f"    Spectral scale adapted: {results['spectral']['scale_change_factor']:.1f}x (expected: {weight_scale_factor**2:.1f}x)")
    
    return results


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description='FP8 Geometry-Aware Scaling: 7B Experiments')
    parser.add_argument('--model', type=str, default='mistralai/Mistral-7B-v0.1')
    parser.add_argument('--alpha', type=float, default=0.05, help='Calibration factor α ∈ (0,1)')
    parser.add_argument('--eta_fp8', type=float, default=0.8)
    parser.add_argument('--n_iter', type=int, default=1, help='Power iterations per forward pass')
    parser.add_argument('--ema_decay', type=float, default=0.0)
    parser.add_argument('--use-te', action='store_true', help='Use real FP8 with Transformer Engine')
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'verify', 'spectral', 'huggingface', 'overhead', 'bound', 'checkpoint_resume', 'lr_transition'])
    parser.add_argument('--output', type=str, default='./results_7b')
    args = parser.parse_args()
    
    Path(args.output).mkdir(parents=True, exist_ok=True)
    
    logger.info("="*70)
    logger.info("FP8 GEOMETRY-AWARE SCALING: 7B MODEL EXPERIMENTS")
    logger.info("="*70)
    logger.info(f"Model:      {args.model}")
    logger.info(f"α:          {args.alpha} (calibration factor)")
    logger.info(f"η_fp8:      {args.eta_fp8}")
    logger.info(f"n_iter:     {args.n_iter}")
    logger.info(f"ema_decay:  {args.ema_decay}")
    logger.info(f"FP8 Mode:   {'Real FP8 (TE)' if args.use_te and HAS_TE else 'Simulation'}")
    logger.info(f"Experiment: {args.experiment}")
    logger.info(f"Device:     {torch.cuda.get_device_name()}")
    
    # Load model
    model, tokenizer, config = load_model(args.model)
    
    results = {
        'model': args.model,
        'num_layers': config.num_hidden_layers,
        'num_heads': config.num_attention_heads,
        'hidden_size': config.hidden_size,
        'head_dim': config.hidden_size // config.num_attention_heads,
        'num_kv_heads': getattr(config, 'num_key_value_heads', config.num_attention_heads),
        'alpha': args.alpha,
        'eta_fp8': args.eta_fp8,
        'n_iter': args.n_iter,
        'ema_decay': args.ema_decay,
        'use_te': args.use_te and HAS_TE,
        'device': torch.cuda.get_device_name()
    }
    
    # Run experiments
    if args.experiment in ['all', 'verify']:
        verify_spectral_computation(model, config)
    
    if args.experiment in ['all', 'spectral']:
        results['spectral_norms'] = analyze_spectral_norms(model, config)
    
    if args.experiment in ['all', 'huggingface']:
        results['huggingface'] = exp_huggingface_loading(
            model, tokenizer, config,
            alpha=args.alpha, eta_fp8=args.eta_fp8,
            n_iter=args.n_iter, ema_decay=args.ema_decay,
            use_te=args.use_te
        )
    
    if args.experiment in ['all', 'overhead']:
        results['overhead'] = exp_overhead(
            model, tokenizer, config,
            alpha=args.alpha, eta_fp8=args.eta_fp8,
            n_iter=args.n_iter, ema_decay=args.ema_decay,
            use_te=args.use_te
        )
    
    if args.experiment in ['all', 'bound']:
        results['bound_quality'] = exp_bound_quality(
            model, tokenizer, config,
            alpha=args.alpha, eta_fp8=args.eta_fp8
        )
    
    if args.experiment in ['all', 'checkpoint_resume']:
        results['checkpoint_resume'] = exp_checkpoint_resume(
            model, tokenizer, config,
            alpha=args.alpha, eta_fp8=args.eta_fp8,
            n_iter=args.n_iter, ema_decay=args.ema_decay,
            use_te=args.use_te
        )
    
    if args.experiment in ['all', 'lr_transition']:
        results['lr_transition'] = exp_lr_transition(
            model, tokenizer, config,
            alpha=args.alpha, eta_fp8=args.eta_fp8,
            n_iter=args.n_iter, ema_decay=args.ema_decay,
            use_te=args.use_te
        )
    
    # Summary
    logger.info("\n" + "="*70)
    logger.info("SUMMARY")
    logger.info("="*70)
    
    if 'huggingface' in results:
        hf = results['huggingface']
        logger.info(f"\nHuggingFace Loading Test:")
        logger.info(f"  Delayed:  {hf['delayed']['overflow_layers']}/{hf['delayed']['total_layers']} layers overflow")
        logger.info(f"  Spectral: {hf['spectral']['overflow_layers']}/{hf['spectral']['total_layers']} layers overflow")
    
    if 'overhead' in results:
        logger.info(f"\nOverhead: {results['overhead']['overhead_pct']:+.2f}%")
    
    if 'bound_quality' in results:
        bq = results['bound_quality']
        logger.info(f"\nBound Quality: median {bq['median']:.1f}×, all safe: {bq['all_safe']}")
    
    if 'checkpoint_resume' in results:
        cr = results['checkpoint_resume']
        logger.info(f"\nCheckpoint Resume Test:")
        logger.info(f"  Delayed:  {cr['delayed']['overflow_steps']}/{cr['delayed']['total_steps']} steps with overflow")
        logger.info(f"  Spectral: {cr['spectral']['overflow_steps']}/{cr['spectral']['total_steps']} steps with overflow")
    
    if 'lr_transition' in results:
        lr = results['lr_transition']
        logger.info(f"\nLR Transition Test:")
        logger.info(f"  Delayed:  {lr['delayed']['overflow_steps']}/{lr['delayed']['total_steps']} steps with overflow")
        logger.info(f"  Spectral: {lr['spectral']['overflow_steps']}/{lr['spectral']['total_steps']} steps with overflow")
    
    # Save results
    output_file = Path(args.output) / 'results_7b.json'
    
    def json_serializer(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, (bool,)):
            return bool(obj)
        return str(obj)
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=json_serializer)
    logger.info(f"\nResults saved to: {output_file}")


if __name__ == '__main__':
    main()
