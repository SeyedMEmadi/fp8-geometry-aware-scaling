#!/usr/bin/env python3
"""
Transient-scenario experiments for GPT-2-style architectures.

Reproduces:
  - The weight-spike stress test (Appendix on instantaneous response)
  - Checkpoint-loading overflow at the GPT-2 XL row of Table 4
  - Checkpoint resumption and learning-rate transition results for GPT-2 XL
  - Bound-quality and overhead measurements for GPT-2 XL

USAGE:
    # Spike test (controlled stress test)
    python fp8_transient_gpt2.py --config medium --experiment spike

    # Full experiment suite on all supported configs
    python fp8_transient_gpt2.py --config all --experiment all

    # Customize calibration factor
    python fp8_transient_gpt2.py --config medium --alpha 0.05 --eta_fp8 0.8

    # Real FP8 via NVIDIA Transformer Engine on H100
    python fp8_transient_gpt2.py --config all --experiment all --use-te
"""

import os
import math
import json
import argparse
import time
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# HuggingFace transformers for loading real pretrained models
try:
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Use colorblind-friendly style (with fallback)
try:
    plt.style.use('seaborn-v0_8-colorblind')
except OSError:
    try:
        plt.style.use('seaborn-colorblind')
    except OSError:
        pass  # Use default style if seaborn styles not available


def setup_logging(outdir, config, experiment):
    """Setup logging to both console and file."""
    log_file = f'{outdir}/log_{config}_{experiment}_{int(time.time())}.txt'
    
    # Create formatter
    formatter = logging.Formatter('%(asctime)s | %(message)s', datefmt='%H:%M:%S')
    
    # Setup file handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    
    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    # Setup root logger
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return log_file


def log(msg=""):
    """Log message to both console and file."""
    logging.info(msg)

# =============================================================================
# TRANSFORMER ENGINE IMPORT
# =============================================================================

try:
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import Format, DelayedScaling
    HAS_TE = True
except ImportError:
    HAS_TE = False

# =============================================================================
# CONSTANTS
# =============================================================================

FP8_E4M3_MAX = 448.0
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model configurations (GPT-2 family)
CONFIGS = {
    'small':   {'n_layer': 6,  'n_head': 6,  'n_embd': 384,  'name': 'Small (50M)'},
    'medium':  {'n_layer': 12, 'n_head': 12, 'n_embd': 768,  'name': 'Medium (163M)'},
    'large':   {'n_layer': 24, 'n_head': 16, 'n_embd': 1024, 'name': 'Large (354M)'},
    'xlarge':  {'n_layer': 36, 'n_head': 20, 'n_embd': 1280, 'name': 'XLarge (774M)'},
    'xxlarge': {'n_layer': 48, 'n_head': 25, 'n_embd': 1600, 'name': 'XXLarge (1.5B)'},
}

def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# SPECTRAL NORM TRACKERS (as nn.Module for proper device handling)
# =============================================================================

class NaiveSpectralTracker(nn.Module):
    """Tracks ||W^Q||_2 and ||W^K||_2 separately (naive bound)."""
    
    def __init__(self, d):
        super().__init__()
        # Register as buffers so they move with the model
        self.register_buffer('u_Q', F.normalize(torch.randn(d, 1), dim=0))
        self.register_buffer('u_K', F.normalize(torch.randn(d, 1), dim=0))
        self.sigma_Q = None
        self.sigma_K = None
    
    @torch.no_grad()
    def update(self, W_Q, W_K):
        # Power iteration for W_Q
        v_Q = F.normalize(W_Q @ self.u_Q, dim=0)
        self.u_Q.copy_(F.normalize(W_Q.t() @ v_Q, dim=0))
        self.sigma_Q = (W_Q @ self.u_Q).norm()
        
        # Power iteration for W_K
        v_K = F.normalize(W_K @ self.u_K, dim=0)
        self.u_K.copy_(F.normalize(W_K.t() @ v_K, dim=0))
        self.sigma_K = (W_K @ self.u_K).norm()
        
        return self.sigma_Q * self.sigma_K


class InteractionSpectralTracker(nn.Module):
    """Tracks ||W^Q W^K^T||_2 via implicit power iteration (interaction bound)."""
    
    def __init__(self, d, n_iter=3, ema_decay=0.9):
        super().__init__()
        self.n_iter = n_iter
        self.ema_decay = ema_decay
        # Register as buffers so they move with the model
        self.register_buffer('u', F.normalize(torch.randn(d, 1), dim=0))
        self.register_buffer('v', F.normalize(torch.randn(d, 1), dim=0))
        self.register_buffer('sigma_ema', torch.tensor(0.0))
        self.register_buffer('initialized', torch.tensor(False))
        self.sigma = None
    
    @torch.no_grad()
    def update(self, W_Q, W_K):
        # M = W_Q @ W_K.T
        # Power iteration: v = M @ u / ||M @ u||, u = M.T @ v / ||M.T @ v||
        
        u, v = self.u, self.v
        
        # Run power iterations
        for _ in range(self.n_iter):
            # M @ v = W_Q @ W_K.T @ v = W_Q @ (W_K.T @ v)
            Mv = W_Q @ (W_K.t() @ v)
            u_new = F.normalize(Mv, dim=0)
            
            # M.T @ u = W_K @ W_Q.T @ u = W_K @ (W_Q.T @ u)
            MTu = W_K @ (W_Q.t() @ u_new)
            v_new = F.normalize(MTu, dim=0)
            
            u, v = u_new, v_new
        
        self.u.copy_(u)
        self.v.copy_(v)
        
        # sigma = ||M @ v|| - reuse Mv from last iteration
        sigma_raw = Mv.norm()
        
        # Fast path: no EMA smoothing
        if self.ema_decay == 0:
            self.sigma = sigma_raw
            return self.sigma
        
        # EMA smoothing for stability during training
        if not self.initialized:
            self.sigma_ema.copy_(sigma_raw)
            self.initialized.fill_(True)
        else:
            self.sigma_ema.copy_(self.ema_decay * self.sigma_ema + (1 - self.ema_decay) * sigma_raw)
        
        # Conservative: use max of raw and smoothed
        self.sigma = torch.max(sigma_raw, self.sigma_ema)
        
        return self.sigma


def compute_naive_bound_offline(W_Q, W_K):
    """Compute naive bound ||W^Q||_2 * ||W^K||_2 exactly (for validation)."""
    sigma_Q = torch.linalg.svdvals(W_Q)[0]
    sigma_K = torch.linalg.svdvals(W_K)[0]
    return (sigma_Q * sigma_K).item()


def compute_interaction_bound_offline(W_Q, W_K):
    """Compute interaction bound ||W^Q W^K^T||_2 exactly (for validation)."""
    M = W_Q @ W_K.t()
    sigma = torch.linalg.svdvals(M)[0]
    return sigma.item()


# =============================================================================
# FP8 ATTENTION LAYER
# =============================================================================

class FP8Attention(nn.Module):
    """
    Attention layer with configurable FP8 scaling method.
    
    Modes:
    - 'delayed': Industry standard, uses history buffer
    - 'current': Observes exact max (oracle, not fused-compatible)
    - 'spectral': Our geometry-aware method using interaction bound
    - 'naive': Geometry-aware using naive bound (for comparison)
    """
    
    def __init__(self, n_embd, n_head, mode='delayed', use_te=False,
                 alpha=None, eta_fp8=0.8, n_iter=3, ema_decay=0.9):
        """
        Args:
            n_embd: Model embedding dimension (d)
            n_head: Number of attention heads
            mode: 'delayed' or 'spectral'
            use_te: Whether to use Transformer Engine
            alpha: Calibration factor in (0, 1). If None, defaults to 0.05.
            eta_fp8: Safety margin for FP8 max (default 0.8 means use 80% of 448)
            n_iter: Power iteration steps for spectral norm estimation
            ema_decay: EMA decay for spectral norm tracking
        """
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.mode = mode
        self.use_te = use_te and HAS_TE
        
        # Architecture dimensions
        self.d = n_embd
        self.d_h = self.head_dim
        
        # Calibration factor α ∈ (0, 1)
        # B_alpha = α * B_max, where B_max = ||M||_2 * d / sqrt(d_h)
        if alpha is None:
            alpha = 0.05  # Default: use 5% of worst-case bound
        self.alpha = alpha
        
        # For backward compatibility, compute what eta_conc would have been
        self.sqrt_ratio = math.sqrt(self.d_h / self.d)
        self.eta_conc = alpha / self.sqrt_ratio if self.sqrt_ratio > 0 else alpha
        
        # FP8 safety margin
        self.eta_fp8 = eta_fp8
        
        # Safe threshold = η_fp8 * FP8_MAX
        self.safe_threshold = eta_fp8 * FP8_E4M3_MAX
        
        # Projection layers
        if self.use_te:
            self.c_attn = te.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = te.Linear(n_embd, n_embd, bias=False)
        else:
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
        
        # Delayed scaling history buffer (16 steps)
        self.register_buffer('amax_history', torch.ones(16))
        self.register_buffer('history_ptr', torch.tensor(0))
        
        # Spectral trackers (as nn.Module submodules, will move with model)
        if mode == 'spectral':
            self.tracker = InteractionSpectralTracker(n_embd, n_iter=n_iter, ema_decay=ema_decay)
        elif mode == 'naive':
            self.tracker = NaiveSpectralTracker(n_embd)
        else:
            self.tracker = None
        
        # Structural constant: C_struct = d / √d_h
        self.C_struct = n_embd / math.sqrt(self.head_dim)
        
        # Last forward pass info
        self.last_info = {}
    
    def _get_weights(self):
        """Extract Q, K weight matrices."""
        W = self.c_attn.weight
        W_Q = W[:self.n_embd, :].t()           # (n_embd, n_embd)
        W_K = W[self.n_embd:2*self.n_embd, :].t()
        return W_Q, W_K
    
    def _delayed_scale(self):
        """Delayed scaling: use historical max."""
        # Real FP8 scalers use scale < 1.0 to "zoom in" and maximize precision.
        # This is where overflow happens when history is stale!
        return torch.clamp(self.amax_history.max() / self.safe_threshold, min=1e-12)
    
    def _current_scale(self, actual_max):
        """Current scaling: use exact observed max."""
        # Allow scale < 1.0 for precision maximization
        return torch.clamp(actual_max / self.safe_threshold, min=1e-12)
    
    def _spectral_scale(self, W_Q, W_K):
        """Geometry-aware scaling using interaction bound."""
        sigma = self.tracker.update(W_Q, W_K)
        bound = sigma * self.C_struct
        # Allow scale < 1.0 - spectral bound is large enough that this rarely happens
        scale = torch.clamp((self.alpha * bound) / self.safe_threshold, min=1e-12)
        return scale, bound, sigma
    
    def _naive_scale(self, W_Q, W_K):
        """Geometry-aware scaling using naive bound."""
        sigma = self.tracker.update(W_Q, W_K)
        bound = sigma * self.C_struct
        # Allow scale < 1.0 for consistency
        scale = torch.clamp((self.alpha * bound) / self.safe_threshold, min=1e-12)
        return scale, bound, sigma
    
    def _update_history(self, actual_max):
        """Update history buffer with current observation."""
        ptr = self.history_ptr.item() % 16
        self.amax_history[ptr] = actual_max.detach()
        self.history_ptr.add_(1)
    
    def reset_history(self):
        """Reset history buffer to default."""
        self.amax_history.fill_(1.0)
        self.history_ptr.zero_()
    
    def forward(self, x):
        B, T, C = x.size()
        
        # QKV projection
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        
        # Causal mask
        causal = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        causal = causal.view(1, 1, T, T)
        
        # Compute attention scores (unscaled by FP8 scale)
        scores_unscaled = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        actual_max = scores_unscaled.abs().masked_fill(causal, 0).max()
        
        # Get weight matrices for spectral methods
        W_Q, W_K = self._get_weights()
        
        # Compute scale factor based on method
        bound = None
        sigma = None
        
        if self.mode == 'delayed':
            scale = self._delayed_scale()
        elif self.mode == 'current':
            scale = self._current_scale(actual_max)
        elif self.mode == 'spectral':
            scale, bound, sigma = self._spectral_scale(W_Q, W_K)
        elif self.mode == 'naive':
            scale, bound, sigma = self._naive_scale(W_Q, W_K)
        else:
            scale = torch.tensor(1.0)
        
        # Apply scaling
        scores = scores_unscaled / scale
        scaled_max = scores.abs().masked_fill(causal, 0).max()
        
        # Update history AFTER computing scale (causality!)
        if self.mode == 'delayed':
            self._update_history(actual_max)
        
        # Store info
        self.last_info = {
            'actual_max': actual_max.item(),
            'scaled_max': scaled_max.item(),
            'scale': scale.item() if isinstance(scale, torch.Tensor) else scale,
            'bound': bound.item() if bound is not None else None,
            'sigma': sigma.item() if sigma is not None else None,
            'history_max': self.amax_history.max().item(),
            'is_overflow': scaled_max.item() > FP8_E4M3_MAX,
            'alpha': self.alpha,
            'eta_conc': self.eta_conc,
            'eta_fp8': self.eta_fp8,
        }
        
        # Softmax and output
        scores_masked = scores.masked_fill(causal, float('-inf'))
        attn = F.softmax(scores_masked, dim=-1)
        
        # Check for NaN
        if torch.isnan(attn).any():
            self.last_info['softmax_nan'] = True
        
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.c_proj(out)


# =============================================================================
# GPT MODEL
# =============================================================================

class MLP(nn.Module):
    def __init__(self, n_embd, use_te=False):
        super().__init__()
        if use_te and HAS_TE:
            self.c_fc = te.Linear(n_embd, 4 * n_embd, bias=False)
            self.c_proj = te.Linear(4 * n_embd, n_embd, bias=False)
        else:
            self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)
        self.gelu = nn.GELU()
    
    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    def __init__(self, n_embd, n_head, mode='delayed', use_te=False,
                 alpha=None, eta_fp8=0.8, n_iter=3, ema_decay=0.9):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = FP8Attention(n_embd, n_head, mode=mode, use_te=use_te,
                                  alpha=alpha, eta_fp8=eta_fp8,
                                  n_iter=n_iter, ema_decay=ema_decay)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, use_te=use_te)
    
    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, n_layer, n_head, n_embd, vocab_size=50257, block_size=256,
                 mode='delayed', use_te=False, alpha=None, eta_fp8=0.8,
                 n_iter=3, ema_decay=0.9):
        super().__init__()
        self.block_size = block_size
        self.mode = mode
        self.n_embd = n_embd
        self.n_head = n_head
        
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head, mode=mode, use_te=use_te,
                  alpha=alpha, eta_fp8=eta_fp8,
                  n_iter=n_iter, ema_decay=ema_decay)
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        
        self._init_weights()
        
        n_params = sum(p.numel() for p in self.parameters())
        log(f"  Model: {n_params/1e6:.1f}M params, mode={mode}, "
              f"α={alpha}, η_fp8={eta_fp8}")
    
    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx):
        B, T = idx.size()
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.ln_f(x)
        return self.lm_head(x)
    
    def get_all_attn_info(self):
        """Get info from all attention layers."""
        return [block.attn.last_info for block in self.blocks]
    
    def get_all_weight_matrices(self):
        """Get (W_Q, W_K) pairs from all layers."""
        pairs = []
        for block in self.blocks:
            W_Q, W_K = block.attn._get_weights()
            pairs.append((W_Q, W_K))
        return pairs
    
    def reset_all_history(self):
        """Reset all history buffers."""
        for block in self.blocks:
            block.attn.reset_history()
    
    def scale_attention_weights(self, scale_factor):
        """Scale attention weights (for stress testing)."""
        with torch.no_grad():
            for block in self.blocks:
                block.attn.c_attn.weight.mul_(scale_factor)
    
    def get_weights_only(self):
        """Get state dict without FP8 state (like HuggingFace checkpoints)."""
        state = {}
        for name, param in self.named_parameters():
            state[name] = param.data.clone()
        return state
    
    def load_weights_only(self, state):
        """Load weights only, keeping current FP8 state."""
        for name, param in self.named_parameters():
            if name in state:
                param.data.copy_(state[name])


# =============================================================================
# EXPERIMENT 1A: SPIKE TEST (STRESS TEST)
# =============================================================================

def exp1a_spike(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8,
                n_iter=3, ema_decay=0.9,
                init_scale=10.0, spike_factor=4.0, spike_step=10, n_steps=25):
    """
    STRESS TEST: Controlled demonstration of causality gap.
    
    Protocol:
    1. Initialize with scaled weights (init_scale)
    2. Run warmup steps for history buffer
    3. At spike_step, multiply weights by spike_factor
    4. Observe delayed scaling overflows, geometry-aware doesn't
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name == 'xxlarge' else (2 if config_name in ['large', 'xlarge'] else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 1A: Spike Test ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    log(f"  init_scale={init_scale}, spike_factor={spike_factor}, spike_step={spike_step}")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Scale weights initially
        model.scale_attention_weights(init_scale)
        
        history = {
            'steps': [],
            'actual_max': [],
            'scaled_max': [],
            'scale': [],
            'overflow_count': 0,
            'overflow_steps': [],
        }
        
        for step in range(n_steps):
            # Spike at spike_step
            if step == spike_step:
                log(f"  Step {step}: *** WEIGHT SPIKE (×{spike_factor}) ***")
                model.scale_attention_weights(spike_factor)
            
            # Forward pass only
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
            
            # Get info from first layer
            info = model.get_all_attn_info()[0]
            
            history['steps'].append(step)
            history['actual_max'].append(info['actual_max'])
            history['scaled_max'].append(info['scaled_max'])
            history['scale'].append(info['scale'])
            
            if info['is_overflow']:
                history['overflow_count'] += 1
                history['overflow_steps'].append(step)
            
            status = "OVERFLOW!" if info['is_overflow'] else "ok"
            if step < 3 or step in [spike_step-1, spike_step, spike_step+1] or info['is_overflow']:
                log(f"  Step {step:3d}: actual={info['actual_max']:8.1f}, "
                      f"scaled={info['scaled_max']:8.1f}, scale={info['scale']:.2f} [{status}]")
        
        results[mode] = history
        log(f"  Total overflows: {history['overflow_count']}")
        
        del model
        torch.cuda.empty_cache()
    
    return results


# =============================================================================
# EXPERIMENT 1B: REALISTIC SCENARIOS
# =============================================================================

def exp1b_finetune(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8,
                   n_iter=3, ema_decay=0.9, pretrain_steps=500, finetune_steps=100):
    """
    REALISTIC SCENARIO: Fine-tuning pretrained model in FP8.
    
    This happens when:
    - Download model from HuggingFace (trained in FP16)
    - Want to fine-tune in FP8 for 2× speedup
    - Load weights into FP8 model with fresh history buffer
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name == 'xxlarge' else (2 if config_name in ['large', 'xlarge'] else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 1B.1: Fine-tuning Pretrained ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    
    # Phase 1: Simulate pretrained model
    log("\n--- Phase 1: Pretraining (simulating pretrained model) ---")
    set_seed(42)
    
    pretrain_model = GPT(
        n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
        block_size=seq_len, mode='spectral', use_te=use_te,
        alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
    ).to(DEVICE)
    
    optimizer = torch.optim.AdamW(pretrain_model.parameters(), lr=3e-4)
    
    for step in range(pretrain_steps):
        x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
        inputs, targets = x[:, :-1], x[:, 1:]
        
        logits = pretrain_model(inputs)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pretrain_model.parameters(), 1.0)
        optimizer.step()
        
        if step % 100 == 0:
            log(f"  Pretrain step {step}: loss={loss.item():.4f}")
    
    final_pretrain_loss = loss.item()
    log(f"  Pretraining done. Final loss: {final_pretrain_loss:.4f}")
    
    # Save weights only (NOT FP8 state)
    pretrained_weights = pretrain_model.get_weights_only()
    
    del pretrain_model, optimizer
    torch.cuda.empty_cache()
    
    # Phase 2: Fine-tune with each method
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Phase 2: Fine-tuning with {mode} scaling ---")
        set_seed(123)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Load pretrained weights (history buffer stays fresh!)
        model.load_weights_only(pretrained_weights)
        
        # Scale weights to simulate mature model geometry.
        # Real pretrained models have large spectral norms from training on
        # real language, producing "sharp" attention patterns (large logits).
        # Training on random noise produces diffuse attention (small logits).
        # This scaling simulates the ||W^Q W^K^T||_2 of a converged model.
        model.scale_attention_weights(4.0)
        log(f"  Loaded pretrained weights (scaled 4× for mature geometry). History buffer is FRESH.")
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        
        history = {
            'losses': [],
            'overflow_steps': [],
            'failure_step': None,
            'failure_reason': None,
        }
        
        for step in range(finetune_steps):
            x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
            inputs, targets = x[:, :-1], x[:, 1:]
            
            logits = model(inputs)
            
            # Check for NaN
            if not torch.isfinite(logits).all():
                log(f"  Step {step}: FAILED - logits contain NaN/Inf")
                history['failure_step'] = step
                history['failure_reason'] = 'logits_nan'
                break
            
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            if not torch.isfinite(loss):
                log(f"  Step {step}: FAILED - loss is NaN/Inf")
                history['failure_step'] = step
                history['failure_reason'] = 'loss_nan'
                break
            
            optimizer.zero_grad()
            loss.backward()
            
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                log(f"  Step {step}: FAILED - gradient is NaN/Inf")
                history['failure_step'] = step
                history['failure_reason'] = 'grad_nan'
                break
            
            optimizer.step()
            history['losses'].append(loss.item())
            
            # Check for overflows
            infos = model.get_all_attn_info()
            if any(info.get('is_overflow', False) for info in infos):
                history['overflow_steps'].append(step)
            
            if step < 5 or step % 20 == 0:
                log(f"  Step {step:3d}: loss={loss.item():.4f}")
        
        success = history['failure_step'] is None
        results[mode] = history
        result_msg = "SUCCESS" if success else f"FAILED at step {history['failure_step']}"
        log(f"  Result: {result_msg}")
        
        del model, optimizer
        torch.cuda.empty_cache()
    
    results['pretrain_loss'] = final_pretrain_loss
    return results


def exp1b_huggingface(seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                      finetune_steps=20, hf_model_name='gpt2'):
    """
    REALISTIC SCENARIO: Fine-tuning REAL GPT-2 from HuggingFace in FP8.
    
    This is EXACTLY what practitioners do:
    1. Download GPT-2 from HuggingFace (trained in FP32 on WebText)
    2. Load into FP8 training framework for fine-tuning
    3. History buffer is FRESH (HuggingFace doesn't store FP8 metadata)
    4. First forward pass → potential overflow with delayed scaling
    
    No simulation. No weight scaling. Real pretrained weights.
    """
    if not HAS_TRANSFORMERS:
        log("ERROR: transformers library not available. Skipping HuggingFace experiment.")
        return {'error': 'transformers not installed'}
    
    log(f"\n{'='*70}")
    log(f"Experiment 1B.0: Fine-tuning REAL GPT-2 from HuggingFace")
    log(f"{'='*70}")
    log(f"  Model: {hf_model_name}")
    log(f"  This is the REAL scenario practitioners face!")
    
    # Load real GPT-2 from HuggingFace
    log(f"\n--- Loading {hf_model_name} from HuggingFace ---")
    hf_model = GPT2LMHeadModel.from_pretrained(hf_model_name)
    tokenizer = GPT2Tokenizer.from_pretrained(hf_model_name)
    
    # Get model config
    hf_config = hf_model.config
    n_layer = hf_config.n_layer
    n_head = hf_config.n_head
    n_embd = hf_config.n_embd
    vocab_size = hf_config.vocab_size
    
    log(f"  Loaded: {n_layer} layers, {n_head} heads, {n_embd} dim")
    
    # Measure spectral norms of real GPT-2 attention weights
    log(f"\n--- Analyzing real GPT-2 attention geometry ---")
    spectral_norms = []
    for i, layer in enumerate(hf_model.transformer.h):
        # GPT-2 uses combined c_attn for Q, K, V
        # Shape: (n_embd, 3*n_embd) for weight
        W_qkv = layer.attn.c_attn.weight.data  # (n_embd, 3*n_embd)
        W_Q = W_qkv[:, :n_embd]                # (n_embd, n_embd)
        W_K = W_qkv[:, n_embd:2*n_embd]        # (n_embd, n_embd)
        
        # Compute ||W^Q W^K^T||_2
        M = W_Q @ W_K.T
        sigma = torch.linalg.svdvals(M)[0].item()
        spectral_norms.append(sigma)
        if i < 3 or i == n_layer - 1:
            log(f"  Layer {i}: ||W^Q W^K^T||_2 = {sigma:.2f}")
    
    avg_sigma = np.mean(spectral_norms)
    max_sigma = max(spectral_norms)
    log(f"  Average σ: {avg_sigma:.2f}, Max σ: {max_sigma:.2f}")
    
    # Prepare real text input
    sample_text = "The transformer architecture has revolutionized natural language processing. " * 20
    tokens = tokenizer.encode(sample_text, return_tensors='pt')[:, :seq_len].to(DEVICE)
    log(f"  Input: {tokens.shape[1]} tokens of real text")
    
    # Test with each scaling mode
    results = {
        'hf_model': hf_model_name,
        'spectral_norms': spectral_norms,
        'avg_sigma': avg_sigma,
        'max_sigma': max_sigma,
    }
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Fine-tuning with {mode} scaling ---")
        set_seed(42)
        
        # Create our FP8 model with same architecture
        model = GPT(
            n_layer=n_layer, n_head=n_head, n_embd=n_embd,
            vocab_size=vocab_size, block_size=seq_len,
            mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Copy weights from HuggingFace model
        log(f"  Copying real GPT-2 weights (history buffer is FRESH)...")
        with torch.no_grad():
            # Embeddings
            model.wte.weight.copy_(hf_model.transformer.wte.weight)
            # Position embedding: GPT-2 uses 1024, we might use less
            model.wpe.weight.copy_(hf_model.transformer.wpe.weight[:seq_len, :])
            
            # Transformer blocks
            for i, (our_block, hf_block) in enumerate(zip(model.blocks, hf_model.transformer.h)):
                # Attention (c_attn combines Q, K, V)
                our_block.attn.c_attn.weight.copy_(hf_block.attn.c_attn.weight.T)
                our_block.attn.c_proj.weight.copy_(hf_block.attn.c_proj.weight.T)
                
                # LayerNorms
                our_block.ln_1.weight.copy_(hf_block.ln_1.weight)
                our_block.ln_1.bias.copy_(hf_block.ln_1.bias)
                our_block.ln_2.weight.copy_(hf_block.ln_2.weight)
                our_block.ln_2.bias.copy_(hf_block.ln_2.bias)
                
                # MLP
                our_block.mlp.c_fc.weight.copy_(hf_block.mlp.c_fc.weight.T)
                our_block.mlp.c_proj.weight.copy_(hf_block.mlp.c_proj.weight.T)
            
            # Final LayerNorm and LM head
            model.ln_f.weight.copy_(hf_model.transformer.ln_f.weight)
            model.ln_f.bias.copy_(hf_model.transformer.ln_f.bias)
            model.lm_head.weight.copy_(hf_model.lm_head.weight)
        
        # First forward pass - this is where delayed scaling can fail!
        log(f"  First forward pass (moment of truth)...")
        model.eval()
        with torch.no_grad():
            try:
                logits = model(tokens)
                
                # Check attention info
                infos = model.get_all_attn_info()
                overflow_count = sum(1 for info in infos if info.get('is_overflow', False))
                max_actual = max(info['actual_max'] for info in infos)
                max_scaled = max(info['scaled_max'] for info in infos)
                max_scale = max(info['scale'] for info in infos)
                
                log(f"  Max actual logit: {max_actual:.1f}")
                log(f"  Max scaled logit: {max_scaled:.1f}")
                log(f"  Max scale factor: {max_scale:.2f}")
                log(f"  Overflows in first pass: {overflow_count}/{len(infos)} layers")
                
                first_pass_ok = overflow_count == 0
                
            except Exception as e:
                log(f"  CRASHED: {e}")
                first_pass_ok = False
                overflow_count = n_layer
                max_actual = float('nan')
                max_scaled = float('nan')
                max_scale = float('nan')
        
        # Continue with a few fine-tuning steps
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        
        history = {
            'first_pass_ok': first_pass_ok,
            'first_pass_overflows': overflow_count,
            'max_actual': max_actual,
            'max_scaled': max_scaled,
            'max_scale': max_scale,
            'overflow_steps': [],
            'failure_step': None,
        }
        
        for step in range(finetune_steps):
            try:
                logits = model(tokens)
                targets = tokens.clone()
                targets[:, :-1] = tokens[:, 1:]
                targets[:, -1] = tokenizer.eos_token_id or 0
                
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
                
                if not torch.isfinite(loss):
                    log(f"  Step {step}: FAILED - loss NaN/Inf")
                    history['failure_step'] = step
                    break
                
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                # Check for overflows
                infos = model.get_all_attn_info()
                step_overflows = sum(1 for info in infos if info.get('is_overflow', False))
                if step_overflows > 0:
                    history['overflow_steps'].append(step)
                
                if step < 5:
                    log(f"  Step {step}: loss={loss.item():.4f}, overflows={step_overflows}")
                    
            except Exception as e:
                log(f"  Step {step}: CRASHED - {e}")
                history['failure_step'] = step
                break
        
        success = history['failure_step'] is None and history['first_pass_ok']
        total_overflows = history['first_pass_overflows'] + len(history['overflow_steps'])
        results[mode] = history
        
        if success and total_overflows == 0:
            log(f"  Result: SUCCESS (0 overflows)")
        elif history['failure_step'] is not None:
            log(f"  Result: FAILED at step {history['failure_step']}")
        else:
            log(f"  Result: {total_overflows} total overflows")
        
        del model, optimizer
        torch.cuda.empty_cache()
    
    del hf_model
    torch.cuda.empty_cache()
    
    return results


def exp1b_resume(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                 train_steps=300, resume_steps=100):
    """
    REALISTIC SCENARIO: Checkpoint resume without FP8 state.
    
    This happens when:
    - Job preempted on cluster
    - Checkpoint system doesn't save FP8 amax_history
    - Resume in new process with fresh history buffer
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name == 'xxlarge' else (2 if config_name in ['large', 'xlarge'] else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 1B.2: Checkpoint Resume ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Scale weights to simulate mature model geometry.
        # Real models trained on real data develop large spectral norms.
        model.scale_attention_weights(4.0)
        model.scale_attention_weights(4.0)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        
        # Phase 1: Initial training
        log(f"  Phase 1: Training for {train_steps} steps...")
        for step in range(train_steps):
            x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
            inputs, targets = x[:, :-1], x[:, 1:]
            
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            if step % 100 == 0:
                log(f"    Step {step}: loss={loss.item():.4f}")
        
        loss_before_crash = loss.item()
        log(f"  Loss before 'crash': {loss_before_crash:.4f}")
        
        # "Crash" - reset history buffer
        log("  *** SIMULATING CRASH: Resetting history buffer ***")
        model.reset_all_history()
        
        # Phase 2: Resume training
        log(f"  Phase 2: Resuming for {resume_steps} steps...")
        
        history = {
            'losses': [],
            'overflow_steps': [],
            'failure_step': None,
            'failure_reason': None,
            'loss_before_crash': loss_before_crash,
        }
        
        for step in range(resume_steps):
            x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
            inputs, targets = x[:, :-1], x[:, 1:]
            
            logits = model(inputs)
            
            if not torch.isfinite(logits).all():
                log(f"    Step {step}: FAILED - logits NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'logits_nan'
                break
            
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            if not torch.isfinite(loss):
                log(f"    Step {step}: FAILED - loss NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'loss_nan'
                break
            
            optimizer.zero_grad()
            loss.backward()
            
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                log(f"    Step {step}: FAILED - gradient NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'grad_nan'
                break
            
            optimizer.step()
            history['losses'].append(loss.item())
            
            infos = model.get_all_attn_info()
            if any(info.get('is_overflow', False) for info in infos):
                history['overflow_steps'].append(step)
            
            if step < 5 or step % 20 == 0:
                log(f"    Step {step:3d}: loss={loss.item():.4f}")
        
        success = history['failure_step'] is None
        results[mode] = history
        result_msg = "SUCCESS" if success else f"FAILED at step {history['failure_step']}"
        log(f"  Result: {result_msg}")
        
        del model, optimizer
        torch.cuda.empty_cache()
    
    return results


def exp1b_lr_spike(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                   warmup_steps=100, spike_steps=50, low_lr=1e-5, high_lr=1e-3):
    """
    REALISTIC SCENARIO: Learning rate spike.
    
    This happens with:
    - LR warmup schedules
    - Cyclic learning rate
    - Manual LR adjustment
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name == 'xxlarge' else (2 if config_name in ['large', 'xlarge'] else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 1B.3: LR Spike ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    log(f"  low_lr={low_lr}, high_lr={high_lr} ({high_lr/low_lr:.0f}× increase)")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Scale weights to simulate mature model geometry.
        # Real models have large spectral norms; LR spikes can push them further.
        model.scale_attention_weights(4.0)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=low_lr)
        
        history = {
            'losses': [],
            'overflow_steps': [],
            'failure_step': None,
            'failure_reason': None,
            'lr_spike_step': warmup_steps,
        }
        
        total_steps = warmup_steps + spike_steps
        
        for step in range(total_steps):
            # LR spike
            if step == warmup_steps:
                log(f"  Step {step}: *** LR SPIKE: {low_lr} → {high_lr} ***")
                for param_group in optimizer.param_groups:
                    param_group['lr'] = high_lr
            
            x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
            inputs, targets = x[:, :-1], x[:, 1:]
            
            logits = model(inputs)
            
            if not torch.isfinite(logits).all():
                log(f"  Step {step}: FAILED - logits NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'logits_nan'
                break
            
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            if not torch.isfinite(loss):
                log(f"  Step {step}: FAILED - loss NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'loss_nan'
                break
            
            optimizer.zero_grad()
            loss.backward()
            
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                log(f"  Step {step}: FAILED - gradient NaN")
                history['failure_step'] = step
                history['failure_reason'] = 'grad_nan'
                break
            
            optimizer.step()
            history['losses'].append(loss.item())
            
            infos = model.get_all_attn_info()
            if any(info.get('is_overflow', False) for info in infos):
                history['overflow_steps'].append(step)
            
            # Log around spike
            if step < 3 or (warmup_steps - 2 <= step <= warmup_steps + 5) or step % 30 == 0:
                status = "OVERFLOW!" if step in history['overflow_steps'] else ""
                log(f"  Step {step:3d}: loss={loss.item():.4f} {status}")
        
        success = history['failure_step'] is None
        results[mode] = history
        result_msg = "SUCCESS" if success else f"FAILED at step {history['failure_step']}"
        log(f"  Result: {result_msg}")
        log(f"  Overflow steps: {history['overflow_steps']}")
        
        del model, optimizer
        torch.cuda.empty_cache()
    
    return results


def exp1b_realistic_all(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                        hf_model_name='gpt2'):
    """Run all realistic scenario experiments."""
    results = {}
    
    # MOST IMPORTANT: Real GPT-2 from HuggingFace
    # This is the actual scenario practitioners face!
    if HAS_TRANSFORMERS:
        results['huggingface'] = exp1b_huggingface(
            seq_len=seq_len, use_te=use_te, alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay, hf_model_name=hf_model_name
        )
    else:
        log("WARNING: transformers not installed, skipping HuggingFace experiment")
    
    # Simulated scenarios (with weight scaling to approximate mature models)
    results['finetune'] = exp1b_finetune(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    results['resume'] = exp1b_resume(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    results['lr_spike'] = exp1b_lr_spike(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    # Summary
    log(f"\n{'='*70}")
    log("REALISTIC SCENARIOS SUMMARY")
    log(f"{'='*70}")
    
    # HuggingFace results first (most important)
    if 'huggingface' in results and 'error' not in results['huggingface']:
        log(f"\nhuggingface (REAL GPT-2):")
        for mode in ['delayed', 'spectral']:
            if mode in results['huggingface']:
                h = results['huggingface'][mode]
                overflows = h.get('first_pass_overflows', 0) + len(h.get('overflow_steps', []))
                if h.get('failure_step') is not None:
                    log(f"  {mode}: ✗ FAILED at step {h['failure_step']}")
                elif overflows > 0:
                    log(f"  {mode}: ⚠ {overflows} overflows")
                else:
                    log(f"  {mode}: ✓ SUCCESS (0 overflows)")
    
    for scenario in ['finetune', 'resume', 'lr_spike']:
        log(f"\n{scenario}:")
        for mode in ['delayed', 'spectral']:
            if mode in results[scenario]:
                h = results[scenario][mode]
                if h.get('failure_step') is None:
                    overflow_count = len(h.get('overflow_steps', []))
                    if overflow_count > 0:
                        log(f"  {mode}: ⚠ {overflow_count} overflows")
                    else:
                        log(f"  {mode}: ✓ SUCCESS")
                else:
                    log(f"  {mode}: ✗ FAILED at step {h['failure_step']}")
    
    return results


# =============================================================================
# EXPERIMENT 2: BOUND QUALITY
# =============================================================================

def exp2_bound_quality(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                       n_samples=200, weight_scale=5.0):
    """
    Compare naive vs interaction bound tightness.
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name in ['xlarge', 'xxlarge'] else (2 if config_name == 'large' else 4)
    
    d = cfg['n_embd']
    d_h = cfg['n_embd'] // cfg['n_head']
    
    log(f"\n{'='*70}")
    log(f"Experiment 2: Bound Quality ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    log(f"  d={d}, d_h={d_h}")
    log(f"  α={alpha}, η_fp8={eta_fp8}")
    
    set_seed(42)
    
    model = GPT(
        n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
        block_size=seq_len, mode='spectral', use_te=use_te,
        alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
    ).to(DEVICE)
    
    model.scale_attention_weights(weight_scale)
    C_struct = cfg['n_embd'] / math.sqrt(d_h)
    
    # Warmup
    for _ in range(10):
        x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
        with torch.no_grad():
            model(x)
    
    naive_ratios = []
    interaction_ratios = []
    improvements = []
    
    for i in range(n_samples):
        x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
        with torch.no_grad():
            model(x)
        
        infos = model.get_all_attn_info()
        weight_pairs = model.get_all_weight_matrices()
        
        for info, (W_Q, W_K) in zip(infos, weight_pairs):
            actual = info['actual_max']
            
            if actual > 1e-6:
                naive_bound = compute_naive_bound_offline(W_Q, W_K) * C_struct
                interaction_bound = compute_interaction_bound_offline(W_Q, W_K) * C_struct
                
                naive_ratios.append(naive_bound / actual)
                interaction_ratios.append(interaction_bound / actual)
                improvements.append(naive_bound / interaction_bound)
        
        if (i + 1) % 50 == 0:
            log(f"  Processed {i + 1}/{n_samples} samples")
    
    results = {
        'd': d,
        'd_h': d_h,
        'alpha': alpha,
        'eta_fp8': eta_fp8,
        'naive_over_actual': {
            'median': float(np.median(naive_ratios)),
            'p90': float(np.percentile(naive_ratios, 90)),
        },
        'interaction_over_actual': {
            'median': float(np.median(interaction_ratios)),
            'p90': float(np.percentile(interaction_ratios, 90)),
        },
        'improvement_factor': {
            'median': float(np.median(improvements)),
            'p90': float(np.percentile(improvements, 90)),
        },
    }
    
    log(f"\n  Results:")
    log(f"  Naive/Actual:       median={results['naive_over_actual']['median']:.1f}×")
    log(f"  Interaction/Actual: median={results['interaction_over_actual']['median']:.1f}×")
    log(f"  Improvement:        median={results['improvement_factor']['median']:.2f}×")
    
    del model
    torch.cuda.empty_cache()
    
    return results


# =============================================================================
# EXPERIMENT 3: UTILIZATION COMPARISON
# =============================================================================

def exp3_utilization(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                     n_samples=100, weight_scale=5.0):
    """
    Compare FP8 utilization across scaling methods.
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name in ['xlarge', 'xxlarge'] else (2 if config_name == 'large' else 4)
    
    d = cfg['n_embd']
    d_h = cfg['n_embd'] // cfg['n_head']
    safe_threshold = eta_fp8 * FP8_E4M3_MAX
    
    log(f"\n{'='*70}")
    log(f"Experiment 3: Utilization Comparison ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    log(f"  α={alpha:.3f}, safe_threshold={safe_threshold:.1f}")
    
    results = {}
    
    for mode in ['delayed', 'current', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        model.scale_attention_weights(weight_scale)
        
        # Warmup (important for delayed)
        for _ in range(20):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
        
        utilizations = []
        overflow_count = 0
        
        for i in range(n_samples):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
            
            infos = model.get_all_attn_info()
            for info in infos:
                scaled = info['scaled_max']
                utilizations.append(scaled / safe_threshold * 100)
                if scaled > FP8_E4M3_MAX:
                    overflow_count += 1
        
        results[mode] = {
            'median': float(np.median(utilizations)),
            'p10': float(np.percentile(utilizations, 10)),
            'p90': float(np.percentile(utilizations, 90)),
            'overflow_count': overflow_count,
        }
        
        log(f"  Utilization: median={results[mode]['median']:.1f}%, "
              f"p10={results[mode]['p10']:.1f}%, p90={results[mode]['p90']:.1f}%")
        if overflow_count > 0:
            log(f"  ⚠️ Overflows: {overflow_count}")
        
        del model
        torch.cuda.empty_cache()
    
    return results


# =============================================================================
# EXPERIMENT 4: η SWEEP
# =============================================================================

def exp4_alpha_sweep(config_name, seq_len=256, use_te=False, eta_fp8=0.8,
                   n_iter=3, ema_decay=0.9, n_samples=100, weight_scale=5.0):
    """
    Sweep over α (calibration factor) to find optimal safety-utilization tradeoff.
    
    α = B_alpha / B_max, where:
    - B_max = ||M||_2 * d / sqrt(d_h)  is the worst-case bound
    - B_alpha = α * B_max              is the calibrated bound
    
    Smaller α = tighter bound = higher utilization = higher overflow risk
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name in ['xlarge', 'xxlarge'] else (2 if config_name == 'large' else 4)
    
    d = cfg['n_embd']
    d_h = cfg['n_embd'] // cfg['n_head']
    safe_threshold = eta_fp8 * FP8_E4M3_MAX
    
    log(f"\n{'='*70}")
    log(f"Experiment 4: α Sweep ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    log(f"  d={d}, d_h={d_h}")
    log(f"  B_max = ||M||_2 * {d}/√{d_h} = ||M||_2 * {d/math.sqrt(d_h):.1f}")
    
    # Sweep α from aggressive (0.01) to conservative (1.0)
    alpha_values = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.0]
    results = []
    
    for alpha in alpha_values:
        log(f"\n--- α={alpha:.2f} (using {alpha*100:.0f}% of worst-case bound) ---")
        
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode='spectral', use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        model.scale_attention_weights(weight_scale)
        
        # Warmup
        for _ in range(10):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
        
        utilizations = []
        overflow_count = 0
        
        for i in range(n_samples):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
            
            infos = model.get_all_attn_info()
            for info in infos:
                scaled = info['scaled_max']
                utilizations.append(scaled / safe_threshold * 100)
                if scaled > FP8_E4M3_MAX:
                    overflow_count += 1
        
        util_median = float(np.median(utilizations))
        util_max = float(np.max(utilizations))
        
        results.append({
            'alpha': alpha,
            'utilization_median': util_median,
            'utilization_max': util_max,
            'overflows': overflow_count,
        })
        
        status = "✓" if overflow_count == 0 else f"⚠️ {overflow_count} overflows"
        log(f"  Utilization: median={util_median:.1f}%, max={util_max:.1f}%, {status}")
        
        del model
        torch.cuda.empty_cache()
    
    # Summary
    log(f"\n{'='*70}")
    log("α SWEEP SUMMARY")
    log(f"{'='*70}")
    log(f"{'α':>8} {'Util.(med)':>12} {'Util.(max)':>12} {'Overflows':>10} {'Safe?':>6}")
    log("-" * 52)
    for r in results:
        safe = "✓" if r['overflows'] == 0 else "✗"
        log(f"{r['alpha']:>8.2f} {r['utilization_median']:>11.1f}% {r['utilization_max']:>11.1f}% {r['overflows']:>10} {safe:>6}")
    
    return results


# =============================================================================
# EXPERIMENT 5: OVERHEAD
# =============================================================================

def exp5_overhead(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8, n_iter=3, ema_decay=0.9,
                  warmup=50, n_iters=200):
    """
    Measure computational overhead of geometry-aware scaling.
    Forward pass only (spectral norm computed only in forward).
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name in ['xlarge', 'xxlarge'] else (2 if config_name == 'large' else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 5: Overhead ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
        n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        # Warmup
        for _ in range(warmup):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            with torch.no_grad():
                model(x)
        
        torch.cuda.synchronize()
        
        # Timing
        times = []
        for _ in range(n_iters):
            x = torch.randint(0, 1000, (batch_size, seq_len), device=DEVICE)
            
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            with torch.no_grad():
                model(x)
            
            torch.cuda.synchronize()
            end = time.perf_counter()
            
            times.append((end - start) * 1000)  # ms
        
        results[mode] = {
            'mean_ms': float(np.mean(times)),
            'std_ms': float(np.std(times)),
            'median_ms': float(np.median(times)),
        }
        
        log(f"  Time: {results[mode]['mean_ms']:.2f} ± {results[mode]['std_ms']:.2f} ms")
        
        del model
        torch.cuda.empty_cache()
    
    # Overhead calculation
    overhead_pct = (results['spectral']['mean_ms'] / results['delayed']['mean_ms'] - 1) * 100
    results['overhead_pct'] = overhead_pct
    
    log(f"\n  Overhead: {overhead_pct:+.2f}%")
    
    return results


# =============================================================================
# EXPERIMENT 6: TRAINING QUALITY
# =============================================================================

def exp6_training(config_name, seq_len=256, use_te=False, alpha=0.05, eta_fp8=0.8,
                  n_iter=3, ema_decay=0.9, n_steps=300, lr=3e-4):
    """
    Verify training quality is preserved.
    """
    cfg = CONFIGS[config_name]
    batch_size = 1 if config_name == 'xxlarge' else (2 if config_name in ['large', 'xlarge'] else 4)
    
    log(f"\n{'='*70}")
    log(f"Experiment 6: Training Quality ({cfg['name']}, L={seq_len})")
    log(f"{'='*70}")
    
    results = {}
    
    for mode in ['delayed', 'spectral']:
        log(f"\n--- Mode: {mode} ---")
        set_seed(42)
        
        model = GPT(
            n_layer=cfg['n_layer'], n_head=cfg['n_head'], n_embd=cfg['n_embd'],
            block_size=seq_len, mode=mode, use_te=use_te,
            alpha=alpha, eta_fp8=eta_fp8,
            n_iter=n_iter, ema_decay=ema_decay
        ).to(DEVICE)
        
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
        
        losses = []
        overflow_steps = []
        overflow_count = 0
        
        for step in range(n_steps):
            x = torch.randint(0, 1000, (batch_size, seq_len + 1), device=DEVICE)
            inputs, targets = x[:, :-1], x[:, 1:]
            
            logits = model(inputs)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            losses.append(loss.item())
            
            # Track overflows
            infos = model.get_all_attn_info()
            step_overflows = sum(1 for info in infos if info.get('is_overflow', False))
            if step_overflows > 0:
                overflow_steps.append(step)
                overflow_count += step_overflows
            
            if step % 50 == 0:
                overflow_status = f", overflows={step_overflows}" if step_overflows > 0 else ""
                log(f"  Step {step:3d}: loss={loss.item():.4f}{overflow_status}")
        
        final_loss = np.mean(losses[-50:])
        results[mode] = {
            'losses': losses,
            'final_loss': final_loss,
            'overflow_steps': overflow_steps,
            'overflow_count': overflow_count,
            'total_layers_checked': n_steps * cfg['n_layer'],
        }
        
        log(f"  Final loss (avg last 50): {final_loss:.4f}")
        log(f"  Total overflows: {overflow_count} across {len(overflow_steps)} steps")
        if overflow_steps:
            log(f"  Overflow steps: {overflow_steps[:10]}{'...' if len(overflow_steps) > 10 else ''}")
        
        del model, optimizer
        torch.cuda.empty_cache()
    
    # Comparison
    diff = results['spectral']['final_loss'] - results['delayed']['final_loss']
    results['loss_difference'] = diff
    
    log(f"\n  Loss difference (spectral - delayed): {diff:+.4f}")
    log(f"\n  Overflow summary:")
    log(f"    Delayed:  {results['delayed']['overflow_count']} overflows in {len(results['delayed']['overflow_steps'])} steps")
    log(f"    Spectral: {results['spectral']['overflow_count']} overflows in {len(results['spectral']['overflow_steps'])} steps")
    
    return results
# =============================================================================
# PLOTTING
# =============================================================================

def plot_spike_results(results, config_name, outdir):
    """Plot spike test results with colorblind-friendly colors."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Colorblind-friendly colors (blue and orange)
    colors = {'delayed': '#0072B2', 'spectral': '#E69F00'}
    markers = {'delayed': 's', 'spectral': 'o'}
    
    # Plot scaled max
    ax1 = axes[0]
    ax1.axhline(y=FP8_E4M3_MAX, color='#D55E00', linestyle='--', linewidth=2, 
                label=f'FP8 max ({FP8_E4M3_MAX})')
    
    for mode in ['delayed', 'spectral']:
        if mode in results:
            ax1.plot(results[mode]['steps'], results[mode]['scaled_max'], 
                    label=mode, linewidth=2, marker=markers[mode], markersize=4,
                    color=colors[mode])
    
    ax1.set_xlabel('Step', fontsize=12)
    ax1.set_ylabel('Scaled Max Logit', fontsize=12)
    ax1.set_title(f'Spike Test: Scaled Logits ({config_name})', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot scale factor
    ax2 = axes[1]
    for mode in ['delayed', 'spectral']:
        if mode in results:
            ax2.plot(results[mode]['steps'], results[mode]['scale'],
                    label=mode, linewidth=2, marker=markers[mode], markersize=4,
                    color=colors[mode])
    
    ax2.set_xlabel('Step', fontsize=12)
    ax2.set_ylabel('Scale Factor', fontsize=12)
    ax2.set_title(f'Spike Test: Scale Factor ({config_name})', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{outdir}/spike_{config_name}.pdf', dpi=150, bbox_inches='tight')
    plt.savefig(f'{outdir}/spike_{config_name}.png', dpi=150, bbox_inches='tight')
    plt.close()


def plot_training_results(results, config_name, outdir):
    """Plot training loss curves with colorblind-friendly colors."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Colorblind-friendly colors
    colors = {'delayed': '#0072B2', 'spectral': '#E69F00'}
    linestyles = {'delayed': '-', 'spectral': '--'}
    
    for mode in ['delayed', 'spectral']:
        if mode in results:
            ax.plot(results[mode]['losses'], label=mode, linewidth=2,
                   color=colors[mode], linestyle=linestyles[mode])
    
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Loss', fontsize=12)
    ax.set_title(f'Training Loss ({config_name})', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{outdir}/training_{config_name}.pdf', dpi=150, bbox_inches='tight')
    plt.savefig(f'{outdir}/training_{config_name}.png', dpi=150, bbox_inches='tight')
    plt.close()


# =============================================================================
# MAIN
# =============================================================================

def run_all_experiments(config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay, outdir, n_steps=300, hf_model_name='gpt2'):
    """Run all experiments for a single configuration."""
    all_results = {
        'config': config_name,
        'seq_len': seq_len,
        'alpha': alpha,
        'eta_fp8': eta_fp8,
        'n_iter': n_iter,
        'ema_decay': ema_decay,
        'use_te': use_te,
    }
    
    # Experiment 1A: Spike test
    log("\n" + "="*80)
    log("EXPERIMENT 1A: SPIKE TEST")
    log("="*80)
    all_results['exp1a_spike'] = exp1a_spike(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    plot_spike_results(all_results['exp1a_spike'], config_name, outdir)
    
    # Experiment 1B: Realistic scenarios
    log("\n" + "="*80)
    log("EXPERIMENT 1B: REALISTIC SCENARIOS")
    log("="*80)
    all_results['exp1b_realistic'] = exp1b_realistic_all(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay, hf_model_name
    )
    
    # Experiment 2: Bound quality
    log("\n" + "="*80)
    log("EXPERIMENT 2: BOUND QUALITY")
    log("="*80)
    all_results['exp2_bound'] = exp2_bound_quality(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    # Experiment 3: Utilization
    log("\n" + "="*80)
    log("EXPERIMENT 3: UTILIZATION COMPARISON")
    log("="*80)
    all_results['exp3_utilization'] = exp3_utilization(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    # Experiment 5: Overhead
    log("\n" + "="*80)
    log("EXPERIMENT 5: OVERHEAD")
    log("="*80)
    all_results['exp5_overhead'] = exp5_overhead(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay
    )
    
    # Experiment 6: Training quality
    log("\n" + "="*80)
    log("EXPERIMENT 6: TRAINING QUALITY")
    log("="*80)
    all_results['exp6_training'] = exp6_training(
        config_name, seq_len, use_te, alpha, eta_fp8, n_iter, ema_decay, n_steps=n_steps
    )
    plot_training_results(all_results['exp6_training'], config_name, outdir)
    
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description='Geometry-Aware FP8 Scaling: Complete Experimental Suite',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python %(prog)s --config medium --experiment all
  python %(prog)s --config all --experiment spike
  python %(prog)s --config medium --alpha 0.05 --eta_fp8 0.8
  python %(prog)s --config large --seq_len 512 --use-te
        """
    )
    
    parser.add_argument('--config', type=str, default='medium',
                        choices=['small', 'medium', 'large', 'xlarge', 'xxlarge', 'all'],
                        help='Model configuration')
    
    parser.add_argument('--seq_len', type=int, default=256,
                        help='Sequence length L')
    
    parser.add_argument('--alpha', type=float, default=0.05,
                        help='Calibration factor α ∈ (0,1). B_alpha = α × B_max')
    
    parser.add_argument('--eta_fp8', type=float, default=0.8,
                        help='FP8 range safety margin. safe_threshold = η_fp8 × 448')
    
    parser.add_argument('--n_iter', type=int, default=3,
                        help='Number of power iterations for spectral norm estimation (default: 3)')
    
    parser.add_argument('--ema_decay', type=float, default=0.9,
                        help='EMA decay for spectral norm smoothing (default: 0.9, 0=disable)')
    
    parser.add_argument('--experiment', type=str, default='all',
                        choices=['all', 'spike', 'realistic', 'bound', 'utilization',
                                'alpha_sweep', 'overhead', 'training'],
                        help='Which experiment to run')
    
    parser.add_argument('--use-te', action='store_true',
                        help='Use Transformer Engine for real FP8 (requires H100)')
    
    parser.add_argument('--hf-model', type=str, default='gpt2',
                        choices=['gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
                        help='Which GPT-2 variant to load from HuggingFace')
    
    parser.add_argument('--outdir', type=str, default='./results',
                        help='Output directory for results and plots')
    
    parser.add_argument('--n_steps', type=int, default=300,
                        help='Number of training steps for experiment 6 (default: 300)')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.outdir, exist_ok=True)
    
    # Setup logging to both console and file
    log_file = setup_logging(args.outdir, args.config, args.experiment)
    
    # Print configuration
    log("="*80)
    log("GEOMETRY-AWARE FP8 SCALING: EXPERIMENTAL SUITE")
    log("="*80)
    log(f"Config:     {args.config}")
    log(f"Seq length: {args.seq_len}")
    log(f"α:          {args.alpha} (calibration factor, B_alpha = α × B_max)")
    log(f"η_fp8:      {args.eta_fp8} (safe_threshold = η_fp8 × 448 = {args.eta_fp8 * 448:.1f})")
    log(f"n_iter:     {args.n_iter} (power iterations for spectral norm)")
    log(f"ema_decay:  {args.ema_decay} (spectral norm smoothing)")
    log(f"Experiment: {args.experiment}")
    log(f"HF Model:   {args.hf_model} (for realistic scenarios)")
    log(f"Device:     {DEVICE}")
    if DEVICE == 'cuda':
        log(f"GPU:        {torch.cuda.get_device_name(0)}")
    if args.use_te and HAS_TE:
        log(f"FP8 Mode:   Real FP8 (Transformer Engine)")
    else:
        log(f"FP8 Mode:   Simulation (overflow detection without real FP8)")
    log(f"Output:     {args.outdir}")
    log(f"Log file:   {log_file}")
    log("="*80)
    
    # Determine which configs to run
    if args.config == 'all':
        configs = ['small', 'medium', 'large', 'xlarge', 'xxlarge']
    else:
        configs = [args.config]
    
    all_results = {}
    
    for config_name in configs:
        log(f"\n{'#'*80}")
        log(f"# RUNNING: {config_name.upper()}")
        log(f"{'#'*80}")
        
        if args.experiment == 'all':
            results = run_all_experiments(
                config_name, args.seq_len, args.use_te,
                args.alpha, args.eta_fp8, args.n_iter, args.ema_decay,
                args.outdir, args.n_steps, args.hf_model
            )
        else:
            results = {'config': config_name}
            
            if args.experiment == 'spike':
                results['exp1a_spike'] = exp1a_spike(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay
                )
                plot_spike_results(results['exp1a_spike'], config_name, args.outdir)
                
            elif args.experiment == 'realistic':
                results['exp1b_realistic'] = exp1b_realistic_all(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay, args.hf_model
                )
                
            elif args.experiment == 'bound':
                results['exp2_bound'] = exp2_bound_quality(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay
                )
                
            elif args.experiment == 'utilization':
                results['exp3_utilization'] = exp3_utilization(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay
                )
                
            elif args.experiment == 'overhead':
                results['exp5_overhead'] = exp5_overhead(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay
                )
                
            elif args.experiment == 'training':
                results['exp6_training'] = exp6_training(
                    config_name, args.seq_len, args.use_te,
                    args.alpha, args.eta_fp8, args.n_iter, args.ema_decay,
                    n_steps=args.n_steps
                )
                plot_training_results(results['exp6_training'], config_name, args.outdir)
        
        all_results[config_name] = results
    
    # Save results
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    results_file = f'{args.outdir}/results_{args.config}_{args.experiment}.json'
    with open(results_file, 'w') as f:
        json.dump(make_serializable(all_results), f, indent=2)
    log(f"\nResults saved to: {results_file}")
    
    # Final summary
    log("\n" + "="*80)
    log("FINAL SUMMARY")
    log("="*80)
    
    for config_name, results in all_results.items():
        log(f"\n{config_name}:")
        
        if 'exp1a_spike' in results:
            delayed_of = results['exp1a_spike']['delayed']['overflow_count']
            spectral_of = results['exp1a_spike']['spectral']['overflow_count']
            log(f"  Spike test: delayed={delayed_of} overflows, spectral={spectral_of} overflows")
        
        if 'exp5_overhead' in results:
            overhead = results['exp5_overhead']['overhead_pct']
            log(f"  Overhead: {overhead:+.2f}%")
        
        if 'exp6_training' in results:
            diff = results['exp6_training']['loss_difference']
            log(f"  Training loss diff: {diff:+.4f}")
    
    log(f"\nLog file saved to: {log_file}")
    log("="*80)


if __name__ == '__main__':
    main()
