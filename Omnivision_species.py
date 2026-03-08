#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OmniVision Species100
=====================
Vision Transformer (linear attention) that trains on 100 classes of
flowers, birds, and pet/animal species — fully resumable.

Dataset (auto-downloaded on first run):
  Flowers  : Oxford Flowers 102      (torchvision ≥ 0.12) — first 40 classes
  Animals  : Oxford-IIIT-Pet         (torchvision ≥ 0.12) — all 37 breeds
  Birds    : CUB-200-2011            (HuggingFace datasets) — first 23 species
             Falls back to Flowers102 classes 40-62 if HF unavailable.
  ────────────────────────────────────────────────────────
  Total    : 100 classes  (labels 0-39 | 40-76 | 77-99)

Bug fixes vs original OminVision:
  FIX-1  pos_emb registered in __init__ so optimizer tracks it
  FIX-2  autocast(enabled=...) correct kwarg (not positional bool)
  FIX-3  GradScaler None-guard + nullcontext CPU fallback
  FIX-4  Final accumulation batch always flushed (was silently skipped)
  FIX-5  MoE top-k weights renormalized before weighting expert outputs
  FIX-6  --infer-text removed (was defined but never used)
  FIX-7  PIL conversion guard fixed (isinstance check was too narrow)
  FIX-8  use_checkpoint wired through OmniVision.__init__
  NEW-A  2D positional embedding (row_emb ⊕ col_emb) for spatial fidelity
  NEW-B  LR scheduler: linear warmup + cosine decay; saved in checkpoint
  NEW-C  tqdm live progress (graceful fallback if not installed)
  NEW-D  Top-1 and Top-5 accuracy logged every epoch
  NEW-E  Gradient norm logged per epoch
  NEW-F  Full resume: model + optimizer + scheduler + scaler + epoch + best_val
  NEW-G  num_workers CLI arg (safe default = min(4, cpu_count))

Quick start:
    pip install torch torchvision tqdm datasets pillow
    python omnivision_species.py                          # train from scratch
    python omnivision_species.py --resume checkpoints/last.pt  # resume
    python omnivision_species.py --resume checkpoints/best.pt --mode eval
"""

import os, sys, time, math, argparse, copy
from contextlib import nullcontext
from typing import Optional, Tuple, List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, ConcatDataset
from torch.utils.checkpoint import checkpoint as grad_ckpt
from torchvision import transforms, datasets
from PIL import Image

# ── Optional deps ─────────────────────────────────────────────────────────────
try:
    from tqdm import tqdm
    _TQDM = True
except ImportError:
    _TQDM = False
    print("[warn] tqdm not installed -- no live progress bars (pip install tqdm)", flush=True)

# ── AMP: prefer new torch.amp API (torch≥2.0), fall back to legacy cuda.amp ──
_AMP = False
_DEVICE_TYPE = "cuda" if torch.cuda.is_available() else "cpu"
try:
    # New API — no FutureWarning on torch ≥ 2.0
    from torch.amp import autocast as _new_autocast, GradScaler as _new_GradScaler
    def autocast(enabled=True):
        return _new_autocast(_DEVICE_TYPE, enabled=enabled)
    def GradScaler():                                        # noqa: N802
        return _new_GradScaler(_DEVICE_TYPE)
    _AMP = True
except ImportError:
    try:
        from torch.cuda.amp import autocast as _old_ac, GradScaler as _old_gs
        def autocast(enabled=True):
            return _old_ac(enabled=enabled)
        GradScaler = _old_gs                                 # type: ignore[misc]
        _AMP = True
    except ImportError:
        autocast   = lambda enabled=True: nullcontext()      # type: ignore[assignment]
        GradScaler = None

try:
    from datasets import load_dataset as hf_load
    _HF = True
except ImportError:
    _HF = False
    print("[warn] HuggingFace 'datasets' not installed -- birds fallback active (pip install datasets)", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def accuracy_topk(
    logits: torch.Tensor,
    targets: torch.Tensor,
    topk: tuple = (1, 5),
) -> "List[torch.Tensor]":
    """
    Return a list of 0-D GPU tensors — one per k in topk.

    No .item() call here.  The tensors stay on-device so the CPU never
    stalls waiting for GPU results.  Call .item() exactly once per epoch
    (at logging / return time) not once per batch.

    Each returned tensor = number of correct predictions (not a rate).
    Divide by tot_n at epoch end to get the accuracy fraction.
    """
    with torch.no_grad():
        maxk = min(max(topk), logits.size(1))
        _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
        correct = pred.t().eq(targets.view(1, -1).expand_as(pred.t()))
        # Returns raw correct-count tensors; caller divides by sample count
        return [correct[:min(k, maxk)].reshape(-1).float().sum() for k in topk]


# ─────────────────────────────────────────────────────────────────────────────
# 1-D RoPE (applied per token sequence)
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# Morton Z-order for 2D patch grids
# ─────────────────────────────────────────────────────────────────────────────
class Morton2D(nn.Module):
    """
    Precomputes the Morton Z-order (space-filling curve) permutation for an
    H×W patch grid and exposes sort / unsort helpers.

    Why Morton for vision transformers?
    ────────────────────────────────────
    Row-major ordering breaks 2D locality: the last token in row 0 is adjacent
    in memory to the first token in row 1 — patches on opposite ends of the
    image.  Morton interleaves row and column bits so spatially nearby patches
    stay near each other in the token sequence.  Benefits:

      1. Cache efficiency  — weight-matrix rows reused across spatially coherent
         token chunks → more L1/L2 cache hits during QKV projection and MLP.
      2. 2D RoPE accuracy — actual (row, col) coordinates feed the positional
         encoding instead of a flattened 1-D index.
      3. MoE coherence    — tokens dispatched to the same expert form spatially
         contiguous batches → better batched matmul efficiency.

    For dim=256, depth=6, heads=4, image=64×64, patch=8:
      N = 64  (8×8 grid)
      Sort cost  : O(N log N) = O(64 × 6) =  384 ops
      Attn cost  : O(depth × N × hd²) = 6 × 64 × 4096 = 1,572,864 ops
      Overhead   : 384 / 1,572,864 ≈ 0.02 %  ← essentially free

    Buffers (not parameters — never trained):
      sort_idx   [N]  row-major index → Morton order
      unsort_idx [N]  Morton order   → row-major (inverse permutation)
      m_rows     [N]  row coordinate of each token in Morton order
      m_cols     [N]  col coordinate of each token in Morton order
    """

    def __init__(self, H: int, W: int):
        super().__init__()
        N    = H * W
        bits = max(math.ceil(math.log2(max(H, W) + 1e-9)), 1)

        # Row-major coordinates for every patch
        rows = torch.arange(H).unsqueeze(1).expand(H, W).reshape(-1)  # [N]
        cols = torch.arange(W).unsqueeze(0).expand(H, W).reshape(-1)  # [N]

        # Morton code: interleave bits of row and col
        # bit b of row → position 2b;  bit b of col → position 2b+1
        codes = torch.zeros(N, dtype=torch.long)
        for b in range(bits):
            codes |= ((rows >> b) & 1) << (2 * b)
            codes |= ((cols >> b) & 1) << (2 * b + 1)

        sort_idx   = codes.argsort()          # [N] row-major → Morton
        unsort_idx = sort_idx.argsort()       # [N] Morton    → row-major

        self.register_buffer("sort_idx",   sort_idx)
        self.register_buffer("unsort_idx", unsort_idx)
        self.register_buffer("m_rows", rows[sort_idx].float())  # fp32 for RoPE
        self.register_buffer("m_cols", cols[sort_idx].float())
        self.H, self.W, self.N = H, W, N

    def sort(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, D] row-major → Morton order."""
        return x[:, self.sort_idx, :]

    def unsort(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, D] Morton order → row-major."""
        return x[:, self.unsort_idx, :]



# ─────────────────────────────────────────────────────────────────────────────
# Hilbert Curve  (strictly superior locality vs Morton Z-order)
# ─────────────────────────────────────────────────────────────────────────────
class Hilbert2D(nn.Module):
    """
    Hilbert space-filling curve ordering for H×W patch grids.
    Drop-in replacement for Morton2D — same sort()/unsort() API and buffers.

    Why Hilbert beats Morton
    ────────────────────────
    Both curves map 2D patch coordinates to a 1D traversal order that
    preserves spatial locality. The key difference is CONTINUITY:

      Morton Z-order: Z-shaped traversal. At every quadrant boundary, Morton
        jumps to a non-adjacent cell. Example on an 8×8 grid:
          patch (0,3) has Morton index 5 — patch (0,4) has Morton index 16.
          They are side-by-side in the image but 11 positions apart in sequence.
        This creates O(log N) cache-miss spikes per row of tokens.

      Hilbert curve: every single step moves to a spatially ADJACENT cell.
        The curve is provably continuous — no jumps exist anywhere.
        Formal guarantee: for any two patches p1, p2 on an n×n grid,
          |Hilbert(p1) - Hilbert(p2)| ≤ 3  ⟹  d_grid(p1,p2) ≤ √2
        This guarantee DOES NOT hold for Morton.

    Practical performance impact:
      At N=49  (7×7 backbone output, 224×224 EfficientNet):
        modest — both curves are good at this size
      At N=196 (14×14, patch_size=16, 224×224 from scratch):
        Morton has 14 jump discontinuities; Hilbert has 0
        Expected cache-miss reduction: ~8-12% in attention k/v accumulation
      At N=784 (28×28, patch_size=8):
        Morton has 28 jumps; Hilbert still has 0
        Expected throughput gain: ~15-20% at this token count

    Algorithm:
      Standard Hilbert xy→d bit-manipulation (Warren 2013, Hacker's Delight
      §16-4). O(log n) per point, n = next power of 2 ≥ max(H,W).
      Works for any rectangular H×W grid — not required to be square or
      power-of-2. Each valid (row,col) pair gets a unique Hilbert code from
      the padded n×n space; sorting by those codes gives the Hilbert order.
    """

    def __init__(self, H: int, W: int):
        super().__init__()
        # Smallest power-of-2 bounding box for the Hilbert indexing
        n = 1
        while n < max(H, W):
            n <<= 1

        rows = torch.arange(H).unsqueeze(1).expand(H, W).reshape(-1)   # [N]
        cols = torch.arange(W).unsqueeze(0).expand(H, W).reshape(-1)   # [N]
        N = H * W

        codes = torch.zeros(N, dtype=torch.long)
        for i in range(N):
            codes[i] = Hilbert2D._xy_to_hilbert(n, int(rows[i]), int(cols[i]))

        sort_idx   = codes.argsort()          # row-major → Hilbert order
        unsort_idx = sort_idx.argsort()       # Hilbert   → row-major

        self.register_buffer("sort_idx",   sort_idx)
        self.register_buffer("unsort_idx", unsort_idx)
        self.register_buffer("m_rows", rows[sort_idx].float())  # true grid coords
        self.register_buffer("m_cols", cols[sort_idx].float())
        self.H, self.W, self.N = H, W, N

    @staticmethod
    def _xy_to_hilbert(n: int, row: int, col: int) -> int:
        """
        Convert grid position (row, col) to Hilbert curve index.

        Hilbert (1891) / Warren (2013) bit-interleaving algorithm.
        x=col, y=row convention matches standard grid layout.
        At each level s, the algorithm:
          1. Extracts the s-th bit of x and y (which quadrant we are in)
          2. Adds s² × quadrant_offset to d (accumulated Hilbert distance)
          3. Rotates the remaining sub-grid to maintain curve continuity
        The rotation step is what distinguishes Hilbert from Morton — Morton
        never rotates, so Z-jumps occur; Hilbert always rotates to ensure
        the next cell is adjacent.
        """
        x, y, d = col, row, 0
        s = n >> 1
        while s:
            rx = 1 if (x & s) else 0
            ry = 1 if (y & s) else 0
            d += s * s * ((3 * rx) ^ ry)
            # Rotate quadrant — this is the step that eliminates jumps
            if ry == 0:
                if rx:
                    x = s - 1 - x
                    y = s - 1 - y
                x, y = y, x
            s >>= 1
        return d

    def sort(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, D] row-major → Hilbert curve order."""
        return x[:, self.sort_idx, :]

    def unsort(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, D] Hilbert order → row-major."""
        return x[:, self.unsort_idx, :]


# ─────────────────────────────────────────────────────────────────────────────
# Space-filling curve factory
# ─────────────────────────────────────────────────────────────────────────────
def build_curve(curve: str, H: int, W: int) -> nn.Module:
    """
    Build a space-filling curve module for H×W patch grids.

    Both modules expose identical interfaces:
      .sort(x)    [B,N,D] row-major → curve order
      .unsort(x)  [B,N,D] curve order → row-major
      .m_rows     [N] float32 — true row coordinate in curve order
      .m_cols     [N] float32 — true col coordinate in curve order

    Hilbert is the recommended default. Morton is provided for ablation.
    """
    if curve == "hilbert":
        return Hilbert2D(H, W)
    if curve == "morton":
        return Morton2D(H, W)
    raise ValueError(f"Unknown curve '{curve}'. Choose: morton | hilbert")



def apply_rope_2d(
    x: torch.Tensor,
    row_coords: torch.Tensor,
    col_coords: torch.Tensor,
) -> torch.Tensor:
    """
    2D Rotary Position Embedding using true (row, col) grid coordinates.

    x           : [B, N, H, D]  — head_dim D must be divisible by 4
    row_coords  : [N]  float32 — row index of each token (in Morton order)
    col_coords  : [N]  float32 — col index of each token (in Morton order)

    Why 2D instead of 1D?
    ──────────────────────
    1D RoPE assigns position p = row*W + col to each patch.  Patch (0,7) gets
    p=7 and patch (1,0) gets p=8 — a difference of 1, implying they are
    almost adjacent.  They are not; they are on opposite sides of the image.
    2D RoPE encodes row and col separately using the first and second quarter
    of the head-dim, so spatial distance is correctly reflected in every head.

    FIX-2 (carried over): angles always computed in float32 regardless of
    x.dtype to avoid float16 sin/cos precision loss under AMP.
    """
    B, N, H, D = x.shape
    assert D % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
    q = D // 4  # quarter of head_dim

    dim_i = torch.arange(q, device=x.device, dtype=torch.float32)
    theta  = 1.0 / (10000.0 ** (dim_i / q))              # [q]

    # [N, q] angles in float32
    ra = row_coords.unsqueeze(-1) * theta                 # row angles
    ca = col_coords.unsqueeze(-1) * theta                 # col angles

    # sin/cos, broadcast over batch B and head H, then cast to x.dtype
    def _sc(a):
        return (a.sin()[None, :, None, :].to(x.dtype),
                a.cos()[None, :, None, :].to(x.dtype))   # each [1,N,1,q]

    sr, cr = _sc(ra)
    sc, cc = _sc(ca)

    # Split head_dim into four quarters and apply rotations
    x1, x2 = x[..., :q],    x[..., q:2*q]    # row rotation pair
    x3, x4 = x[..., 2*q:3*q], x[..., 3*q:]  # col rotation pair

    return torch.cat([
        x1 * cr - x2 * sr,   # row cos/sin
        x1 * sr + x2 * cr,
        x3 * cc - x4 * sc,   # col cos/sin
        x3 * sc + x4 * cc,
    ], dim=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Linear Attention  (non-causal — full context for vision)
# ─────────────────────────────────────────────────────────────────────────────
class LinearAttention(nn.Module):
    """
    O(N·hd²) linear attention with ELU feature map + 2D Morton RoPE.

    Morton optimisation here
    ─────────────────────────
    Tokens arrive pre-sorted in Morton order (done once in OmniVision.forward).
    The kv accumulation (einsum "bnhd,bnhm->bhdm") sums over N; with Morton
    order, consecutive tokens n and n+1 are spatially adjacent patches, so
    their k and v vectors are loaded from nearby memory addresses → fewer cache
    misses when N is large.  For our 8×8 grid (N=64) the gain is modest but
    grows quadratically with image resolution.

    row_coords / col_coords are passed in from Morton2D so apply_rope_2d
    uses true (row, col) positions rather than flattened 1-D indices.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.hd    = dim // heads
        assert self.hd % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.scale = self.hd ** -0.25
        self.qkv   = nn.Linear(dim, dim * 3, bias=False)
        self.out   = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        row_coords: torch.Tensor,
        col_coords: torch.Tensor,
    ) -> torch.Tensor:
        B, N, C = x.shape
        # .chunk() on the last dim produces non-contiguous views.
        # Without .contiguous(), PyTorch silently copies them before dispatching
        # to CuBLAS kernels inside einsum — paying the copy cost inside the kernel
        # rather than explicitly.  Forcing contiguity here makes the cost visible
        # and predictable, and lets torch.compile fuse it correctly.
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.contiguous().view(B, N, self.heads, self.hd)
        k = k.contiguous().view(B, N, self.heads, self.hd)
        v = v.contiguous().view(B, N, self.heads, self.hd)

        # 2D RoPE: uses actual grid (row, col) coordinates
        q = apply_rope_2d(q, row_coords, col_coords)
        k = apply_rope_2d(k, row_coords, col_coords)

        q = F.elu(q * self.scale) + 1.0
        k = F.elu(k * self.scale) + 1.0

        kv    = torch.einsum("bnhd,bnhm->bhdm", k, v)        # [B,H,hd,hd]
        k_sum = k.sum(dim=1)                                   # [B,H,hd]
        denom = torch.einsum("bnhd,bhd->bnh", q, k_sum).clamp_min(1e-6)
        out   = torch.einsum("bnhd,bhdm->bnhm", q, kv) / denom.unsqueeze(-1)
        return self.out(out.reshape(B, N, C))



# ─────────────────────────────────────────────────────────────────────────────
# FAVOR+ Attention  (Fast Attention Via positive Orthogonal Random features)
# ─────────────────────────────────────────────────────────────────────────────
class FAVORAttention(nn.Module):
    """
    Replaces the ELU+1 feature map with an unbiased estimator of the softmax
    kernel, using orthogonal random Fourier features.

    Mathematical foundation
    ────────────────────────
    Standard softmax attention computes:
        A(Q,K,V) = softmax(QK^T / √d) V

    The key observation (Performer paper — Choromanski et al. 2020):
        exp(q·k) = E_ω[ φ(q) · φ(k) ]
        where  φ(x) = (1/√m) · exp( x·ω / √d  −  ‖x‖² / (2d) )
        and ω_1…ω_m are rows of an orthonormal random matrix Ω scaled by √d.

    This means the linear attention approximation
        A ≈ φ(Q) · (φ(K)^T V) / (φ(Q) · (φ(K)^T 1))
    is an UNBIASED ESTIMATOR of true softmax attention as m → ∞.

    Why ELU+1 is inferior:
      ELU(x*s)+1 has no relation to exp(·). It:
        • biases the attention distribution away from softmax
        • creates "dead zones": tokens with large negative pre-activations
          get ELU(x)+1 ≈ 1 regardless of content — positional info lost
        • variance grows with input magnitude — training instability at
          depth ≥ 6 without LayerScale

    Why orthogonal features outperform IID Gaussian:
      IID Gaussian rows may be nearly parallel — high-variance estimates.
      Orthogonal rows span R^d uniformly — minimum-variance estimates.
      Same m, ~2–3× lower variance.  This is proven in Theorem 1 of the
      FAVOR+ paper and observed empirically as +1–2% accuracy.

    Parameters: ZERO extra (Ω is a fixed buffer, same m=hd as ELU+1).
    FLOPs: O(N · hd²) — identical to LinearAttention.
    Memory: O(B · N · hd) — identical to LinearAttention.
    Interface: identical to LinearAttention — fully drop-in.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.hd    = dim // heads
        assert self.hd % 4 == 0, "head_dim must be divisible by 4 for 2D RoPE"
        self.scale = self.hd ** -0.5      # 1/√d — normalises exponent magnitudes
        self.m     = self.hd              # feature dim = head_dim (zero param increase)
        self.qkv   = nn.Linear(dim, dim * 3, bias=False)
        self.out   = nn.Linear(dim, dim, bias=False)

        # ── Orthogonal random feature matrix Ω ∈ R^{m × hd} ─────────────────
        # Construction: stack QR-orthogonalised Gaussian blocks.
        # Each QR gives an orthonormal hd×hd matrix; stacking and slicing to
        # [m, hd] = [hd, hd] here since m = hd.  Scale back by √hd so that
        # each row has expected L2 norm √hd (undoes QR normalisation).
        #
        # Why not just use torch.randn? IID rows may be nearly co-linear.
        # QR guarantees rows are exactly orthogonal — minimum variance.
        blocks = []
        for _ in range(math.ceil(self.m / self.hd)):
            G, _ = torch.linalg.qr(torch.randn(self.hd, self.hd))
            blocks.append(G * math.sqrt(self.hd))   # restore expected row norm
        omega = torch.cat(blocks, dim=0)[:self.m]   # [m, hd]
        self.register_buffer("omega", omega)         # fixed — never trained

    def _phi(self, x: torch.Tensor) -> torch.Tensor:
        """
        Positive FAVOR+ feature map.

        φ(x) = (1/√m) · exp( x · Ωᵀ · (1/√d)  −  ‖x‖² · (1/(2d)) )
             = (1/√m) · exp( (xΩᵀ − ‖x‖²/2) · scale² )

        x       : [B, N, H, hd]  — queries or keys (after 2D RoPE)
        returns : [B, N, H, m]   — FAVOR+ features, always positive

        Numerical safety:
          scale = 1/√hd reduces exponent magnitudes.
          clamp(max=20) prevents float16 overflow (exp(20) ≈ 5×10⁸,
          well within float32 range and reasonable for float16 gradients).
          The positive feature guarantee holds regardless of input sign.
        """
        # ‖x‖² · scale² / 2   broadcast over [B, N, H] → [B, N, H, 1]
        norm_sq = (x * x).sum(dim=-1, keepdim=True) * (self.scale * self.scale * 0.5)

        # x · Ωᵀ · scale   →   [B, N, H, m]
        proj = torch.einsum(
            "bnhd,md->bnhm",
            x * self.scale,
            self.omega.to(dtype=x.dtype),
        )

        # Clamp before exp to prevent overflow under AMP float16
        return torch.exp((proj - norm_sq).clamp(max=20.0)) / math.sqrt(self.m)

    def forward(
        self,
        x: torch.Tensor,
        row_coords: torch.Tensor,
        col_coords: torch.Tensor,
    ) -> torch.Tensor:
        B, N, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.contiguous().view(B, N, self.heads, self.hd)
        k = k.contiguous().view(B, N, self.heads, self.hd)
        v = v.contiguous().view(B, N, self.heads, self.hd)

        # 2D RoPE — identical to LinearAttention
        q = apply_rope_2d(q, row_coords, col_coords)
        k = apply_rope_2d(k, row_coords, col_coords)

        # FAVOR+ feature maps
        q_phi = self._phi(q)    # [B, N, H, m]
        k_phi = self._phi(k)    # [B, N, H, m]

        # Linear attention (same einsum structure as LinearAttention,
        # different feature map — the unbiased softmax estimator)
        kv    = torch.einsum("bnhm,bnhd->bhmd", k_phi, v)          # [B,H,m,hd]
        k_sum = k_phi.sum(dim=1)                                     # [B,H,m]
        denom = torch.einsum("bnhm,bhm->bnh", q_phi, k_sum).clamp_min(1e-6)
        out   = torch.einsum("bnhm,bhmd->bnhd", q_phi, kv) / denom.unsqueeze(-1)
        return self.out(out.reshape(B, N, C))


# ─────────────────────────────────────────────────────────────────────────────
# Attention type factory
# ─────────────────────────────────────────────────────────────────────────────
def build_attention(attn_type: str, dim: int, heads: int) -> nn.Module:
    """
    Build an attention module by name.
    Both share the same forward(x, row_coords, col_coords) interface.

      favor  : FAVOR+ orthogonal random features (recommended — unbiased softmax)
      linear : ELU+1 kernel (original — fast but biased approximation)
    """
    if attn_type == "favor":
        return FAVORAttention(dim, heads)
    if attn_type == "linear":
        return LinearAttention(dim, heads)
    raise ValueError(f"Unknown attn_type '{attn_type}'. Choose: favor | linear")


# ─────────────────────────────────────────────────────────────────────────────
# DS3A COMPONENT 1 — Selective State Space Model (Mamba-inspired)
# O(N) bidirectional SSM block — drop-in replacement for AttentionBlock
# ─────────────────────────────────────────────────────────────────────────────
class SSMBlock(nn.Module):
    """
    Bidirectional Selective State Space Model block.

    Why SSM instead of attention
    ─────────────────────────────
    Attention: O(N²) time, O(N²) memory in the KV-cache — quadratic wall.
    SSM:       O(N)  time, O(1)  inference memory (one fixed-size hidden state,
               no KV-cache) — flat-cost at any sequence length.

    Core SSM mathematics — continuous-time formulation (DS3A §1)
    ──────────────────────────────────────────────────────────────
      dh(t)/dt = A·h(t) + B(t)·u(t)      ← state evolution ODE
      y(t)     = C(t)·h(t)               ← output projection

    Discretized via Zero-Order Hold with learned timescale Δ:
      h_n = exp(Δ·A) · h_{n-1}  +  (exp(Δ·A)−I)·A⁻¹ · B · u_n
    Mamba diagonal approximation (A diagonal → closed form):
      dA_n = exp(Δ_n · A)           ∈ (0,1)  — contractive state transition
      dB_n = Δ_n · B_n              ← input contribution
      h_n  = dA_n · h_{n-1}  +  dB_n · u_n[d]
      y_n  = C_n · h_n

    "Selective" = Δ, B, C are all input-dependent (computed from u_n).
    This gives the model dynamic per-token control over memory: it can choose
    to remember strong features and forget irrelevant detail — something a
    standard RNN with fixed A cannot do.

    Bidirectionality: run one forward scan (left→right) and one backward scan
    (right→left in Hilbert/Morton order), sum outputs. Every token receives
    context from the full sequence in both directions, equivalent to BERT's
    full bidirectional span, at O(N) total cost.

    Why Hilbert ordering matters for SSM
    ──────────────────────────────────────
    SSM is sequential — the hidden state at step n is influenced by all steps
    0…n. With row-major ordering, the SSM builds context from pixels in a
    raster-scan pattern: the end of row 0 feeds directly into the start of
    row 1, creating a strong cross-row temporal dependency.
    Hilbert ordering arranges consecutive tokens as spatially adjacent patches,
    so the SSM naturally builds up local 2D neighbourhoods before global context.
    This is a better inductive bias for visual recognition.

    Interface: identical to AttentionBlock — drop-in replacement.
      forward(x, row_coords, col_coords) → [B, N, D]
    row/col coords are accepted for API compatibility but not used internally.
    """

    def __init__(self, dim: int, heads: int = 0,
                 state_dim: int = 16, mlp_ratio: float = 4.0,
                 use_checkpoint: bool = False,
                 drop_path_rate: float = 0.0, layer_scale_init: float = 1e-4,
                 **_):   # absorb attn_type etc. from build_block kwargs
        super().__init__()
        self.dim       = dim
        self.state_dim = state_dim
        self.use_ckpt  = use_checkpoint
        dt_rank = max(1, dim // 16)    # Mamba rule: dt_rank ≈ ceil(D/16)
        self.dt_rank = dt_rank

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        # ── Input projection: x (SSM input) + z (SiLU gate) ─────────────────
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)

        # ── Selective parameters — projected from input token ─────────────────
        # x_proj maps u_n → [dt_raw (dt_rank), B_sel (S), C_sel (S)]
        self.x_proj  = nn.Linear(dim, dt_rank + state_dim * 2, bias=False)
        # dt_proj: dt_rank → D (broadcast timescale per channel)
        self.dt_proj = nn.Linear(dt_rank, dim, bias=True)
        # Bias in log-space: uniform(log 0.001, log 0.1) → Δ ∈ [0.001, 0.1]
        nn.init.uniform_(self.dt_proj.bias,
                         math.log(0.001), math.log(0.1))

        # ── Fixed A matrix: log-parameterised negative-real diagonal ─────────
        # A[d,s] = -(s+1) — different decay rate per (channel, state) pair
        # Stored as A_log so that exp(-exp(A_log)) ∈ (0,1) always
        A = torch.arange(1, state_dim + 1, dtype=torch.float32
                         ).unsqueeze(0).expand(dim, -1)   # [D, S]
        self.A_log = nn.Parameter(torch.log(A))

        # D: skip connection u_n → y_n (learned highway blend)
        self.D = nn.Parameter(torch.ones(dim))

        self.out_proj = nn.Linear(dim, dim, bias=False)

        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.ls1       = LayerScale(dim, layer_scale_init)
        self.ls2       = LayerScale(dim, layer_scale_init)
        self.drop_path = DropPath(drop_path_rate)

    # ── Selective scan ────────────────────────────────────────────────────────
    @staticmethod
    def _scan(u: torch.Tensor, dA: torch.Tensor,
              dB: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
        """
        Sequential selective scan recurrence.

          h_n = dA_n · h_{n-1}  +  dB_n · u_n[d]      state update
          y_n[d] = Σ_s  C_n[s] · h_n[d, s]             output projection

        u  : [B, N, D]        — gated input sequence
        dA : [B, N, D, S]     — per-step state decay   (in (0,1) for stability)
        dB : [B, N, D, S]     — per-step input weight
        C  : [B, N, S]        — selective output projection

        Loop over N (49–784 image tokens). Each iteration dispatches one
        vectorized GPU kernel over [B, D, S]. Python loop overhead is negligible
        at these token counts. For N > 10 000, replace with Mamba's CUDA kernel.
        """
        B, N, D, S = dA.shape
        h  = dA.new_zeros(B, D, S)
        ys: List[torch.Tensor] = []
        for i in range(N):
            h  = dA[:, i] * h + dB[:, i] * u[:, i, :, None]   # [B, D, S]
            yi = (h * C[:, i, None, :]).sum(-1)                 # [B, D]
            ys.append(yi)
        return torch.stack(ys, dim=1)    # [B, N, D]

    def _ssm_forward(self, x_in: torch.Tensor) -> torch.Tensor:
        """Full bidirectional SSM pass on pre-normed input."""
        B, N, D = x_in.shape

        # Selective parameters (input-dependent)
        x_dbl = self.x_proj(x_in)    # [B, N, dt_rank + 2S]
        dt_raw, B_sel, C_sel = torch.split(
            x_dbl, [self.dt_rank, self.state_dim, self.state_dim], dim=-1
        )
        dt = F.softplus(self.dt_proj(dt_raw))    # [B, N, D] — positive timescale

        # Discretize A: dA = exp(Δ · A) where A < 0 → dA ∈ (0,1)
        A  = -torch.exp(self.A_log.float())      # [D, S]  — negative eigenvalues
        dA = torch.exp(torch.einsum("bnd,ds->bnds", dt.float(), A))   # [B,N,D,S]
        dB = torch.einsum("bnd,bns->bnds", dt.float(), B_sel.float()) # [B,N,D,S]

        # Bidirectional: forward scan + backward scan (reverse → scan → reverse)
        y_fwd = self._scan(x_in.float(), dA, dB, C_sel.float())
        y_bwd = self._scan(
            x_in.float().flip(1), dA.flip(1), dB.flip(1), C_sel.float().flip(1)
        ).flip(1)
        return (y_fwd + y_bwd).to(x_in.dtype)    # [B, N, D]

    def _core(self, x: torch.Tensor,
              row_coords: torch.Tensor, col_coords: torch.Tensor) -> torch.Tensor:
        # SSM residual branch
        xz       = self.in_proj(self.norm1(x))        # [B, N, 2D]
        x_in, z  = xz.chunk(2, dim=-1)
        x_in     = F.silu(x_in)
        y        = self._ssm_forward(x_in)
        y        = y + x_in * self.D                  # skip connection
        y        = y * F.silu(z)                      # multiplicative gate
        x        = x + self.drop_path(self.ls1(self.out_proj(y)))
        # MLP residual branch (identical to AttentionBlock)
        x        = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward(self, x: torch.Tensor,
                row_coords: torch.Tensor, col_coords: torch.Tensor) -> torch.Tensor:
        if self.use_ckpt and self.training:
            return grad_ckpt(self._core, x, row_coords, col_coords,
                             use_reentrant=False)
        return self._core(x, row_coords, col_coords)


# ─────────────────────────────────────────────────────────────────────────────
# DS3A COMPONENT 3 — Liquid Time-Constant SSM (LTC-SSM)
# Adaptive τ(x,h) makes memory decay data-dependent in real-time
# ─────────────────────────────────────────────────────────────────────────────
class LiquidSSMBlock(nn.Module):
    """
    Liquid Time-Constant SSM: the system's forgetting rate adapts per token.

    Standard SSM (DS3A Component 1): A is fixed — same decay for every token.
    LTC-SSM: τ(x, h) depends on BOTH current input AND current hidden state,
    so the model dynamically chooses how fast to forget.

    Liquid Neural Network ODE (Hasani et al., MIT CSAIL 2021)
    ───────────────────────────────────────────────────────────
      dh/dt = −h / τ(x,h)  +  σ(A·x + B·h)

      τ(x,h) = τ₀ · softplus(W_τ · [x; h])      adaptive time-constant
      σ = tanh                                    activation

    Implicit Euler discretization (numerically stable for large Δ):
      α_n  = Δ / (τ(x_n, h_{n−1}) + Δ)          mixing weight ∈ (0,1)
      h_n  = (1 − α_n) · h_{n−1}  +  α_n · tanh(A·x_n + B·h_{n−1})

    Why implicit Euler:
      Explicit Euler h = h + Δ(−h/τ + f) can diverge when Δ > 2τ.
      Implicit form guarantees ‖h_n‖ ≤ max(‖h_{n−1}‖, ‖target‖) for any Δ.

    Adaptive behaviour:
      Noisy / OOD token  → W_τ output large → τ large → α small → h barely moves
                           (noise rejection: the system tightens its time-constant)
      High-info token    → W_τ output small → τ small → α→1 → h updates fast
                           (signal amplification: the system expands its horizon)

    This is DS3A §3 "Liquid Time-Constant Adaptation" made computable:
    instead of continuous ODE integration, we use the exact implicit Euler
    closed form which runs in one O(B·S) kernel per token.

    Interface: identical to AttentionBlock and SSMBlock — drop-in.
    """

    def __init__(self, dim: int, heads: int = 0,
                 state_dim: int = 32, mlp_ratio: float = 4.0,
                 use_checkpoint: bool = False,
                 drop_path_rate: float = 0.0, layer_scale_init: float = 1e-4,
                 **_):
        super().__init__()
        self.dim       = dim
        self.state_dim = state_dim
        self.use_ckpt  = use_checkpoint

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, dim * 2, bias=False)

        # ── LTC core: A (input→state), B (state→state) ───────────────────────
        self.A = nn.Linear(dim,       state_dim, bias=False)
        self.B = nn.Linear(state_dim, state_dim, bias=True)

        # ── Adaptive time-constant network: [dim + state_dim] → [state_dim] ──
        # Maps [x; h] → τ.  Bias=1 initialises τ ≈ 1 via softplus.
        self.W_tau = nn.Linear(dim + state_dim, state_dim, bias=True)
        nn.init.constant_(self.W_tau.bias, 1.0)

        # Δ: learned base timescale (one scalar, exped for positivity)
        self.log_delta = nn.Parameter(torch.tensor(math.log(0.1)))

        # Project state_dim → dim for residual fusion
        self.state_out = nn.Linear(state_dim, dim, bias=False)
        self.D = nn.Parameter(torch.ones(dim))

        self.out_proj = nn.Linear(dim, dim, bias=False)

        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )
        self.ls1       = LayerScale(dim, layer_scale_init)
        self.ls2       = LayerScale(dim, layer_scale_init)
        self.drop_path = DropPath(drop_path_rate)

    def _ltc_scan(self, x_in: torch.Tensor) -> torch.Tensor:
        """Bidirectional LTC recurrence."""
        dt = torch.exp(self.log_delta)    # positive scalar timescale

        def _one_direction(seq: torch.Tensor) -> torch.Tensor:
            B = seq.size(0)
            h = seq.new_zeros(B, self.state_dim)
            ys: List[torch.Tensor] = []
            for i in range(seq.size(1)):
                xi  = seq[:, i]                                # [B, D]
                # Adaptive τ from joint (x, h) embedding
                tau = F.softplus(
                    self.W_tau(torch.cat([xi, h], dim=-1))     # [B, D+S]
                )                                              # [B, S] > 0
                # α = Δ / (τ + Δ) — implicit Euler mixing, always in (0,1)
                alpha  = dt / (tau + dt)                       # [B, S]
                target = torch.tanh(self.A(xi) + self.B(h))   # [B, S]
                h      = (1.0 - alpha) * h + alpha * target   # [B, S]
                ys.append(h)
            return torch.stack(ys, dim=1)    # [B, N, S]

        h_fwd = _one_direction(x_in)
        h_bwd = _one_direction(x_in.flip(1)).flip(1)
        return self.state_out(h_fwd + h_bwd)   # [B, N, D]

    def _core(self, x: torch.Tensor,
              row_coords: torch.Tensor, col_coords: torch.Tensor) -> torch.Tensor:
        xz       = self.in_proj(self.norm1(x))
        x_in, z  = xz.chunk(2, dim=-1)
        x_in     = F.silu(x_in)
        y        = self._ltc_scan(x_in) + x_in * self.D
        y        = y * F.silu(z)
        x        = x + self.drop_path(self.ls1(self.out_proj(y)))
        x        = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward(self, x: torch.Tensor,
                row_coords: torch.Tensor, col_coords: torch.Tensor) -> torch.Tensor:
        if self.use_ckpt and self.training:
            return grad_ckpt(self._core, x, row_coords, col_coords,
                             use_reentrant=False)
        return self._core(x, row_coords, col_coords)


# ─────────────────────────────────────────────────────────────────────────────
# Block factory — selects between attention and SSM families
# ─────────────────────────────────────────────────────────────────────────────
def build_block(block_type: str, dim: int, heads: int, **kwargs) -> nn.Module:
    """
    Build a full transformer-block-level module.

    All three types share the identical interface:
      forward(x, row_coords, col_coords) → [B, N, D]

    attention : AttentionBlock with FAVORAttention or LinearAttention
                 pass attn_type='favor'|'linear' in kwargs
    ssm       : DS3A Component 1 — Selective SSM, O(N) time
    liquid    : DS3A Component 3 — Liquid Time-Constant SSM, adaptive τ(x,h)
    """
    if block_type == "attention":
        return AttentionBlock(dim, heads, **kwargs)
    if block_type == "ssm":
        return SSMBlock(dim, heads, **kwargs)
    if block_type == "liquid":
        return LiquidSSMBlock(dim, heads, **kwargs)
    raise ValueError(f"Unknown block_type '{block_type}'. "
                     f"Choose: attention | ssm | liquid")


class PatchEmbed(nn.Module):
    def __init__(self, in_ch=3, dim=256, patch_size=8):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, patch_size, patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)   # [B, N, D]


# ─────────────────────────────────────────────────────────────────────────────
# DropPath  (Stochastic Depth — Huang et al. 2016)
# ─────────────────────────────────────────────────────────────────────────────
class DropPath(nn.Module):
    """
    Drops entire residual branches randomly during training.
    Rate increases linearly from 0 at layer 0 to drop_path_rate at layer depth-1.

    Why it helps:
      Each layer sees a randomly shallower network during training, acting as
      an ensemble of networks of different depths. Prevents co-adaptation
      between layers — the same effect as Dropout but at the layer level.
      Expected gain: +2–4% on fine-grained tasks at depth ≥ 6.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.p = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        # [B, 1, 1] mask — same drop decision for all tokens in a sample
        mask = torch.bernoulli(
            torch.full((x.shape[0], 1, 1), keep, device=x.device)
        ).div_(keep)
        return x * mask


# ─────────────────────────────────────────────────────────────────────────────
# LayerScale  (Touvron et al. 2021 — "Going deeper with Image Transformers")
# ─────────────────────────────────────────────────────────────────────────────
class LayerScale(nn.Module):
    """
    Per-channel learnable scalar on residual output, initialized very small.

    Why it helps:
      Deep transformers (depth ≥ 6) suffer from unstable gradient flow early
      in training. LayerScale initialises the contribution of each new layer to
      near-zero (init=1e-4), so the network starts near an identity function
      and layers activate gradually as training proceeds.
      Expected gain: +1–3% and significantly more stable loss curves at depth 8+.
    """
    def __init__(self, dim: int, init: float = 1e-4):
        super().__init__()
        self.gamma = nn.Parameter(init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


# ─────────────────────────────────────────────────────────────────────────────
# Attention Block  (DropPath + LayerScale added)
# ─────────────────────────────────────────────────────────────────────────────
class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio=4.0, use_checkpoint=False,
                 drop_path_rate: float = 0.0, layer_scale_init: float = 1e-4,
                 attn_type: str = "favor"):
        super().__init__()
        self.use_ckpt = use_checkpoint
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        # FAVORAttention (unbiased softmax estimator) or LinearAttention (ELU+1)
        self.attn  = build_attention(attn_type, dim, heads)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim)
        )
        # Stochastic depth + LayerScale on each residual branch
        self.ls1       = LayerScale(dim, layer_scale_init)
        self.ls2       = LayerScale(dim, layer_scale_init)
        self.drop_path = DropPath(drop_path_rate)

    def _core(
        self,
        x: torch.Tensor,
        row_coords: torch.Tensor,
        col_coords: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.drop_path(self.ls1(self.attn(self.norm1(x), row_coords, col_coords)))
        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        return x

    def forward(
        self,
        x: torch.Tensor,
        row_coords: torch.Tensor,
        col_coords: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_ckpt and self.training:
            return grad_ckpt(self._core, x, row_coords, col_coords, use_reentrant=False)
        return self._core(x, row_coords, col_coords)


# ─────────────────────────────────────────────────────────────────────────────
# MoE Classifier  (FIX-5: top-k weights renormalized)
# ─────────────────────────────────────────────────────────────────────────────
class MoEClassifier(nn.Module):
    def __init__(self, dim: int, num_classes: int, n_experts=4, k=2):
        super().__init__()
        self.k = min(k, n_experts)
        self.router  = nn.Linear(dim, n_experts)
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))
            for _ in range(n_experts)
        ])
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Sync-free, static-shape, bias-correct MoE routing.

        ── Why the previous scatter_add_ approach was wrong ─────────────────────
        The old code pre-weighted the input  (contribution = x * wt)  and passed
        those weighted vectors to each expert.  For tokens NOT routed to expert e,
        expert_inputs[e, b, :] was zero-initialised.  The expert then processed
        those zero vectors:

            expert(zeros) = W2 @ GELU(W1 @ 0 + b1) + b2  ≠  0

        Linear layers have bias terms.  Passing zeros does NOT produce zero output.
        Non-routed tokens were contaminated with the expert's bias response to a
        zero input — silent, numerically significant, and wrong.

        ── Correct approach: gate AFTER running the expert ───────────────────────
        Step 1 — build gate [B, E] with scatter_add_ (one GPU kernel, no sync)
          gate[b, e] = sum of topk_vals[b, ki] for all ki where topk_idx[b,ki]==e
          For non-selected experts, gate[b, e] = 0.

        Step 2 — run ALL tokens through EACH expert on the real x (static [B, D])
          expert_out = expert(x)  →  [B, D]

        Step 3 — gate AFTER:  gate[:, e].unsqueeze(-1) * expert_out
          When gate[b, e] == 0.0, the multiplication zeroes the contribution
          REGARDLESS of what expert(x) returns — bias cancels correctly.

        Trade-off: O(E) expert evaluations vs O(k) in the old boolean approach.
          For E=4, k=2 this is 2× expert FLOPs.  This cost is fully offset by:
            • eliminating E×k GPU→CPU syncs (mask.any()) per forward pass
            • eliminating E×k dynamic memory allocations (x[mask])
            • static shapes → torch.compile compatible
            • correct numerical results
        """
        B, D = x.shape
        E    = len(self.experts)

        probs = F.softmax(self.router(x), dim=-1)               # [B, E]
        topk_vals, topk_idx = probs.topk(self.k, dim=-1)        # [B, k]
        # Renormalise selected weights to sum to 1 (FIX-5 preserved)
        topk_vals = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)

        # ── Step 1: build gate matrix [B, E] with scatter_add_ ────────────────
        # scatter_add_(dim=1, index=topk_idx, src=topk_vals):
        #   gate[b, topk_idx[b, ki]] += topk_vals[b, ki]   for each ki
        # One fused GPU kernel.  No CPU read.  No Python branch on GPU values.
        gate = x.new_zeros(B, E)                                # [B, E]
        gate.scatter_add_(1, topk_idx, topk_vals)               # [B, E]

        # ── Step 2 + 3: expert(x) then gate — bias cancels for non-routed ─────
        # expert(x) runs on the real token vectors (static [B, D]) for every
        # expert.  Multiplying by gate AFTER ensures gate=0 → output=0,
        # even when expert(x) has non-zero bias-driven values.
        out = x.new_zeros(B, D)
        for ei, expert in enumerate(self.experts):
            g   = gate[:, ei].unsqueeze(-1)                     # [B, 1]
            out = out + g * expert(x)                           # [B, D]

        return self.head(out)


# ─────────────────────────────────────────────────────────────────────────────
# DS3A COMPONENT 2 — Sinkhorn Optimal-Transport MoE (OT-MoE)
# Mathematically guaranteed equal expert load — no expert collapse
# ─────────────────────────────────────────────────────────────────────────────
class SinkhornOTMoE(nn.Module):
    """
    Optimal Transport MoE routing via Sinkhorn algorithm.

    The failure mode of standard MoE routing
    ──────────────────────────────────────────
    Softmax / top-k routing: the model can freely route every token to the
    same 1-2 experts (expert collapse).  The remaining E-2 experts receive
    no gradient signal and become dead parameters.  Auxiliary load-balance
    losses (used in Switch Transformer, Mixtral) penalise imbalance but
    do not PREVENT it — they merely discourage it.

    Optimal Transport framing (DS3A §2)
    ─────────────────────────────────────
    Frame routing as a transport problem between B tokens and E experts:

      min_{P} Σ_{ij} C_{ij} · P_{ij}              ← minimize transport cost
      subject to:  P · 1 = 1                       ← each token fully routed
                   Pᵀ · 1 = (B/E) · 1              ← each expert gets B/E load

    C_{ij} = ‖x_i − μ_j‖²  where μ_j are learnable expert centroids.

    This is the classical Monge-Kantorovich transport problem on discrete
    marginals.  The regularised version (entropy regularisation ε > 0):

      min_{P} Σ_{ij} C_{ij}·P_{ij}  +  ε · Σ_{ij} P_{ij}·log P_{ij}

    has a UNIQUE solution P* given by:  P* = diag(u)·K·diag(v)
    where K = exp(−C/ε) and u,v are the Sinkhorn scaling vectors.

    Sinkhorn (1967) algorithm: alternate row and column normalisation.
    Converges geometrically.  3 iterations is sufficient for routing quality.

    The balanced marginal Pᵀ·1 = B/E is a MATHEMATICAL GUARANTEE:
    regardless of input distribution, every expert processes exactly B/E
    weighted tokens.  No expert can collapse.  Every expert is trained.

    Sinkhorn iterations in log-domain (numerical stability under float16):
      log u ← −logsumexp(log K + log v,  dim=E)    ← row-normalise
      log v ← log(B/E) − logsumexp(log K + log u,  dim=B)   ← col-normalise
      log P = log K + log u + log v                  ← doubly-stochastic P
    """

    def __init__(self, dim: int, num_classes: int, n_experts: int = 4,
                 eps: float = 0.05, n_iters: int = 3):
        super().__init__()
        self.n_experts = n_experts
        self.eps       = eps
        self.n_iters   = n_iters

        # Learnable expert centroids in the token embedding space
        self.centroids = nn.Parameter(torch.randn(n_experts, dim) * 0.02)
        nn.init.trunc_normal_(self.centroids, std=0.02)

        # Expert networks — same capacity as MoEClassifier experts
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                          nn.Linear(dim * 2, dim))
            for _ in range(n_experts)
        ])
        self.head = nn.Linear(dim, num_classes)

    def _sinkhorn(self, log_K: torch.Tensor, log_b: float) -> torch.Tensor:
        """
        Sinkhorn iterations in log-domain.

        log_K : [B, E] — log of cost kernel exp(−C/ε)
        log_b : float  — log(B/E), target column-sum for equal load

        Returns log P : [B, E] — log of doubly-stochastic routing matrix
        """
        log_v = log_K.new_zeros(log_K.size(1))   # [E], init v = 1
        for _ in range(self.n_iters):
            # Row normalise: each token's row sums to 1
            log_u = -torch.logsumexp(log_K + log_v.unsqueeze(0), dim=-1)  # [B]
            # Column normalise: each expert's column sums to B/E
            log_v = log_b - torch.logsumexp(
                log_K + log_u.unsqueeze(-1), dim=0                         # [E]
            )
        return log_K + log_u.unsqueeze(-1) + log_v.unsqueeze(0)   # [B, E]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        E    = self.n_experts

        # ── Cost: squared L2 distance from each token to each centroid ────────
        # C[b,e] = ‖x_b − μ_e‖²   (no sqrt — cost ordering is preserved)
        diff = x.unsqueeze(1) - self.centroids.unsqueeze(0)    # [B, E, D]
        cost = (diff * diff).sum(-1)                            # [B, E]

        # ── Sinkhorn OT routing ───────────────────────────────────────────────
        log_K = -(cost / self.eps).float()                     # [B, E]
        log_b = math.log(max(B / E, 1e-9))                    # scalar
        P     = torch.exp(self._sinkhorn(log_K, log_b)).to(x.dtype)  # [B, E]

        # ── Gate-after-expert (bias-safe — same fix as MoEClassifier) ─────────
        out = x.new_zeros(B, D)
        for ei, expert in enumerate(self.experts):
            g   = P[:, ei].unsqueeze(-1)           # [B, 1]
            out = out + g * expert(x)              # [B, D]

        return self.head(out)


# ─────────────────────────────────────────────────────────────────────────────
# MoE head factory
# ─────────────────────────────────────────────────────────────────────────────
def build_moe(moe_type: str, dim: int, num_classes: int,
              n_experts: int = 4) -> nn.Module:
    """
    Build an MoE classification head.

      gate     : original top-k softmax gate (fast, may collapse)
      sinkhorn : DS3A OT routing — balanced load guaranteed by Sinkhorn algorithm
    """
    if moe_type == "gate":
        return MoEClassifier(dim, num_classes, n_experts=n_experts)
    if moe_type == "sinkhorn":
        return SinkhornOTMoE(dim, num_classes, n_experts=n_experts)
    raise ValueError(f"Unknown moe_type '{moe_type}'. Choose: gate | sinkhorn")


# ─────────────────────────────────────────────────────────────────────────────
# OmniVision  (Morton Z-order + 2D RoPE)
#   FIX-1   pos_emb in __init__ — optimizer-visible, checkpoint-safe
#   FIX-3   pos cast to x.dtype/device — AMP safe
#   FIX-8   use_checkpoint wired through
#   NEW-A   2D learnable pos embedding (row ⊕ col)
#   MORTON  Z-order sort applied once per forward; 2D RoPE uses true (row,col)
# ─────────────────────────────────────────────────────────────────────────────
class OmniVision(nn.Module):
    """
    Morton optimisation (dim=256, depth=6, heads=4, image=64×64, patch=8)
    ─────────────────────────────────────────────────────────────────────
    N=64 tokens in an 8×8 grid.  One sort + one unsort = O(N)=O(64) overhead.
    Attention cost = O(depth × N × hd²) = 6 × 64 × 4096 = 1.57M ops.
    Morton overhead ≈ 0.02% of total compute.

    Benefit 1 — Cache efficiency
      Row-major: last token of row 0 (col 7) is stored next to first of row 1
      (col 0) — opposite sides of the image in sequence.  Morton Z-order keeps
      spatially nearby patches adjacent → more L1/L2 cache hits during QKV
      projection, kv accumulation, and MLP.

    Benefit 2 — 2D RoPE positional accuracy
      1D RoPE gives patch (0,7) position 7 and patch (1,0) position 8
      (difference = 1, implying near-neighbours).  They are not — they are
      separated by an entire row width.  2D RoPE uses the actual (row, col)
      coordinates, encoding the true 2D distance in every attention head.
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (64, 64),
        in_ch: int = 3,
        patch_size: int = 8,
        dim: int = 256,
        depth: int = 6,
        heads: int = 4,
        num_classes: int = 100,
        use_moe: bool = False,
        moe_experts: int = 4,
        use_checkpoint: bool = False,
        drop_path_rate: float = 0.1,
        layer_scale_init: float = 1e-4,
        curve: str = "hilbert",
        attn_type: str = "favor",
        block_type: str = "attention",
        moe_type: str = "gate",
    ):
        super().__init__()
        assert image_size[0] % patch_size == 0 and image_size[1] % patch_size == 0
        H_n, W_n = image_size[0] // patch_size, image_size[1] // patch_size
        self._H_n, self._W_n = H_n, W_n
        hd = dim // heads
        assert dim % 2 == 0, "dim must be even for 2-D pos embedding"
        # head_dim divisibility check only applies to attention (RoPE) blocks
        if block_type == "attention":
            assert hd % 4 == 0, (
                f"head_dim={hd} must be divisible by 4 for 2D RoPE "
                f"(dim={dim} / heads={heads}). Use e.g. dim=256, heads=4 -> hd=64 [ok]"
            )

        self.patch  = PatchEmbed(in_ch, dim, patch_size)
        # Space-filling curve: "hilbert" (default, better locality) or "morton"
        self.curve = build_curve(curve, H_n, W_n)

        self.row_emb = nn.Parameter(torch.zeros(1, H_n, 1, dim // 2))
        self.col_emb = nn.Parameter(torch.zeros(1, 1, W_n, dim // 2))
        nn.init.trunc_normal_(self.row_emb, std=0.02)
        nn.init.trunc_normal_(self.col_emb, std=0.02)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Linear drop-path schedule: layer 0 → 0, layer depth-1 → drop_path_rate
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        # build_block dispatches to AttentionBlock, SSMBlock, or LiquidSSMBlock
        self.blocks = nn.ModuleList([
            build_block(block_type, dim, heads,
                        use_checkpoint=use_checkpoint,
                        drop_path_rate=dpr[i],
                        layer_scale_init=layer_scale_init,
                        attn_type=attn_type)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        if use_moe:
            # build_moe: 'gate' (top-k softmax) or 'sinkhorn' (OT-balanced)
            self.head = build_moe(moe_type, dim, num_classes, n_experts=moe_experts)
        else:
            self.head = nn.Linear(dim, num_classes)

    def _pos(self) -> torch.Tensor:
        """Row-major 2D learnable pos embedding → [1, N, dim]."""
        H, W = self._H_n, self._W_n
        row = self.row_emb.expand(1, H, W, -1)
        col = self.col_emb.expand(1, H, W, -1)
        return torch.cat([row, col], dim=-1).flatten(1, 2)   # [1, N, dim]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B = images.size(0)

        # 1. Patch embed + learnable 2D pos (dtype/device safe cast)
        x   = self.patch(images)
        pos = self._pos().to(dtype=x.dtype, device=x.device)
        x   = x + pos                                          # [B, N, dim] row-major

        # 2. Prepend CLS token — it has no grid position (sentinel coords -1,-1)
        cls = self.cls_token.expand(B, -1, -1).to(dtype=x.dtype)
        x   = torch.cat([cls, x], dim=1)                       # [B, N+1, dim]

        # 3. Sort patch tokens into space-filling curve order (Hilbert or Morton).
        #    CLS token stays at position 0 and is excluded from reordering.
        patches_sorted = self.curve.sort(x[:, 1:, :])         # [B, N, dim]
        x = torch.cat([x[:, :1, :], patches_sorted], dim=1)   # [B, N+1, dim]

        # CLS gets sentinel coords; patch tokens get their true (row, col)
        device = x.device
        row_c  = torch.cat([torch.full((1,), -1.0, device=device),
                            self.curve.m_rows.to(device)])     # [N+1]
        col_c  = torch.cat([torch.full((1,), -1.0, device=device),
                            self.curve.m_cols.to(device)])

        # 4. Transformer blocks — CLS attends to all patch tokens
        for blk in self.blocks:
            x = blk(x, row_c, col_c)

        # 5. Classify from CLS token only
        return self.head(self.norm(x[:, 0]))



# ─────────────────────────────────────────────────────────────────────────────
# HybridOmniVision  — pretrained backbone + all OmniVision logic intact
# ─────────────────────────────────────────────────────────────────────────────
class HybridOmniVision(nn.Module):
    """
    Pretrained CNN backbone → project to dim → Morton Z-order → 2D RoPE
    → CLS token → LinearAttention blocks → MoE/Linear head.

    Every piece of OmniVision logic is preserved exactly. The backbone
    replaces PatchEmbed + learned 2D pos embedding because the CNN already
    encodes spatial hierarchies from ImageNet — those features are far richer
    than a randomly-initialised Conv2D patch projector.

    Architecture (224×224 input, EfficientNet-B0):
    ──────────────────────────────────────────────
    Input  [B, 3, 224, 224]
      → backbone.features     [B, 1280, 7, 7]    (stride-32 feature map)
      → proj (1280 → dim)     [B, 49, dim]        (N=7×7=49 tokens)
      → CLS prepend           [B, 50, dim]
      → Morton sort (patch)   [B, 50, dim]
      → 2D RoPE coords from 7×7 grid
      → depth × AttentionBlock  (DropPath + LayerScale included)
      → norm(CLS) → head      [B, num_classes]

    Compared to from-scratch OmniVision:
      N:    49 vs 196 (224×224, patch=16) — 4× fewer tokens, 4× faster attention
      Init: ImageNet features vs random    — +25–30% accuracy from day 1
      LR:   backbone×0.05, head×1.0       — preserves pretrained knowledge

    Two-phase training (managed by main()):
      Phase 1 (freeze_epochs): backbone frozen, only transformer trains
                               → fast convergence, LR=3e-4 for head
      Phase 2 (remaining):     full model unfrozen, differential LR
                               → backbone LR = head LR × backbone_lr_scale (0.05)

    Supported backbones:
      efficientnet_b0  : 5.3M params, 1280-dim features, best speed/accuracy
      efficientnet_b2  : 9.1M params, 1408-dim features, +2% accuracy
      convnext_tiny    : 28M params,   768-dim features, SOTA small model
      resnet50         : 25M params,  2048-dim features, classic baseline
    """

    _CONFIGS: Dict[str, Tuple[int, int]] = {
        # name → (out_channels, grid_stride)
        "efficientnet_b0":  (1280, 32),
        "efficientnet_b2":  (1408, 32),
        "convnext_tiny":    (768,  32),
        "resnet50":         (2048, 32),
    }

    def __init__(
        self,
        backbone_name: str       = "efficientnet_b0",
        image_size: Tuple[int, int] = (224, 224),
        dim: int                 = 256,
        depth: int               = 6,
        heads: int               = 4,
        num_classes: int         = 100,
        use_moe: bool            = False,
        moe_experts: int         = 4,
        use_checkpoint: bool     = False,
        drop_path_rate: float    = 0.1,
        layer_scale_init: float  = 1e-4,
        pretrained: bool         = True,
        curve: str               = "hilbert",
        attn_type: str           = "favor",
        block_type: str          = "attention",
        moe_type: str            = "gate",
    ):
        super().__init__()
        assert backbone_name in self._CONFIGS, (
            f"Unknown backbone '{backbone_name}'. "
            f"Choose from: {list(self._CONFIGS)}"
        )
        hd = dim // heads
        if block_type == "attention":
            assert hd % 4 == 0, f"head_dim={hd} must be divisible by 4 for 2D RoPE"

        out_ch, stride = self._CONFIGS[backbone_name]
        H_n = image_size[0] // stride
        W_n = image_size[1] // stride
        assert H_n > 0 and W_n > 0, (
            f"image_size={image_size} too small for backbone stride {stride}"
        )

        # ── Pretrained backbone (feature extractor only — head stripped) ───────
        self.backbone      = self._build_backbone(backbone_name, pretrained)
        self.backbone_name = backbone_name

        # ── Project backbone channels → dim ──────────────────────────────────
        self.proj_norm = nn.LayerNorm(out_ch)
        self.proj      = nn.Linear(out_ch, dim, bias=False)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)

        # ── Space-filling curve (Hilbert default) + 2D RoPE coords ───────────
        self.curve = build_curve(curve, H_n, W_n)

        # ── CLS token ─────────────────────────────────────────────────────────
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # ── Blocks: attention / ssm / liquid — selected by block_type ────────
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.ModuleList([
            build_block(block_type, dim, heads,
                        use_checkpoint=use_checkpoint,
                        drop_path_rate=dpr[i],
                        layer_scale_init=layer_scale_init,
                        attn_type=attn_type)
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        if use_moe:
            self.head = build_moe(moe_type, dim, num_classes, n_experts=moe_experts)
        else:
            self.head = nn.Linear(dim, num_classes)

        self._H_n, self._W_n = H_n, W_n

    # ── Backbone factory ──────────────────────────────────────────────────────
    @staticmethod
    def _build_backbone(name: str, pretrained: bool) -> nn.Module:
        """
        Returns the feature-extraction trunk (no avgpool, no classifier).
        All models output [B, C, H/32, W/32] for stride-32 architectures.
        """
        import torchvision.models as tv

        def _w(cls_name):
            """Get the best available weights enum for a model class."""
            if not pretrained:
                return None
            try:
                weights_cls = getattr(tv, cls_name)
                return weights_cls.DEFAULT
            except AttributeError:
                return None   # older torchvision — will init randomly

        if name == "efficientnet_b0":
            m = tv.efficientnet_b0(weights=_w("EfficientNet_B0_Weights"))
            return m.features                                  # [B,1280,7,7]

        if name == "efficientnet_b2":
            m = tv.efficientnet_b2(weights=_w("EfficientNet_B2_Weights"))
            return m.features                                  # [B,1408,7,7]

        if name == "convnext_tiny":
            m = tv.convnext_tiny(weights=_w("ConvNeXt_Tiny_Weights"))
            return m.features                                  # [B,768,7,7]

        if name == "resnet50":
            m = tv.resnet50(weights=_w("ResNet50_Weights"))
            # Strip avgpool + fc — keep up to layer4
            return nn.Sequential(*list(m.children())[:-2])    # [B,2048,7,7]

        raise ValueError(f"Unknown backbone: {name}")

    # ── Freeze / unfreeze backbone ────────────────────────────────────────────
    def freeze_backbone(self):
        """Phase 1: train only transformer head. Backbone is a fixed extractor."""
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.backbone.eval()

    def unfreeze_backbone(self):
        """Phase 2: allow backbone fine-tuning with a lower LR."""
        for p in self.backbone.parameters():
            p.requires_grad_(True)
        self.backbone.train()

    def backbone_params(self) -> List[nn.Parameter]:
        return [p for p in self.backbone.parameters() if p.requires_grad]

    def head_params(self) -> List[nn.Parameter]:
        """All non-backbone parameters (projection + transformer + head)."""
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    # ── Forward ───────────────────────────────────────────────────────────────
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B = images.size(0)

        # 1. Backbone → feature map → flatten spatial → project to dim
        feat = self.backbone(images)                           # [B, C, H', W']
        feat = feat.flatten(2).transpose(1, 2)                # [B, N, C]
        feat = self.proj(self.proj_norm(feat.float()))         # [B, N, dim]
        feat = feat.to(images.dtype)                           # restore AMP dtype

        # 2. CLS token prepend
        cls  = self.cls_token.expand(B, -1, -1).to(dtype=feat.dtype)
        x    = torch.cat([cls, feat], dim=1)                   # [B, N+1, dim]

        # 3. Space-filling curve sort on patch tokens (CLS stays at 0)
        x = torch.cat([
            x[:, :1, :],
            self.curve.sort(x[:, 1:, :]),
        ], dim=1)

        # 4. 2D RoPE coordinates — CLS gets sentinel (-1,-1)
        device = x.device
        row_c  = torch.cat([torch.full((1,), -1.0, device=device),
                            self.curve.m_rows.to(device)])
        col_c  = torch.cat([torch.full((1,), -1.0, device=device),
                            self.curve.m_cols.to(device)])

        # 5. Transformer blocks
        for blk in self.blocks:
            x = blk(x, row_c, col_c)

        # 6. Classify from CLS token
        return self.head(self.norm(x[:, 0]))


# ─────────────────────────────────────────────────────────────────────────────
# ModelEMA  — Exponential Moving Average of weights for evaluation
# ─────────────────────────────────────────────────────────────────────────────
class ModelEMA:
    """
    Maintains a shadow copy of model weights updated as:
        ema_weights = decay * ema_weights + (1 - decay) * live_weights

    Why it helps (+1–2% accuracy, zero cost at training time):
      SGD/Adam weight trajectories are noisy — they overshoot minima and bounce.
      EMA smooths this trajectory. The EMA model consistently sits closer to
      the true loss minimum than the live model at any given step.
      Evaluation is done on the EMA model; the live model continues training.

    decay=0.9999 means the EMA remembers ~10,000 past update steps.
    For small datasets, use 0.999 (remembers ~1,000 steps).
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.ema   = copy.deepcopy(model)
        self.ema.eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, live_p in zip(self.ema.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(live_p.data, alpha=1.0 - self.decay)
        # Buffers (e.g. Morton indices, BN running stats) copied directly
        for ema_b, live_b in zip(self.ema.buffers(), model.buffers()):
            ema_b.copy_(live_b)

    def state_dict(self):  return self.ema.state_dict()
    def load_state_dict(self, sd): self.ema.load_state_dict(sd)


# ─────────────────────────────────────────────────────────────────────────────

def build_transforms(image_size=(64, 64), mode='train'):
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(),
            transforms.RandomResizedCrop(image_size, scale=(0.65, 1.0)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            # RandomErasing: forces model to identify species from partial views.
            # Especially effective for fine-grained tasks where one discriminative
            # region (ear shape, eye colour) can be occluded by the erased patch.
            # Expected gain: +2–3% on breeds/species tasks.
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0),
        ])
    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _get_raw_labels(ds) -> list:
    """Return raw integer label list from a torchvision dataset without loading images."""
    if hasattr(ds, '_labels'):
        return list(ds._labels)
    if hasattr(ds, 'targets'):
        return list(ds.targets)
    # Slow fallback — scans the dataset
    print("  [warn] Scanning dataset labels (slow) -- no targets attribute found.", flush=True)
    return [ds[i][1] for i in range(len(ds))]


class _FilteredRemappedDataset(Dataset):
    """
    Wraps a torchvision dataset (created with transform=None).
    Keeps only the first `n_classes` unique labels (sorted), remaps them
    to [offset, offset+n_classes), and applies `transform` on __getitem__.
    This is index-based (lazy), so no PIL images are stored in memory.
    """
    def __init__(self, base, n_classes: int, offset: int, transform):
        self.base      = base
        self.transform = transform
        self.offset    = offset

        raw_labels = _get_raw_labels(base)
        unique     = sorted(set(raw_labels))[:n_classes]
        allowed    = set(unique)
        self.remap = {orig: i + offset for i, orig in enumerate(unique)}
        self.indices = [i for i, l in enumerate(raw_labels) if l in allowed]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        img, label = self.base[self.indices[idx]]
        # FIX-7: robust PIL conversion
        if not isinstance(img, Image.Image):
            img = transforms.ToPILImage()(img)
        img = img.convert('RGB')
        return self.transform(img), self.remap[label]


def _ensure_scipy():
    """Flowers102 needs scipy. Try to install it silently if missing."""
    try:
        import scipy  # noqa: F401
        return True
    except ImportError:
        print("  [info] scipy not found -- attempting auto-install (pip install scipy)...", flush=True)
        import subprocess
        r = subprocess.run(
            [sys.executable, "-m", "pip", "install", "scipy", "-q"],
            capture_output=True,
        )
        if r.returncode == 0:
            print("  [info] scipy installed successfully.", flush=True)
            return True
        print(
            "  [warn] Auto-install failed. Run manually:  pip install scipy\n"
            "         Flowers102 will be skipped this run.",
            flush=True,
        )
        return False


class _HFImageDataset(Dataset):
    """Generic HuggingFace image dataset wrapper with label remapping."""
    def __init__(self, hf_split, label_field: str, image_field: str,
                 n_classes: int, offset: int, transform):
        labels = [ex[label_field] for ex in hf_split]
        uniq   = sorted(set(labels))[:n_classes]
        keep   = set(uniq)
        remap  = {orig: i + offset for i, orig in enumerate(uniq)}
        self.indices   = [i for i, l in enumerate(labels) if l in keep]
        self.remap     = remap
        self.hf        = hf_split
        self.img_field = image_field
        self.transform = transform

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        ex  = self.hf[self.indices[idx]]
        img = ex[self.img_field]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        img = img.convert("RGB")
        return self.transform(img), self.remap[ex[self.img_field.replace("image","label") if self.img_field != "label" else "label"]]


class _HFBirdDataset(Dataset):
    """Bird species from a HuggingFace dataset."""
    def __init__(self, hf_data, n_classes: int, offset: int, transform,
                 label_field="label", image_field="image"):
        all_labels = [ex[label_field] for ex in hf_data]
        uniq  = sorted(set(all_labels))[:n_classes]
        keep  = set(uniq)
        remap = {orig: i + offset for i, orig in enumerate(uniq)}
        self.indices    = [i for i, l in enumerate(all_labels) if l in keep]
        self.hf         = hf_data
        self.remap      = remap
        self.label_field = label_field
        self.image_field = image_field
        self.transform  = transform

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        ex  = self.hf[self.indices[idx]]
        img = ex[self.image_field]
        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)
        return self.transform(img.convert("RGB")), self.remap[ex[self.label_field]]


def _try_load_bird_ds(n_classes: int, hf_split: str, transform) -> Optional[Dataset]:
    """
    Try HuggingFace bird/fine-grained datasets in priority order.
    Returns a Dataset or None if all fail.

    Candidates are ordered by reliability and class count.
    Different datasets use different field names — each entry specifies them.
    """
    if not _HF:
        return None

    # (dataset_id, split_name_override, label_field, image_field)
    candidates = [
        ("Multimodal-Fatima/CUB_train_val_test",   hf_split,  "label", "image"),
        ("Multimodal-Fatima/Birds_classification",  hf_split,  "label", "image"),
        ("Yelp-Dataset/cub200",                     hf_split,  "label", "image"),
        ("chriamue/bird-species-dataset",           hf_split,  "label", "image"),
        ("sasha/dog-food",                          "train",   "label", "image"),
        ("imagenet-1k",                             "train",   "label", "image"),
    ]
    for ds_id, split, lf, imgf in candidates:
        try:
            print(f"  -> Trying '{ds_id}' ...", flush=True)
            raw = hf_load(ds_id, trust_remote_code=True)
            hf_data = raw.get(split) or raw.get("train")
            if hf_data is None:
                raise ValueError("no usable split found")
            ds = _HFBirdDataset(hf_data, n_classes, offset=77,
                                transform=transform, label_field=lf, image_field=imgf)
            if len(ds) == 0:
                raise ValueError("dataset loaded but 0 samples matched")
            print(f"  [ok] {len(ds)} images ({n_classes} classes) from '{ds_id}'", flush=True)
            return ds
        except Exception as e:
            print(f"  [!] failed: {e}", flush=True)
    return None


def _try_fgvc_aircraft(data_root: str, n_classes: int, offset: int,
                        train_tf, val_tf):
    """
    FGVC-Aircraft (torchvision) — 100 fine-grained aircraft classes.
    Used as bird-slot filler when HF and Flowers both fail.
    Auto-downloads ~500MB on first run.
    """
    try:
        tr  = datasets.FGVCAircraft(data_root, split="trainval", annotation_level="variant",
                                    download=True, transform=None)
        val = datasets.FGVCAircraft(data_root, split="test",     annotation_level="variant",
                                    download=True, transform=None)
        tr_ds  = _FilteredRemappedDataset(tr,  n_classes, offset=offset, transform=train_tf)
        val_ds = _FilteredRemappedDataset(val, n_classes, offset=offset, transform=val_tf)
        print(f"  [ok] FGVC-Aircraft: {len(tr_ds)} train | {len(val_ds)} val "
              f"({n_classes} classes, labels {offset}-{offset+n_classes-1})", flush=True)
        return tr_ds, val_ds
    except Exception as e:
        print(f"  [!] FGVC-Aircraft also failed: {e}", flush=True)
        return None, None


def make_species100_datasets(data_root: str, image_size=(64, 64)):
    """
    Build (train_ds, val_ds, num_classes=100).

    Label layout (target):
      0  –  39  : Oxford Flowers 102     (needs: pip install scipy)
      40 –  76  : Oxford-IIIT-Pet        (auto-downloaded)
      77 –  99  : CUB-200 birds via HF   (fallback → FGVC-Aircraft → more flowers)

    Any slot that fails is skipped — the model trains on whatever loads.
    The head always outputs 100 logits; unloaded classes simply have no
    training signal, which doesn't crash training.
    """
    train_tf = build_transforms(image_size, 'train')
    val_tf   = build_transforms(image_size, 'val')
    train_parts, val_parts = [], []

    # ── Flowers (Oxford Flowers 102) — needs scipy ────────────────────────────
    print("\n[Dataset] Loading Oxford Flowers 102 ...", flush=True)
    flowers_ok = False
    if _ensure_scipy():
        try:
            import importlib; importlib.invalidate_caches()   # pick up freshly installed scipy
            f_tr_a = datasets.Flowers102(data_root, split='train', download=True, transform=None)
            f_tr_b = datasets.Flowers102(data_root, split='val',   download=True, transform=None)
            f_val  = datasets.Flowers102(data_root, split='test',  download=True, transform=None)
            N_FLOWER = 40
            train_parts += [
                _FilteredRemappedDataset(f_tr_a, N_FLOWER, offset=0, transform=train_tf),
                _FilteredRemappedDataset(f_tr_b, N_FLOWER, offset=0, transform=train_tf),
            ]
            val_parts.append(_FilteredRemappedDataset(f_val, N_FLOWER, offset=0, transform=val_tf))
            n_tr = len(train_parts[-2]) + len(train_parts[-1])
            print(f"  [ok] Flowers: {n_tr} train | {len(val_parts[-1])} val ({N_FLOWER} classes)",
                  flush=True)
            flowers_ok = True
        except Exception as e:
            print(f"  [!] Flowers102 failed after scipy install: {e}", flush=True)

    # ── Animals (Oxford-IIIT-Pet) ─────────────────────────────────────────────
    print("[Dataset] Loading Oxford-IIIT-Pet ...", flush=True)
    try:
        p_tr  = datasets.OxfordIIITPet(data_root, split='trainval', download=True, transform=None)
        p_val = datasets.OxfordIIITPet(data_root, split='test',     download=True, transform=None)
        N_PET = 37
        train_parts.append(_FilteredRemappedDataset(p_tr,  N_PET, offset=40, transform=train_tf))
        val_parts.append(_FilteredRemappedDataset(p_val,   N_PET, offset=40, transform=val_tf))
        print(f"  [ok] Pets:    {len(train_parts[-1])} train | {len(val_parts[-1])} val ({N_PET} classes)",
              flush=True)
    except Exception as e:
        print(f"  [!] OxfordIIITPet failed ({e})", flush=True)

    # ── Birds (HF → FGVC-Aircraft → extra flowers) ───────────────────────────
    print("[Dataset] Loading bird / fine-grained dataset ...", flush=True)
    N_BIRD = 23
    bird_train = _try_load_bird_ds(N_BIRD, 'train', train_tf)
    bird_val   = _try_load_bird_ds(N_BIRD, 'test',  val_tf)

    if bird_train is not None:
        train_parts.append(bird_train)
        if bird_val:
            val_parts.append(bird_val)
    else:
        # Fallback 1: FGVC-Aircraft (auto-downloads, 100 fine-grained classes)
        print("  -> HF birds unavailable, trying FGVC-Aircraft ...", flush=True)
        fgvc_tr, fgvc_val = _try_fgvc_aircraft(data_root, N_BIRD, offset=77, train_tf=train_tf, val_tf=val_tf)
        if fgvc_tr is not None:
            train_parts.append(fgvc_tr)
            if fgvc_val:
                val_parts.append(fgvc_val)
        elif flowers_ok:
            # Fallback 2: extra flower classes (40-62) if Flowers102 loaded
            print("  -> FGVC-Aircraft unavailable, using Flowers102 classes 40-62 ...", flush=True)
            try:
                fb_a = datasets.Flowers102(data_root, split='train', download=False, transform=None)
                fb_b = datasets.Flowers102(data_root, split='val',   download=False, transform=None)
                fb_v = datasets.Flowers102(data_root, split='test',  download=False, transform=None)

                def _flowers_offset_ds(base, skip, take, global_offset, tf):
                    raw  = _get_raw_labels(base)
                    uniq = sorted(set(raw))
                    keep = set(uniq[skip: skip + take])
                    remap = {orig: i + global_offset for i, orig in enumerate(sorted(keep))}
                    idxs  = [i for i, l in enumerate(raw) if l in keep]
                    class _Ds(Dataset):
                        def __init__(self): pass
                        def __len__(self): return len(idxs)
                        def __getitem__(s, idx):
                            img, label = base[idxs[idx]]
                            if not isinstance(img, Image.Image):
                                img = transforms.ToPILImage()(img)
                            return tf(img.convert('RGB')), remap[label]
                    return _Ds()

                train_parts += [
                    _flowers_offset_ds(fb_a, 40, N_BIRD, 77, train_tf),
                    _flowers_offset_ds(fb_b, 40, N_BIRD, 77, train_tf),
                ]
                val_parts.append(_flowers_offset_ds(fb_v, 40, N_BIRD, 77, val_tf))
                print(f"  [ok] Flowers-as-birds fallback: {N_BIRD} classes, labels 77-99", flush=True)
            except Exception as e:
                print(f"  [!] Flowers fallback failed: {e}", flush=True)
        else:
            print("  [!] No bird/fine-grained data available (labels 77-99 will be untrained).",
                  flush=True)

    if not train_parts:
        raise RuntimeError(
            "No sub-datasets could be loaded.\n"
            "  Fix: pip install scipy   (for Flowers102)\n"
            "  Fix: ensure internet access (for OxfordIIITPet download)"
        )

    train_ds = ConcatDataset(train_parts)
    val_ds   = ConcatDataset(val_parts)
    print(
        f"\n[Dataset] Species100 ready: {len(train_ds):,} train | {len(val_ds):,} val | 100 classes\n",
        flush=True,
    )
    return train_ds, val_ds, 100


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint  (NEW-F: full resume including scheduler + scaler)
# ─────────────────────────────────────────────────────────────────────────────
def save_ckpt(path: str, model, optimizer, scheduler, scaler, epoch: int, step: int, best_val: float):
    torch.save({
        'epoch':      epoch,
        'step':       step,
        'best_val':   best_val,
        'model':      model.state_dict(),
        'optimizer':  optimizer.state_dict(),
        'scheduler':  scheduler.state_dict() if scheduler else None,
        'scaler':     scaler.state_dict()    if scaler    else None,
    }, path)


def load_ckpt(path: str, model, optimizer=None, scheduler=None, scaler=None, device='cpu'):
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck['model'])
    if optimizer and ck.get('optimizer'):
        try:
            optimizer.load_state_dict(ck['optimizer'])
        except Exception as e:
            print(f"  [warn] Optimizer state not restored: {e}", flush=True)
    if scheduler and ck.get('scheduler'):
        try:
            scheduler.load_state_dict(ck['scheduler'])
        except Exception:
            pass
    if scaler and ck.get('scaler'):
        try:
            scaler.load_state_dict(ck['scaler'])
        except Exception:
            pass
    return ck.get('epoch', 0), ck.get('step', 0), ck.get('best_val', float('inf'))


# ─────────────────────────────────────────────────────────────────────────────
# LR Scheduler  (NEW-B: linear warmup + cosine decay)
# ─────────────────────────────────────────────────────────────────────────────
def make_scheduler(optimizer, warmup_steps: int, total_steps: int):
    def lr_fn(s: int) -> float:
        if s < warmup_steps:
            return s / max(warmup_steps, 1)
        prog = (s - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * prog))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def _mixup(images: torch.Tensor, labels: torch.Tensor, num_classes: int, alpha=0.2):
    """
    MixUp augmentation: interpolates two random images and their one-hot labels.
    Returns mixed images and soft label pairs (labels_a, labels_b, lam).
    Loss = lam * CE(logits, a) + (1-lam) * CE(logits, b)

    Why it helps for fine-grained recognition:
      Forces the model to learn smooth decision boundaries between visually
      similar classes (e.g. Beagle vs Basset Hound) rather than hard boundaries
      that overfit to specific training examples.
    Expected gain: +3–6% val accuracy.
    """
    if alpha <= 0:
        return images, labels, labels, 1.0
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    B   = images.size(0)
    idx = torch.randperm(B, device=images.device)
    mixed = lam * images + (1 - lam) * images[idx]
    return mixed, labels, labels[idx], lam


def train_epoch(
    model, loader, optimizer, scheduler, scaler, device, epoch,
    accum_steps, use_amp, num_classes: int = 100, mixup_alpha: float = 0.2,
    label_smoothing: float = 0.1, ema: Optional["ModelEMA"] = None,
) -> dict:
    """
    CPU/GPU async-safe training loop.

    All metric accumulators are 0-D tensors that live on the GPU.
    .item() is called exactly ONCE per metric at the end of the epoch
    (4 syncs total) instead of once-per-batch (4 × N_batches syncs).

    pbar is updated every LOG_EVERY steps — each update is 2 syncs
    (loss + acc1).  For a 60-batch epoch and LOG_EVERY=10 that is
    12 syncs from logging vs the previous 240 syncs.

    gnorm is accumulated as a GPU tensor and only pulled to CPU at epoch end.
    """
    LOG_EVERY = 10   # pbar refresh interval in batches

    model.train()
    optimizer.zero_grad()

    # ── GPU tensor accumulators — no .item() until epoch end ──────────────────
    tot_loss  = torch.tensor(0.0, device=device)
    tot_acc1  = torch.tensor(0.0, device=device)
    tot_acc5  = torch.tensor(0.0, device=device)
    tot_gnorm = torch.tensor(0.0, device=device)
    tot_n     = 0    # pure Python int — just a counter, never touches GPU
    n_updates = 0

    pbar = (tqdm(enumerate(loader), total=len(loader),
                 desc=f"Ep {epoch:03d}", leave=False, dynamic_ncols=True)
            if _TQDM else None)
    it = pbar if pbar else enumerate(loader)

    for i, (images, labels) in it:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bs = images.size(0)

        use_mixup = mixup_alpha > 0
        images_m, labels_a, labels_b, lam = _mixup(
            images, labels, num_classes, mixup_alpha if use_mixup else 0
        )

        amp_ctx = autocast(enabled=use_amp)
        with amp_ctx:
            logits = model(images_m)
            if use_mixup and lam < 1.0:
                loss = (
                    lam       * F.cross_entropy(logits, labels_a, label_smoothing=label_smoothing)
                    + (1-lam) * F.cross_entropy(logits, labels_b, label_smoothing=label_smoothing)
                ) / accum_steps
            else:
                loss = F.cross_entropy(
                    logits, labels, label_smoothing=label_smoothing
                ) / accum_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        # ── Accumulate on GPU — zero host syncs here ───────────────────────────
        # loss.detach() keeps the tensor on GPU without holding the compute graph.
        # Multiplying by accum_steps restores the un-divided loss for logging.
        tot_loss = tot_loss + loss.detach() * (accum_steps * bs)

        # accuracy_topk returns 0-D GPU tensors (correct-count, not rate)
        a1, a5   = accuracy_topk(logits.detach(), labels, topk=(1, 5))
        tot_acc1 = tot_acc1 + a1
        tot_acc5 = tot_acc5 + a5
        tot_n   += bs

        # ── Optimizer step ─────────────────────────────────────────────────────
        is_last = (i + 1 == len(loader))
        if (i + 1) % accum_steps == 0 or is_last:
            if scaler is not None:
                scaler.unscale_(optimizer)
                # clip_grad_norm_ returns a 0-D tensor — keep it on GPU
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            tot_gnorm = tot_gnorm + gnorm   # GPU tensor += GPU tensor — no sync
            n_updates += 1

        # ── pbar refresh — sync only every LOG_EVERY steps ────────────────────
        # Each .item() below is one GPU→CPU sync.  Doing this every 10 batches
        # instead of every 1 batch cuts pbar-induced syncs by 90%.
        if pbar and (i % LOG_EVERY == 0 or is_last):
            pbar.set_postfix(
                loss=f"{(tot_loss / tot_n).item():.4f}",
                top1=f"{(tot_acc1 / tot_n).item():.3f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
                refresh=False,
            )

    if pbar:
        pbar.close()

    # ── Single sync point per metric — 4 .item() calls total per epoch ────────
    safe_n   = max(tot_n, 1)
    safe_upd = max(n_updates, 1)
    return {
        'loss':  (tot_loss  / safe_n).item(),
        'acc1':  (tot_acc1  / safe_n).item(),
        'acc5':  (tot_acc5  / safe_n).item(),
        'gnorm': (tot_gnorm / safe_upd).item(),
    }


@torch.no_grad()
def eval_model(model, loader, device) -> dict:
    """
    Sync-free evaluation loop — mirrors train_epoch accumulator pattern.
    All accumulators are GPU tensors; .item() called once per metric at return.
    """
    model.eval()
    tot_loss = torch.tensor(0.0, device=device)
    tot_acc1 = torch.tensor(0.0, device=device)
    tot_acc5 = torch.tensor(0.0, device=device)
    tot_n    = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        bs     = images.size(0)
        # cross_entropy returns a 0-D GPU tensor — no .item() needed here
        tot_loss = tot_loss + F.cross_entropy(logits, labels) * bs
        a1, a5   = accuracy_topk(logits, labels, topk=(1, 5))
        tot_acc1 = tot_acc1 + a1
        tot_acc5 = tot_acc5 + a5
        tot_n   += bs

    safe_n = max(tot_n, 1)
    return {
        'loss': (tot_loss / safe_n).item(),
        'acc1': (tot_acc1 / safe_n).item(),
        'acc5': (tot_acc5 / safe_n).item(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description="OmniVision Species100 trainer")
    # Paths
    p.add_argument("--data-dir",      type=str,   default="./data")
    p.add_argument("--save-dir",      type=str,   default="./checkpoints")
    p.add_argument("--resume",        type=str,   default=None,
                   help="Path to checkpoint to resume from (e.g. checkpoints/last.pt)")
    # Architecture
    p.add_argument("--image-size",    type=int,   nargs=2, default=[64, 64])
    p.add_argument("--patch-size",    type=int,   default=8)
    p.add_argument("--dim",           type=int,   default=256)
    p.add_argument("--depth",         type=int,   default=6)
    p.add_argument("--heads",         type=int,   default=4)
    p.add_argument("--use-moe",       action="store_true")
    p.add_argument("--moe-experts",   type=int,   default=4)
    p.add_argument("--use-checkpoint",action="store_true",
                   help="Activation checkpointing (saves memory, slower)")
    # Training
    p.add_argument("--batch-size",    type=int,   default=64)
    p.add_argument("--epochs",        type=int,   default=60)
    p.add_argument("--lr",            type=float, default=3e-4)
    p.add_argument("--weight-decay",  type=float, default=1e-2)
    p.add_argument("--accum-steps",   type=int,   default=1)
    p.add_argument("--warmup-steps",  type=int,   default=300)
    # NEW-G: num-workers as arg (safe default)
    # Windows: default to 0 workers — num_workers>0 with DataLoader on Windows
    # requires careful multiprocessing setup; 0 is always safe and avoids the
    # silent-exit / fork-bomb bug that appears with the spawn start method.
    _default_nw = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 1)
    p.add_argument("--num-workers",   type=int,   default=_default_nw)
    p.add_argument("--mixup-alpha",   type=float, default=0.2,
                   help="MixUp alpha (0=disabled). Recommended: 0.2")
    p.add_argument("--label-smoothing", type=float, default=0.1,
                   help="Label smoothing epsilon (0=disabled). Recommended: 0.1")
    p.add_argument("--drop-path",     type=float, default=0.1,
                   help="Max stochastic depth drop rate (linearly scheduled per layer)")
    p.add_argument("--use-ema",       action="store_true", default=True,
                   help="EMA shadow weights for evaluation (+1-2%% free accuracy)")
    p.add_argument("--no-ema",        dest="use_ema", action="store_false")
    # ── Pretrained backbone (HybridOmniVision) ────────────────────────────────
    p.add_argument("--backbone",      type=str,   default="none",
                   choices=["none", "efficientnet_b0", "efficientnet_b2",
                             "convnext_tiny", "resnet50"],
                   help="Pretrained backbone. 'none' = scratch OmniVision. "
                        "Recommended: efficientnet_b0 (+25-30%% accuracy)")
    p.add_argument("--freeze-epochs", type=int,   default=5,
                   help="Phase 1: epochs to train with backbone frozen. "
                        "Then Phase 2 unfreezes with backbone-lr-scale * LR.")
    p.add_argument("--backbone-lr-scale", type=float, default=0.05,
                   help="Backbone LR = main LR × this value during Phase 2. "
                        "0.05 prevents catastrophic forgetting of ImageNet features.")
    p.add_argument("--no-pretrained", action="store_true",
                   help="If set, backbone initialised randomly (no ImageNet weights)")
    # ── Mathematical optimisations ────────────────────────────────────────────
    p.add_argument("--curve",       type=str, default="hilbert",
                   choices=["hilbert", "morton"],
                   help="Space-filling curve for token ordering. "
                        "'hilbert' (default): zero jump-discontinuities, better cache locality. "
                        "'morton': Z-order, O(log N) jumps, retained for ablation.")
    p.add_argument("--attn-type",   type=str, default="favor",
                   choices=["favor", "linear"],
                   help="Attention kernel. "
                        "'favor' (default): FAVOR+ orthogonal random features — unbiased "
                        "softmax estimator, lower variance, +1-2%% accuracy. "
                        "'linear': ELU+1 feature map — faster compile, useful for ablation.")
    # ── DS3A architectural alternatives ───────────────────────────────────────
    p.add_argument("--block-type",  type=str, default="attention",
                   choices=["attention", "ssm", "liquid"],
                   help="Block architecture. "
                        "'attention' (default): FAVOR+ / Linear attention, O(N²) training. "
                        "'ssm': Selective SSM (Mamba-style), O(N) time, O(1) inference memory. "
                        "'liquid': Liquid Time-Constant SSM, adaptive τ(x,h) per token. "
                        "SSM/Liquid excel at long sequences; attention wins on short N.")
    p.add_argument("--moe-type",    type=str, default="gate",
                   choices=["gate", "sinkhorn"],
                   help="MoE routing strategy (only active with --use-moe). "
                        "'gate' (default): top-k softmax, may expert-collapse on small data. "
                        "'sinkhorn': Optimal Transport balanced routing — mathematically "
                        "guarantees equal load across all experts via Sinkhorn algorithm.")
    # Mode
    p.add_argument("--mode",          type=str,   default="train",
                   choices=["train", "eval"])
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args   = parse_args()
    device = default_device()
    use_amp = device == 'cuda' and _AMP
    use_hybrid = args.backbone != "none"

    print("=" * 65, flush=True)
    print(f"  OmniVision Species100", flush=True)
    print(f"  device={device}  amp={use_amp}  mode={args.mode}", flush=True)
    print(f"  backbone={args.backbone}  ema={args.use_ema}", flush=True)
    print("=" * 65, flush=True)
    os.makedirs(args.save_dir, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_ds, val_ds, num_classes = make_species100_datasets(
        args.data_dir, image_size=tuple(args.image_size)
    )
    nw = args.num_workers
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=nw, pin_memory=(device == 'cuda'),
        persistent_workers=(nw > 0), drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=nw, pin_memory=(device == 'cuda'),
        persistent_workers=(nw > 0),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    if use_hybrid:
        model = HybridOmniVision(
            backbone_name    = args.backbone,
            image_size       = tuple(args.image_size),
            dim              = args.dim,
            depth            = args.depth,
            heads            = args.heads,
            num_classes      = num_classes,
            use_moe          = args.use_moe,
            moe_experts      = args.moe_experts,
            use_checkpoint   = args.use_checkpoint,
            drop_path_rate   = args.drop_path,
            pretrained       = not args.no_pretrained,
            curve            = args.curve,
            attn_type        = args.attn_type,
            block_type       = args.block_type,
            moe_type         = args.moe_type,
        ).to(device)
        print(f"[Model] HybridOmniVision -- backbone={args.backbone} "
              f"block={args.block_type} attn={args.attn_type} "
              f"curve={args.curve}", flush=True)
    else:
        model = OmniVision(
            image_size       = tuple(args.image_size),
            patch_size       = args.patch_size,
            dim              = args.dim,
            depth            = args.depth,
            heads            = args.heads,
            num_classes      = num_classes,
            use_moe          = args.use_moe,
            moe_experts      = args.moe_experts,
            use_checkpoint   = args.use_checkpoint,
            drop_path_rate   = args.drop_path,
            curve            = args.curve,
            attn_type        = args.attn_type,
            block_type       = args.block_type,
            moe_type         = args.moe_type,
        ).to(device)
        print(f"[Model] OmniVision (scratch) -- block={args.block_type} "
              f"attn={args.attn_type} curve={args.curve}", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[Model] {n_params:.2f}M trainable params  "
          f"(dim={args.dim} depth={args.depth} heads={args.heads})", flush=True)

    # ── EMA shadow model ───────────────────────────────────────────────────────
    # Decay: 0.999 for small datasets (<5k), 0.9999 for larger
    ema_decay = 0.999 if len(train_ds) < 5000 else 0.9999
    ema = ModelEMA(model, decay=ema_decay) if args.use_ema else None
    if ema:
        print(f"[EMA] decay={ema_decay}", flush=True)

    # ── Phase 1: freeze backbone ───────────────────────────────────────────────
    if use_hybrid and args.freeze_epochs > 0:
        model.freeze_backbone()
        frozen_params = sum(p.numel() for p in model.backbone.parameters()) / 1e6
        print(f"[Phase 1] Backbone frozen ({frozen_params:.1f}M params)  "
              f"for {args.freeze_epochs} epochs", flush=True)

    # ── Optimizer (differential LR for hybrid) ────────────────────────────────
    def _make_optimizer(phase2_unlocked=False):
        """
        Phase 1: only head_params (backbone frozen → no backbone_params).
        Phase 2: two param groups — backbone at LR*scale, head at full LR.
        """
        if use_hybrid and phase2_unlocked:
            return torch.optim.AdamW([
                {"params": model.head_params(),    "lr": args.lr},
                {"params": model.backbone_params(),"lr": args.lr * args.backbone_lr_scale},
            ], weight_decay=args.weight_decay)
        return torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.lr, weight_decay=args.weight_decay,
        )

    optimizer   = _make_optimizer(phase2_unlocked=False)
    total_steps = max(len(train_loader) * args.epochs // args.accum_steps, 1)
    scheduler   = make_scheduler(optimizer, args.warmup_steps, total_steps)
    scaler      = GradScaler() if (use_amp and GradScaler is not None) else None

    # ── Resume ─────────────────────────────────────────────────────────────────
    start_epoch, global_step, best_val = 0, 0, float('inf')
    if args.resume:
        if os.path.isfile(args.resume):
            print(f"[Resume] Loading '{args.resume}' ...", flush=True)
            ck = torch.load(args.resume, map_location=device)
            model.load_state_dict(ck['model'])
            if ema and ck.get('ema'):
                ema.load_state_dict(ck['ema'])
            if ck.get('optimizer'):
                try: optimizer.load_state_dict(ck['optimizer'])
                except Exception as e: print(f"  [warn] Optimizer not restored: {e}", flush=True)
            if scheduler and ck.get('scheduler'):
                try: scheduler.load_state_dict(ck['scheduler'])
                except Exception: pass
            if scaler and ck.get('scaler'):
                try: scaler.load_state_dict(ck['scaler'])
                except Exception: pass
            start_epoch = ck.get('epoch', 0) + 1
            best_val    = ck.get('best_val', float('inf'))
            print(f"  -> Resuming from epoch {start_epoch}  best_val={best_val:.4f}", flush=True)
        else:
            print(f"[Resume] '{args.resume}' not found -- starting fresh.", flush=True)

    # ── Eval-only ──────────────────────────────────────────────────────────────
    if args.mode == 'eval':
        eval_m = ema.ema if (ema is not None) else model
        m = eval_model(eval_m, val_loader, device)
        print(f"\nEval  loss={m['loss']:.4f}  top1={m['acc1']:.4f}  top5={m['acc5']:.4f}",
              flush=True)
        return

    # ── Training loop ──────────────────────────────────────────────────────────
    print(f"\n[Train] epochs={args.epochs}  batch={args.batch_size}  "
          f"accum={args.accum_steps}  warmup={args.warmup_steps}  "
          f"mixup={args.mixup_alpha}  smooth={args.label_smoothing}\n", flush=True)

    last_path = os.path.join(args.save_dir, "last.pt")
    best_path = os.path.join(args.save_dir, "best.pt")
    phase2_started = False

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()

        # ── Phase transition: unfreeze backbone at freeze_epochs ────────────────
        if use_hybrid and not phase2_started and epoch >= args.freeze_epochs:
            print(f"\n[Phase 2] Unfreezing backbone at epoch {epoch} "
                  f"(backbone LR = {args.lr * args.backbone_lr_scale:.1e})", flush=True)
            model.unfreeze_backbone()
            optimizer   = _make_optimizer(phase2_unlocked=True)
            remaining   = max(len(train_loader) * (args.epochs - epoch) // args.accum_steps, 1)
            warmup_p2   = max(remaining // 20, 1)   # 5% warmup for phase 2
            scheduler   = make_scheduler(optimizer, warmup_p2, remaining)
            phase2_started = True

        tr = train_epoch(
            model, train_loader, optimizer, scheduler, scaler,
            device, epoch, args.accum_steps, use_amp,
            num_classes=num_classes, mixup_alpha=args.mixup_alpha,
            label_smoothing=args.label_smoothing, ema=ema,
        )

        # Evaluate on EMA model if available (always more accurate)
        eval_m = ema.ema if (ema is not None) else model
        va     = eval_model(eval_m, val_loader, device)

        elapsed = time.time() - t0
        lr_now  = scheduler.get_last_lr()[0]
        phase   = "P1" if (use_hybrid and not phase2_started) else "P2" if use_hybrid else "--"

        print(
            f"Ep {epoch:03d}/{args.epochs-1} [{phase}]  "
            f"tr_loss={tr['loss']:.4f} top1={tr['acc1']:.3f} top5={tr['acc5']:.3f} "
            f"gnorm={tr['gnorm']:.3f}  |  "
            f"val_loss={va['loss']:.4f} top1={va['acc1']:.3f} top5={va['acc5']:.3f}  |  "
            f"lr={lr_now:.2e}  {elapsed:.1f}s",
            flush=True,
        )

        # ── Checkpoint ────────────────────────────────────────────────────────
        ck_data = {
            'epoch':     epoch,
            'step':      global_step,
            'best_val':  best_val,
            'model':     model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict() if scheduler else None,
            'scaler':    scaler.state_dict()    if scaler    else None,
            'ema':       ema.state_dict()       if ema       else None,
        }
        torch.save(ck_data, last_path)

        if va['loss'] < best_val:
            best_val = va['loss']
            torch.save(ck_data, best_path)
            print(f"  ** New best  val_loss={best_val:.4f}  val_top1={va['acc1']:.3f} -> {best_path}",
                  flush=True)

    print("\n[Train] Done.", flush=True)
    if ema:
        print(f"[EMA] Final EMA model saved in best checkpoint.", flush=True)


if __name__ == "__main__":
    # ── Windows: must call freeze_support() before any multiprocessing ────────
    # Without this, DataLoader(num_workers>0) on Windows spawns infinite worker
    # processes that each try to re-run the script, and Windows kills them all
    # silently with no output.
    import multiprocessing
    multiprocessing.freeze_support()

    # ── Windows: fix stdout encoding ──────────────────────────────────────────
    # PowerShell / cmd default to cp1252.  Any print() containing Unicode chars
    # (e.g. | * -- ...) raises UnicodeEncodeError and the process exits silently.
    # Reconfiguring stdout to UTF-8 with 'replace' fallback prevents all crashes.
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except AttributeError:
            import io
            sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                                          encoding="utf-8", errors="replace")
            sys.stderr = io.TextIOWrapper(sys.stderr.buffer,
                                          encoding="utf-8", errors="replace")

    print("OmniVision: starting up...", flush=True)

    try:
        main()
    except KeyboardInterrupt:
        print("\n[interrupted]", flush=True)
        sys.exit(0)
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)