"""
intention_core.py — Shared Intention Mechanism Implementation
=============================================================
Core implementation of the Intention mechanism from:
  Garnelo & Czarnecki (2023), "Exploring the Space of Key-Value-Query Models with Intention"
  arxiv.org/abs/2305.10203

The key formula:  output = Q (K^T K + αI)^{-1} K^T V

This is the closed-form solution to regularised least squares, replacing
the softmax-based attention mechanism with a direct linear solve.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class IntentionLayer(nn.Module):
    """
    Core Intention mechanism: regularised least squares in KVQ framework.

    Unlike attention (softmax-weighted average), this computes the optimal
    linear predictor via closed-form solution:

        output = Q [K^T K + α I]^{-1} K^T V

    Advantages for tabular data:
      - Non-smooth decision boundaries (no softmax forcing smoothness)
      - Implicit feature selection via spectral regularisation
      - Coordinate-system aware (rotation variant — preserves feature semantics)
    """

    def __init__(self, hidden_dim: int, alpha: float = 0.01,
                 normalize_qkv: bool = True, use_layer_norm: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = nn.Parameter(torch.tensor(alpha))  # Learnable regularisation
        self.normalize_qkv = normalize_qkv

        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()

        self._reset_parameters()

    def _reset_parameters(self):
        for module in [self.W_q, self.W_k, self.W_v, self.W_o]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        if self.normalize_qkv:
            Q = F.normalize(Q, p=2, dim=-1)
            K = F.normalize(K, p=2, dim=-1)
            V = F.normalize(V, p=2, dim=-1)

        if mask is not None:
            mask_expanded = mask.unsqueeze(-1)
            K = K * mask_expanded
            V = V * mask_expanded

        # Vectorised Gram matrix: K^T K for each batch
        KtK = torch.bmm(K.transpose(1, 2), K)  # (B, d, d)
        eye = torch.eye(self.hidden_dim, device=x.device, dtype=x.dtype)
        regularised = KtK + torch.abs(self.alpha) * eye.unsqueeze(0)

        # Solve (K^T K + αI) X = K^T  =>  X = (K^T K + αI)^{-1} K^T
        KtV = torch.bmm(K.transpose(1, 2), V)  # (B, d, d)
        try:
            solution = torch.linalg.solve(regularised, KtV)  # (B, d, d)
        except RuntimeError:
            solution = torch.bmm(torch.linalg.pinv(regularised), KtV)

        output = torch.bmm(Q, solution)  # (B, seq_len, d)
        output = self.W_o(output)
        output = self.layer_norm(output)
        return output


class IntentionBlock(nn.Module):
    """Transformer-style block with Intention instead of attention."""

    def __init__(self, hidden_dim: int, ffn_dim: int, alpha: float = 0.01,
                 dropout: float = 0.1):
        super().__init__()
        self.intention = IntentionLayer(hidden_dim, alpha=alpha)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        residual = x
        x = self.norm1(x)
        x = self.intention(x, mask)
        x = self.dropout(x) + residual

        residual = x
        x = self.norm2(x)
        x = self.ffn(x) + residual
        return x


class TabularEmbedding(nn.Module):
    """Embed each tabular feature independently, then stack as sequence."""

    def __init__(self, n_features: int, hidden_dim: int):
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim
        self.feature_embeddings = nn.ModuleList([
            nn.Sequential(nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim))
            for _ in range(n_features)
        ])
        self.positional = nn.Parameter(torch.randn(1, n_features, hidden_dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = []
        for i in range(self.n_features):
            feat = x[:, i].unsqueeze(-1)
            embedded.append(self.feature_embeddings[i](feat))
        embedded = torch.stack(embedded, dim=1)
        return embedded + self.positional


class TabularInformer(nn.Module):
    """
    Full Intention-based model for tabular classification/regression.

    Architecture:
      Input → TabularEmbedding → [IntentionBlock] × n_layers → Pool → Head
    """

    def __init__(self, n_features: int, n_classes: int, hidden_dim: int = 64,
                 n_layers: int = 2, ffn_dim: int = 128, alpha: float = 0.01,
                 dropout: float = 0.1, task: str = "classification"):
        super().__init__()
        self.task = task
        self.embedding = TabularEmbedding(n_features, hidden_dim)
        self.blocks = nn.ModuleList([
            IntentionBlock(hidden_dim, ffn_dim, alpha, dropout)
            for _ in range(n_layers)
        ])
        self.pool_norm = nn.LayerNorm(hidden_dim)
        out_dim = n_classes if task == "classification" else 1
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        h = self.embedding(x)
        for block in self.blocks:
            h = block(h)
        h = self.pool_norm(h.mean(dim=1))
        return self.head(h)

    def get_feature_importance(self, x: torch.Tensor) -> torch.Tensor:
        """Gradient-based feature importance via input perturbation."""
        x_input = x.clone().requires_grad_(True)
        output = self.forward(x_input)
        if self.task == "classification":
            output = output.softmax(dim=-1)
            target = output.max(dim=-1).values
        else:
            target = output.squeeze()
        target.sum().backward()
        return x_input.grad.abs().mean(dim=0)


class StandardAttentionLayer(nn.Module):
    """Standard scaled dot-product attention for comparison."""

    def __init__(self, hidden_dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_dim)

    def forward(self, x, mask=None):
        B, S, _ = x.shape
        Q = self.W_q(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.W_k(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.W_v(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(1).unsqueeze(2) == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        out = out.transpose(1, 2).contiguous().view(B, S, self.hidden_dim)
        return self.layer_norm(self.W_o(out))


class TabularTransformer(nn.Module):
    """Standard transformer for tabular data (baseline comparison)."""

    def __init__(self, n_features, n_classes, hidden_dim=64, n_layers=2,
                 ffn_dim=128, n_heads=4, dropout=0.1, task="classification"):
        super().__init__()
        self.task = task
        self.embedding = TabularEmbedding(n_features, hidden_dim)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleList([
                StandardAttentionLayer(hidden_dim, n_heads, dropout),
                nn.LayerNorm(hidden_dim),
                nn.Sequential(
                    nn.Linear(hidden_dim, ffn_dim), nn.GELU(),
                    nn.Dropout(dropout), nn.Linear(ffn_dim, hidden_dim), nn.Dropout(dropout)
                ),
                nn.LayerNorm(hidden_dim)
            ]))
        self.pool_norm = nn.LayerNorm(hidden_dim)
        out_dim = n_classes if task == "classification" else 1
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, out_dim)
        )

    def forward(self, x):
        h = self.embedding(x)
        for attn, norm1, ffn, norm2 in self.blocks:
            h = attn(norm1(h)) + h
            h = ffn(norm2(h)) + h
        h = self.pool_norm(h.mean(dim=1))
        return self.head(h)


# ============================================================================
# Causal (autoregressive) variants for language modelling
# ============================================================================

class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention (GPT-style).

    Used in MiniGPT and HybridMiniGPT for standard attention layers.
    """

    def __init__(self, hidden_dim: int, n_heads: int, max_seq_len: int,
                 dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.hidden_dim = hidden_dim

        self.W_qkv = nn.Linear(hidden_dim, 3 * hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)

        mask = torch.triu(torch.ones(max_seq_len, max_seq_len), diagonal=1).bool()
        self.register_buffer('mask', mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.W_qkv(x)
        Q, K, V = qkv.chunk(3, dim=-1)

        Q = Q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        import math
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.mask[:T, :T].unsqueeze(0).unsqueeze(1), float('-inf'))
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)

        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.W_o(out))


class CausalIntentionLayer(nn.Module):
    """Intention mechanism adapted for causal (autoregressive) language modelling.

    For position t, only keys/values at positions j <= t are used:
        output_t = Q_t (K_t^T K_t + αI)^{-1} K_t^T V_t

    This is O(T * d^2) per position — slower than standard attention for text,
    but provides the closed-form regression advantage for structured reasoning.
    """

    def __init__(self, hidden_dim: int, max_seq_len: int, alpha: float = 0.01,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        eye = torch.eye(D, device=x.device)
        alpha = torch.abs(self.alpha)

        outputs = []
        for t in range(T):
            K_t = K[:, :t+1, :]
            V_t = V[:, :t+1, :]
            Q_t = Q[:, t:t+1, :]

            KtK = torch.bmm(K_t.transpose(1, 2), K_t)
            regularised = KtK + alpha * eye.unsqueeze(0)
            KtV = torch.bmm(K_t.transpose(1, 2), V_t)

            try:
                solution = torch.linalg.solve(regularised, KtV)
            except RuntimeError:
                solution = torch.bmm(torch.linalg.pinv(regularised), KtV)

            outputs.append(torch.bmm(Q_t, solution))

        output = torch.cat(outputs, dim=1)
        return self.dropout(self.W_o(output))


class NonCausalIntentionLayer(nn.Module):
    """Non-causal Intention for evaluation tasks where speed matters more than
    strict autoregressive masking."""

    def __init__(self, hidden_dim: int, max_seq_len: int, alpha: float = 0.01,
                 dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.W_q = nn.Linear(hidden_dim, hidden_dim)
        self.W_k = nn.Linear(hidden_dim, hidden_dim)
        self.W_v = nn.Linear(hidden_dim, hidden_dim)
        self.W_o = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        Q, K, V = self.W_q(x), self.W_k(x), self.W_v(x)
        eye = torch.eye(self.hidden_dim, device=x.device)
        KtK = torch.bmm(K.transpose(1, 2), K)
        reg = KtK + torch.abs(self.alpha) * eye.unsqueeze(0)
        KtV = torch.bmm(K.transpose(1, 2), V)
        try:
            sol = torch.linalg.solve(reg, KtV)
        except RuntimeError:
            sol = torch.bmm(torch.linalg.pinv(reg), KtV)
        return self.dropout(self.W_o(torch.bmm(Q, sol)))


class TokenEmbedding(nn.Module):
    """Combined token + positional embedding for language models."""

    def __init__(self, vocab_size: int, hidden_dim: int, max_seq_len: int,
                 dropout: float = 0.1):
        super().__init__()
        import math
        self.token_embed = nn.Embedding(vocab_size, hidden_dim)
        self.pos_embed = nn.Embedding(max_seq_len, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.hidden_dim = hidden_dim
        self._scale = math.sqrt(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        positions = torch.arange(T, device=x.device).unsqueeze(0).expand(B, T)
        tok_emb = self.token_embed(x) * self._scale
        pos_emb = self.pos_embed(positions)
        return self.dropout(tok_emb + pos_emb)


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with configurable attention/intention."""

    def __init__(self, hidden_dim: int, n_heads: int, max_seq_len: int,
                 use_intention: bool = False, causal_intention: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        if use_intention:
            if causal_intention:
                self.mechanism = CausalIntentionLayer(hidden_dim, max_seq_len, dropout=dropout)
            else:
                self.mechanism = NonCausalIntentionLayer(hidden_dim, max_seq_len, dropout=dropout)
        else:
            self.mechanism = CausalSelfAttention(hidden_dim, n_heads, max_seq_len, dropout)

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 4 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * hidden_dim, hidden_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mechanism(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    """Minimal GPT-style language model with optional Intention layers.

    Args:
        intention_layers: List of layer indices to use Intention instead of attention.
                         Empty list = all attention (standard transformer).
        causal_intention: If True, use causal Intention (strict autoregressive).
                         If False, use non-causal (faster, for evaluation).
    """

    def __init__(self, vocab_size: int, hidden_dim: int = 128, n_layers: int = 4,
                 n_heads: int = 4, max_seq_len: int = 256, dropout: float = 0.1,
                 intention_layers: Optional[list] = None,
                 causal_intention: bool = True):
        super().__init__()
        if intention_layers is None:
            intention_layers = []

        self.embedding = TokenEmbedding(vocab_size, hidden_dim, max_seq_len, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, n_heads, max_seq_len,
                           use_intention=(i in intention_layers),
                           causal_intention=causal_intention,
                           dropout=dropout)
            for i in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.token_embed.weight

    def forward(self, idx: torch.Tensor,
                targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.embedding(idx)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 1.0) -> torch.Tensor:
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -256:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, idx_next], dim=1)
        return idx
