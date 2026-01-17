"""
Multimodal Fusion

Combines vision and language embeddings using cross-attention,
similar to how SIMA fuses visual observations with language instructions.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossAttention(nn.Module):
    """
    Cross-attention layer where queries come from one modality
    and keys/values come from another.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        bias: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Cross-attention forward pass.

        Args:
            query: Query tensor (B, T_q, D)
            key: Key tensor (B, T_k, D)
            value: Value tensor (B, T_k, D)
            key_padding_mask: Mask for keys (B, T_k), True = ignore

        Returns:
            Output tensor (B, T_q, D)
        """
        B, T_q, D = query.shape
        T_k = key.shape[1]

        # Project queries, keys, values
        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        # Reshape for multi-head attention
        q = rearrange(q, "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(k, "b t (h d) -> b h t d", h=self.num_heads)
        v = rearrange(v, "b t (h d) -> b h t d", h=self.num_heads)

        # Compute attention scores
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, T_q, T_k)

        # Apply key padding mask
        if key_padding_mask is not None:
            # Expand mask for heads: (B, T_k) -> (B, 1, 1, T_k)
            mask = key_padding_mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        output = torch.matmul(attn_weights, v)  # (B, H, T_q, D)

        # Reshape back
        output = rearrange(output, "b h t d -> b t (h d)")

        # Output projection
        output = self.out_proj(output)

        return output


class MultimodalFusion(nn.Module):
    """
    Multimodal fusion module that combines vision and language.

    Uses cross-attention where vision attends to language, allowing
    the model to focus on task-relevant visual features based on
    the instruction.

    Architecture:
        1. Vision self-attention (optional)
        2. Vision-to-Language cross-attention
        3. Feedforward network
        4. Language conditioning via FiLM or addition

    Based on SIMA's multimodal fusion approach.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_self_attention: bool = True,
    ):
        """
        Initialize the fusion module.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of fusion layers
            dropout: Dropout probability
            use_self_attention: Whether to include vision self-attention
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.use_self_attention = use_self_attention

        # Build fusion layers
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            layer = nn.ModuleDict({
                "cross_attn": CrossAttention(embed_dim, num_heads, dropout),
                "cross_norm": nn.LayerNorm(embed_dim),
                "ffn": nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(embed_dim * 4, embed_dim),
                    nn.Dropout(dropout),
                ),
                "ffn_norm": nn.LayerNorm(embed_dim),
            })

            if use_self_attention:
                layer["self_attn"] = nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True
                )
                layer["self_norm"] = nn.LayerNorm(embed_dim)

            self.layers.append(layer)

        # Language conditioning via FiLM (Feature-wise Linear Modulation)
        self.film_gamma = nn.Linear(embed_dim, embed_dim)
        self.film_beta = nn.Linear(embed_dim, embed_dim)

    def forward(
        self,
        vision_embed: torch.Tensor,
        text_embed: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fuse vision and language embeddings.

        Args:
            vision_embed: Vision embeddings (B, T, embed_dim)
            text_embed: Text embedding (B, embed_dim) or (B, S, embed_dim)
            text_mask: Text attention mask (B, S)

        Returns:
            Fused embeddings (B, T, embed_dim)
        """
        x = vision_embed
        B, T, D = x.shape

        # Handle text embedding shape
        if text_embed.dim() == 2:
            # (B, D) -> (B, 1, D) for cross-attention
            text_kv = text_embed.unsqueeze(1)
            text_mask_expanded = None
        else:
            text_kv = text_embed
            text_mask_expanded = text_mask

        # Apply fusion layers
        for layer in self.layers:
            # Self-attention on vision (optional)
            if self.use_self_attention:
                residual = x
                x = layer["self_norm"](x)
                x, _ = layer["self_attn"](x, x, x)
                x = residual + x

            # Cross-attention: vision attends to language
            residual = x
            x = layer["cross_norm"](x)
            x = residual + layer["cross_attn"](
                query=x,
                key=text_kv,
                value=text_kv,
                key_padding_mask=text_mask_expanded,
            )

            # Feedforward
            residual = x
            x = layer["ffn_norm"](x)
            x = residual + layer["ffn"](x)

        # Apply FiLM conditioning
        if text_embed.dim() == 2:
            gamma = self.film_gamma(text_embed).unsqueeze(1)  # (B, 1, D)
            beta = self.film_beta(text_embed).unsqueeze(1)
        else:
            # Use mean pooled text for FiLM
            text_pooled = text_embed.mean(dim=1)
            gamma = self.film_gamma(text_pooled).unsqueeze(1)
            beta = self.film_beta(text_pooled).unsqueeze(1)

        x = gamma * x + beta

        return x


class SimpleMultimodalFusion(nn.Module):
    """
    Simple fusion by concatenation and MLP.

    For simpler experiments or when cross-attention is too heavy.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def forward(
        self,
        vision_embed: torch.Tensor,
        text_embed: torch.Tensor,
        text_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fuse embeddings by concatenation.

        Args:
            vision_embed: (B, T, D)
            text_embed: (B, D) or (B, 1, D)
            text_mask: Unused

        Returns:
            Fused embeddings (B, T, D)
        """
        B, T, D = vision_embed.shape

        # Expand text to match vision sequence length
        if text_embed.dim() == 2:
            text_expanded = text_embed.unsqueeze(1).expand(-1, T, -1)
        else:
            text_expanded = text_embed.expand(-1, T, -1)

        # Concatenate and project
        combined = torch.cat([vision_embed, text_expanded], dim=-1)  # (B, T, 2*D)
        fused = self.fusion(combined)  # (B, T, D)

        return fused
