"""
Transformer-XL Memory Module

Implements a memory mechanism based on Transformer-XL that maintains
temporal context across observations. This is a core component of SIMA
for building state representations from sequences of frames.
"""

from typing import Optional, Tuple, List
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math


class RelativePositionalEncoding(nn.Module):
    """
    Relative positional encoding for Transformer-XL.

    Instead of absolute positions, encodes relative distances between
    positions, allowing the model to generalize to longer sequences.
    """

    def __init__(self, embed_dim: int, max_len: int = 512):
        super().__init__()
        self.embed_dim = embed_dim

        # Create sinusoidal position encodings
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-math.log(10000.0) / embed_dim)
        )

        pe = torch.zeros(max_len, embed_dim)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, seq_len: int, mem_len: int = 0) -> torch.Tensor:
        """
        Get relative position encodings.

        Args:
            seq_len: Current sequence length
            mem_len: Memory length

        Returns:
            Position encodings (seq_len + mem_len, embed_dim)
        """
        total_len = seq_len + mem_len
        return self.pe[:total_len]


class TransformerXLLayer(nn.Module):
    """
    Single Transformer-XL layer with relative positional attention.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        pre_norm: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.pre_norm = pre_norm

        # Attention projections
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # Relative position biases (content and position)
        self.r_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.u_bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))
        self.v_bias = nn.Parameter(torch.zeros(num_heads, self.head_dim))

        # Feedforward
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

        # Layer norms
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def _rel_shift(self, x: torch.Tensor) -> torch.Tensor:
        """Relative position shift for attention scores."""
        B, H, T, S = x.shape
        # Pad and reshape to get relative positions
        x = F.pad(x, (1, 0))  # (B, H, T, S+1)
        x = x.view(B, H, S + 1, T)
        x = x[:, :, 1:, :]  # Remove first column
        x = x.view(B, H, T, S)
        return x

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[torch.Tensor],
        pos_enc: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with memory.

        Args:
            x: Input tensor (B, T, D)
            memory: Previous hidden states (B, M, D) or None
            pos_enc: Position encodings (T+M, D)

        Returns:
            Output tensor (B, T, D)
            New memory (B, T, D)
        """
        B, T, D = x.shape

        # Concatenate with memory for keys/values
        if memory is not None:
            M = memory.shape[1]
            kv_input = torch.cat([memory, x], dim=1)  # (B, M+T, D)
        else:
            M = 0
            kv_input = x

        # Pre-norm
        if self.pre_norm:
            x_norm = self.norm1(x)
            kv_norm = self.norm1(kv_input)
        else:
            x_norm = x
            kv_norm = kv_input

        # Compute Q, K, V
        q = self.q_proj(x_norm)  # (B, T, D)
        k = self.k_proj(kv_norm)  # (B, M+T, D)
        v = self.v_proj(kv_norm)  # (B, M+T, D)

        # Position-based key
        r = self.r_proj(pos_enc[:M + T])  # (M+T, D)

        # Reshape for multi-head attention
        q = rearrange(q, "b t (h d) -> b h t d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)
        r = rearrange(r, "s (h d) -> h s d", h=self.num_heads)

        # Content-based attention: (q + u) @ k
        q_u = q + self.u_bias.unsqueeze(0).unsqueeze(2)  # (B, H, T, D)
        content_attn = torch.einsum("bhqd,bhkd->bhqk", q_u, k)  # (B, H, T, M+T)

        # Position-based attention: (q + v) @ r
        q_v = q + self.v_bias.unsqueeze(0).unsqueeze(2)
        pos_attn = torch.einsum("bhqd,hkd->bhqk", q_v, r)  # (B, H, T, M+T)
        pos_attn = self._rel_shift(pos_attn)

        # Combine attention scores
        attn_scores = (content_attn + pos_attn) * self.scale

        # Causal mask (can attend to memory and past)
        causal_mask = torch.triu(
            torch.ones(T, M + T, device=x.device, dtype=torch.bool),
            diagonal=M + 1
        )
        attn_scores = attn_scores.masked_fill(causal_mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention
        output = torch.einsum("bhqk,bhkd->bhqd", attn_weights, v)
        output = rearrange(output, "b h t d -> b t (h d)")
        output = self.out_proj(output)
        output = self.dropout(output)

        # Residual
        x = x + output

        # Post-norm (if not pre-norm)
        if not self.pre_norm:
            x = self.norm1(x)

        # FFN
        if self.pre_norm:
            ffn_out = self.ffn(self.norm2(x))
        else:
            ffn_out = self.ffn(x)

        x = x + ffn_out

        if not self.pre_norm:
            x = self.norm2(x)

        return x


class TransformerXLMemory(nn.Module):
    """
    Transformer-XL memory module for temporal reasoning.

    Maintains a cache of past hidden states that the current sequence
    can attend to, enabling long-range dependencies while keeping
    computation bounded.

    This is a core component of SIMA for building state representations
    from sequences of observations.

    Architecture:
        Input: (B, T, D) current embeddings
        Memory: (B, M, D) cached past states
        Multiple Transformer-XL layers with relative positional encoding
        Output: (B, T, D) contextualized embeddings
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        mem_len: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize the memory module.

        Args:
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            mem_len: Maximum memory length to cache
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.mem_len = mem_len

        # Positional encoding
        self.pos_enc = RelativePositionalEncoding(embed_dim, max_len=mem_len * 2 + 256)

        # Transformer layers
        self.layers = nn.ModuleList([
            TransformerXLLayer(embed_dim, num_heads, dropout)
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(embed_dim)

    def init_memory(self, batch_size: int, device: torch.device) -> List[Optional[torch.Tensor]]:
        """
        Initialize empty memory for a new sequence.

        Args:
            batch_size: Batch size
            device: Device for tensors

        Returns:
            List of None (one per layer)
        """
        return [None for _ in range(self.num_layers)]

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Process input with memory.

        Args:
            x: Input embeddings (B, T, D)
            memory: List of memory tensors per layer, or None

        Returns:
            Output embeddings (B, T, D)
            New memory list
        """
        B, T, D = x.shape

        if memory is None:
            memory = self.init_memory(B, x.device)

        new_memory = []

        # Get positional encodings
        mem_len = memory[0].shape[1] if memory[0] is not None else 0
        pos_enc = self.pos_enc(T, mem_len)

        # Process through layers
        hidden = x
        for i, layer in enumerate(self.layers):
            # Store current hidden for memory
            with torch.no_grad():
                new_mem = hidden.detach()
                if memory[i] is not None:
                    new_mem = torch.cat([memory[i], new_mem], dim=1)
                # Truncate to mem_len
                if new_mem.shape[1] > self.mem_len:
                    new_mem = new_mem[:, -self.mem_len:]
                new_memory.append(new_mem)

            # Forward through layer
            hidden = layer(hidden, memory[i], pos_enc)

        # Final normalization
        output = self.final_norm(hidden)

        return output, new_memory

    def get_state(self, memory: List[Optional[torch.Tensor]]) -> torch.Tensor:
        """
        Get the final state representation from memory.

        Takes the last hidden state from the final layer.

        Args:
            memory: Memory list from forward pass

        Returns:
            State representation (B, D)
        """
        if memory[-1] is not None:
            return memory[-1][:, -1, :]  # Last position of last layer
        else:
            raise ValueError("Memory is empty")


class SimpleMemory(nn.Module):
    """
    Simple LSTM-based memory for comparison.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        self.output_proj = nn.Linear(hidden_dim, embed_dim)

    def init_memory(self, batch_size: int, device: torch.device):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)

    def forward(
        self,
        x: torch.Tensor,
        memory: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, D = x.shape

        if memory is None:
            memory = self.init_memory(B, x.device)

        output, new_memory = self.lstm(x, memory)
        output = self.output_proj(output)

        return output, new_memory
