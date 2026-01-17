"""
Text Encoder

Encodes natural language instructions using a pretrained DistilBERT model.
Based on SIMA's approach of using language models for instruction understanding.
"""

from typing import List, Optional, Union
import torch
import torch.nn as nn

try:
    from transformers import DistilBertModel, DistilBertTokenizer, AutoModel, AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("Warning: transformers not installed. Using mock text encoder.")


class TextEncoder(nn.Module):
    """
    Text encoder for processing natural language instructions.

    Uses DistilBERT to encode instructions into a fixed-size embedding.
    The [CLS] token representation is used as the instruction embedding.

    Architecture:
        Input: List of instruction strings
        DistilBERT tokenization and encoding
        [CLS] token extraction
        Projection to embed_dim
        Output: (B, embed_dim) - Instruction embeddings

    Based on SIMA's text encoding approach.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        model_name: str = "distilbert-base-uncased",
        freeze_encoder: bool = True,
        max_length: int = 64,
        dropout: float = 0.1,
    ):
        """
        Initialize the text encoder.

        Args:
            embed_dim: Output embedding dimension
            model_name: HuggingFace model name
            freeze_encoder: Whether to freeze encoder weights
            max_length: Maximum token sequence length
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.model_name = model_name

        if TRANSFORMERS_AVAILABLE:
            # Load pretrained model and tokenizer
            self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
            self.encoder = DistilBertModel.from_pretrained(model_name)
            encoder_dim = self.encoder.config.hidden_size  # 768 for distilbert-base

            # Freeze encoder if specified
            if freeze_encoder:
                for param in self.encoder.parameters():
                    param.requires_grad = False
        else:
            # Mock encoder for testing
            self.tokenizer = None
            self.encoder = None
            encoder_dim = 768

        # Projection layer to target dimension
        self.projection = nn.Sequential(
            nn.Linear(encoder_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learnable [CLS] token for empty/padding
        self.cls_token = nn.Parameter(torch.randn(1, encoder_dim) * 0.02)

    def forward(
        self,
        instructions: Union[List[str], str],
        return_attention_mask: bool = False,
    ) -> torch.Tensor:
        """
        Encode instructions into embeddings.

        Args:
            instructions: List of instruction strings or single string
            return_attention_mask: Whether to return attention mask

        Returns:
            Instruction embeddings (B, embed_dim)
            Optionally: attention_mask (B, seq_len)
        """
        if isinstance(instructions, str):
            instructions = [instructions]

        batch_size = len(instructions)
        device = self.projection[0].weight.device

        if TRANSFORMERS_AVAILABLE and self.encoder is not None:
            # Tokenize instructions
            encoded = self.tokenizer(
                instructions,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            # Move to device
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded["attention_mask"].to(device)

            # Encode with DistilBERT
            with torch.set_grad_enabled(not self.encoder.training or any(p.requires_grad for p in self.encoder.parameters())):
                outputs = self.encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )

            # Use [CLS] token representation (first token)
            cls_output = outputs.last_hidden_state[:, 0, :]  # (B, 768)
        else:
            # Mock encoding for testing
            cls_output = self.cls_token.expand(batch_size, -1)
            attention_mask = torch.ones(batch_size, 1, device=device)

        # Project to target dimension
        embeddings = self.projection(cls_output)  # (B, embed_dim)

        if return_attention_mask:
            return embeddings, attention_mask

        return embeddings

    def encode_with_sequence(self, instructions: List[str]) -> torch.Tensor:
        """
        Encode instructions and return full sequence embeddings.

        Useful for cross-attention with vision features.

        Args:
            instructions: List of instruction strings

        Returns:
            Sequence embeddings (B, seq_len, embed_dim)
        """
        if not TRANSFORMERS_AVAILABLE or self.encoder is None:
            # Mock output
            batch_size = len(instructions)
            device = self.projection[0].weight.device
            return torch.randn(batch_size, self.max_length, self.embed_dim, device=device)

        device = self.projection[0].weight.device

        # Tokenize
        encoded = self.tokenizer(
            instructions,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        # Encode
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Project full sequence
        sequence = outputs.last_hidden_state  # (B, seq_len, 768)

        # Apply projection to each position
        B, S, D = sequence.shape
        sequence_flat = sequence.view(-1, D)
        projected_flat = self.projection(sequence_flat)
        projected = projected_flat.view(B, S, -1)

        return projected, attention_mask


class SimpleTextEncoder(nn.Module):
    """
    Simple text encoder using learned embeddings.

    For environments where full transformer is overkill or
    when working with a fixed instruction vocabulary.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        vocab_size: int = 10000,
        max_length: int = 32,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        """
        Initialize simple text encoder.

        Args:
            embed_dim: Embedding dimension
            vocab_size: Vocabulary size
            max_length: Maximum sequence length
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.max_length = max_length

        # Token embeddings
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Parameter(torch.randn(1, max_length, embed_dim) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection
        self.output_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encode token sequences.

        Args:
            token_ids: Token indices (B, seq_len)
            attention_mask: Attention mask (B, seq_len)

        Returns:
            Instruction embedding (B, embed_dim)
        """
        B, S = token_ids.shape

        # Embed tokens
        x = self.token_embed(token_ids)
        x = x + self.pos_embed[:, :S, :]

        # Create attention mask for transformer
        if attention_mask is not None:
            # Convert to transformer format (True = ignore)
            src_key_padding_mask = ~attention_mask.bool()
        else:
            src_key_padding_mask = None

        # Encode
        x = self.encoder(x, src_key_padding_mask=src_key_padding_mask)

        # Use mean pooling (or first token)
        if attention_mask is not None:
            # Masked mean pooling
            mask = attention_mask.unsqueeze(-1).float()
            x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)

        # Project output
        x = self.output_proj(x)

        return x
