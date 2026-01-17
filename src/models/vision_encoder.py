"""
Vision Encoder

Processes Minecraft game frames into visual embeddings using a pretrained
ResNet-18 backbone. Based on SIMA's use of pretrained vision models.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torchvision.models as models
from einops import rearrange


class VisionEncoder(nn.Module):
    """
    Vision encoder for processing game frames.

    Uses a pretrained ResNet-18 backbone with the classification head removed,
    followed by a projection layer to the desired embedding dimension.

    Architecture:
        Input: (B, T, C, H, W) - Batch of frame sequences
        ResNet-18 backbone (pretrained)
        Global average pooling
        Projection to embed_dim
        Output: (B, T, embed_dim) - Visual embeddings

    Based on SIMA's approach of using pretrained vision models.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.1,
    ):
        """
        Initialize the vision encoder.

        Args:
            embed_dim: Output embedding dimension
            backbone: Backbone architecture ("resnet18" or "resnet34")
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone weights
            dropout: Dropout probability
        """
        super().__init__()
        self.embed_dim = embed_dim

        # Load pretrained backbone
        if backbone == "resnet18":
            self.backbone = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
            backbone_dim = 512
        elif backbone == "resnet34":
            self.backbone = models.resnet34(
                weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )
            backbone_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Remove the classification head
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

        # Freeze backbone if specified
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Projection layer to target dimension
        self.projection = nn.Sequential(
            nn.Flatten(),
            nn.Linear(backbone_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Process a batch of frame sequences.

        Args:
            frames: Input frames (B, T, C, H, W) normalized to [0, 1]

        Returns:
            Visual embeddings (B, T, embed_dim)
        """
        B, T, C, H, W = frames.shape

        # Reshape for batch processing: (B*T, C, H, W)
        x = rearrange(frames, "b t c h w -> (b t) c h w")

        # Apply ImageNet normalization
        x = (x - self.mean) / self.std

        # Extract features
        features = self.backbone(x)  # (B*T, backbone_dim, 1, 1)

        # Project to embedding dimension
        embeddings = self.projection(features)  # (B*T, embed_dim)

        # Reshape back to sequence: (B, T, embed_dim)
        embeddings = rearrange(embeddings, "(b t) d -> b t d", b=B, t=T)

        return embeddings

    def encode_single_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """
        Encode a single frame (without time dimension).

        Args:
            frame: Input frame (B, C, H, W)

        Returns:
            Visual embedding (B, embed_dim)
        """
        # Apply ImageNet normalization
        x = (frame - self.mean) / self.std

        # Extract features and project
        features = self.backbone(x)
        embeddings = self.projection(features)

        return embeddings


class SpatialVisionEncoder(nn.Module):
    """
    Vision encoder that preserves spatial information.

    Instead of global average pooling, uses a feature grid that can be
    used for spatial attention with language.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        backbone: str = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_patches: int = 49,  # 7x7 grid
    ):
        """
        Initialize the spatial vision encoder.

        Args:
            embed_dim: Output embedding dimension per patch
            backbone: Backbone architecture
            pretrained: Whether to use pretrained weights
            freeze_backbone: Whether to freeze backbone
            num_patches: Number of spatial patches (should be H'*W')
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.num_patches = num_patches

        # Load pretrained backbone (up to layer4, before avgpool)
        if backbone == "resnet18":
            full_model = models.resnet18(
                weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            )
            backbone_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Keep layers up to layer4 (before avgpool)
        self.backbone = nn.Sequential(
            full_model.conv1,
            full_model.bn1,
            full_model.relu,
            full_model.maxpool,
            full_model.layer1,
            full_model.layer2,
            full_model.layer3,
            full_model.layer4,
        )

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Projection for each spatial location
        self.projection = nn.Sequential(
            nn.Conv2d(backbone_dim, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )

        # Positional embedding for spatial locations
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)

        # ImageNet normalization
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Process frames and return spatial features.

        Args:
            frames: Input frames (B, T, C, H, W)

        Returns:
            Spatial features (B, T, num_patches, embed_dim)
        """
        B, T, C, H, W = frames.shape

        # Reshape for batch processing
        x = rearrange(frames, "b t c h w -> (b t) c h w")

        # Normalize
        x = (x - self.mean) / self.std

        # Extract spatial features
        features = self.backbone(x)  # (B*T, 512, H', W')

        # Project to embed_dim
        features = self.projection(features)  # (B*T, embed_dim, H', W')

        # Flatten spatial dimensions
        features = rearrange(features, "bt d h w -> bt (h w) d")

        # Add positional embeddings
        features = features + self.pos_embed

        # Reshape back
        features = rearrange(features, "(b t) n d -> b t n d", b=B, t=T)

        return features
