"""
SIMA Agent

Complete SIMA-style agent combining all components:
- Vision Encoder
- Text Encoder
- Multimodal Fusion
- Transformer-XL Memory
- Policy Network

Based on Google DeepMind's SIMA architecture.
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.vision_encoder import VisionEncoder
from src.models.text_encoder import TextEncoder
from src.models.fusion import MultimodalFusion
from src.models.memory import TransformerXLMemory
from src.models.policy import PolicyNetwork


@dataclass
class SIMAConfig:
    """Configuration for SIMA agent."""
    # Embedding dimension
    embed_dim: int = 256

    # Vision encoder
    vision_backbone: str = "resnet18"
    vision_pretrained: bool = True
    freeze_vision: bool = False

    # Text encoder
    text_model: str = "distilbert-base-uncased"
    freeze_text: bool = True
    max_text_length: int = 64

    # Fusion
    fusion_num_heads: int = 4
    fusion_num_layers: int = 2

    # Memory
    memory_num_heads: int = 4
    memory_num_layers: int = 2
    memory_len: int = 64

    # Policy
    policy_hidden_dims: Tuple[int, ...] = (512, 256)
    num_actions: int = 12
    action_seq_len: int = 8

    # General
    dropout: float = 0.1

    # Classifier-Free Guidance
    cfg_dropout_prob: float = 0.1  # Probability of dropping text during training


class SIMAAgent(nn.Module):
    """
    Complete SIMA agent that processes observations and instructions
    to generate action sequences.

    Architecture:
        1. Vision Encoder: Process stacked frames -> visual embeddings
        2. Text Encoder: Process instruction -> text embedding
        3. Multimodal Fusion: Combine vision and language
        4. Transformer-XL Memory: Build state representation over time
        5. Policy Network: Generate action sequence

    Based on Google DeepMind's SIMA:
    "Scaling Instructable Agents Across Many Simulated Worlds"
    """

    def __init__(self, config: Optional[SIMAConfig] = None):
        """
        Initialize the SIMA agent.

        Args:
            config: Agent configuration
        """
        super().__init__()

        if config is None:
            config = SIMAConfig()

        self.config = config

        # Vision encoder
        self.vision_encoder = VisionEncoder(
            embed_dim=config.embed_dim,
            backbone=config.vision_backbone,
            pretrained=config.vision_pretrained,
            freeze_backbone=config.freeze_vision,
            dropout=config.dropout,
        )

        # Text encoder
        self.text_encoder = TextEncoder(
            embed_dim=config.embed_dim,
            model_name=config.text_model,
            freeze_encoder=config.freeze_text,
            max_length=config.max_text_length,
            dropout=config.dropout,
        )

        # Multimodal fusion
        self.fusion = MultimodalFusion(
            embed_dim=config.embed_dim,
            num_heads=config.fusion_num_heads,
            num_layers=config.fusion_num_layers,
            dropout=config.dropout,
        )

        # Transformer-XL memory
        self.memory = TransformerXLMemory(
            embed_dim=config.embed_dim,
            num_heads=config.memory_num_heads,
            num_layers=config.memory_num_layers,
            mem_len=config.memory_len,
            dropout=config.dropout,
        )

        # Policy network
        self.policy = PolicyNetwork(
            state_dim=config.embed_dim,
            hidden_dims=config.policy_hidden_dims,
            num_actions=config.num_actions,
            action_seq_len=config.action_seq_len,
            dropout=config.dropout,
        )

        # Null text embedding for CFG
        self.register_buffer(
            "null_text_embed",
            torch.zeros(1, config.embed_dim)
        )

    def forward(
        self,
        frames: torch.Tensor,
        instructions: Union[List[str], str],
        memory: Optional[List[torch.Tensor]] = None,
        actions: Optional[torch.Tensor] = None,
        use_cfg_dropout: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the complete agent.

        Args:
            frames: Input frames (B, T, C, H, W)
            instructions: List of instruction strings
            memory: Previous memory states (optional)
            actions: Target actions for training (B, action_seq_len)
            use_cfg_dropout: Whether to apply CFG dropout during training

        Returns:
            Dictionary containing:
            - action_logits: (B, action_seq_len, num_actions)
            - goal_logits: (B, 1)
            - memory: New memory states
            - state: Final state representation (B, embed_dim)
        """
        B = frames.shape[0]

        # 1. Encode vision
        vision_embed = self.vision_encoder(frames)  # (B, T, embed_dim)

        # 2. Encode text
        text_embed = self.text_encoder(instructions)  # (B, embed_dim)

        # Apply CFG dropout during training
        if use_cfg_dropout and self.training:
            # Randomly drop text embeddings
            drop_mask = torch.rand(B, device=frames.device) < self.config.cfg_dropout_prob
            null_embed = self.null_text_embed.expand(B, -1)
            text_embed = torch.where(
                drop_mask.unsqueeze(1).expand(-1, text_embed.shape[1]),
                null_embed,
                text_embed,
            )

        # 3. Fuse vision and language
        fused = self.fusion(vision_embed, text_embed)  # (B, T, embed_dim)

        # 4. Process through memory
        state, new_memory = self.memory(fused, memory)  # (B, T, embed_dim)

        # Take the final state
        final_state = state[:, -1, :]  # (B, embed_dim)

        # 5. Generate actions
        action_logits, goal_logits = self.policy(final_state, actions)

        return {
            "action_logits": action_logits,
            "goal_logits": goal_logits,
            "memory": new_memory,
            "state": final_state,
        }

    def forward_with_cfg(
        self,
        frames: torch.Tensor,
        instructions: Union[List[str], str],
        memory: Optional[List[torch.Tensor]] = None,
        guidance_scale: float = 1.5,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with Classifier-Free Guidance for inference.

        CFG strengthens the text conditioning:
        π_CFG = π(image, ·) + λ(π(image, language) - π(image, ·))

        Args:
            frames: Input frames (B, T, C, H, W)
            instructions: List of instruction strings
            memory: Previous memory states
            guidance_scale: CFG scale (λ)

        Returns:
            Dictionary with action logits enhanced by CFG
        """
        B = frames.shape[0]

        # Conditioned forward pass
        cond_output = self.forward(frames, instructions, memory)

        if guidance_scale == 1.0:
            return cond_output

        # Unconditioned forward pass (with null text)
        null_instructions = [""] * B
        uncond_output = self.forward(frames, null_instructions, memory)

        # Apply CFG: uncond + scale * (cond - uncond)
        cfg_logits = uncond_output["action_logits"] + guidance_scale * (
            cond_output["action_logits"] - uncond_output["action_logits"]
        )

        return {
            "action_logits": cfg_logits,
            "goal_logits": cond_output["goal_logits"],
            "memory": cond_output["memory"],
            "state": cond_output["state"],
        }

    @torch.no_grad()
    def get_action(
        self,
        frames: torch.Tensor,
        instruction: str,
        memory: Optional[List[torch.Tensor]] = None,
        temperature: float = 1.0,
        guidance_scale: float = 1.5,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Get action for inference.

        Args:
            frames: Input frames (1, T, C, H, W) or (T, C, H, W)
            instruction: Instruction string
            memory: Previous memory states
            temperature: Sampling temperature
            guidance_scale: CFG scale
            sample: Whether to sample or take argmax

        Returns:
            actions: Action indices (1, action_seq_len)
            new_memory: Updated memory states
        """
        self.eval()

        # Ensure batch dimension
        if frames.dim() == 4:
            frames = frames.unsqueeze(0)

        # Forward with CFG
        output = self.forward_with_cfg(
            frames,
            [instruction],
            memory,
            guidance_scale,
        )

        action_logits = output["action_logits"]  # (1, seq_len, num_actions)

        # Apply temperature
        action_logits = action_logits / temperature

        # Get probabilities
        action_probs = F.softmax(action_logits, dim=-1)

        if sample:
            # Sample from distribution
            B, S, A = action_probs.shape
            actions = torch.multinomial(
                action_probs.view(-1, A),
                num_samples=1,
            ).view(B, S)
        else:
            # Greedy
            actions = action_logits.argmax(dim=-1)

        return actions, output["memory"]

    def init_memory(self, batch_size: int = 1) -> List[Optional[torch.Tensor]]:
        """Initialize empty memory."""
        device = next(self.parameters()).device
        return self.memory.init_memory(batch_size, device)

    def save(self, path: str):
        """Save model weights."""
        torch.save({
            "config": self.config,
            "state_dict": self.state_dict(),
        }, path)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "SIMAAgent":
        """Load model from checkpoint."""
        checkpoint = torch.load(path, map_location=device)
        model = cls(checkpoint["config"])
        model.load_state_dict(checkpoint["state_dict"])
        return model


def create_sima_agent(
    embed_dim: int = 256,
    num_actions: int = 12,
    action_seq_len: int = 8,
    pretrained_vision: bool = True,
    freeze_text: bool = True,
) -> SIMAAgent:
    """
    Factory function to create a SIMA agent with common configurations.

    Args:
        embed_dim: Embedding dimension
        num_actions: Number of discrete actions
        action_seq_len: Action sequence length
        pretrained_vision: Use pretrained vision encoder
        freeze_text: Freeze text encoder weights

    Returns:
        Configured SIMAAgent
    """
    config = SIMAConfig(
        embed_dim=embed_dim,
        vision_pretrained=pretrained_vision,
        freeze_text=freeze_text,
        num_actions=num_actions,
        action_seq_len=action_seq_len,
    )

    return SIMAAgent(config)
