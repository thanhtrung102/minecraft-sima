"""
Unit tests for SIMA model components.
"""

import pytest
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.vision_encoder import VisionEncoder
from src.models.text_encoder import TextEncoder
from src.models.fusion import MultimodalFusion
from src.models.memory import TransformerXLMemory
from src.models.policy import PolicyNetwork
from src.models.sima_agent import SIMAAgent, SIMAConfig


class TestVisionEncoder:
    """Tests for VisionEncoder."""

    def test_forward_shape(self):
        """Test output shape is correct."""
        encoder = VisionEncoder(embed_dim=256)
        frames = torch.randn(2, 4, 3, 160, 256)  # (B, T, C, H, W)

        output = encoder(frames)

        assert output.shape == (2, 4, 256)

    def test_single_frame(self):
        """Test encoding single frames."""
        encoder = VisionEncoder(embed_dim=128)
        frame = torch.randn(2, 3, 160, 256)  # (B, C, H, W)

        output = encoder.encode_single_frame(frame)

        assert output.shape == (2, 128)

    def test_pretrained_loading(self):
        """Test pretrained weights load correctly."""
        encoder = VisionEncoder(pretrained=True)
        # Should not raise any errors
        assert encoder is not None


class TestTextEncoder:
    """Tests for TextEncoder."""

    def test_forward_shape(self):
        """Test output shape is correct."""
        encoder = TextEncoder(embed_dim=256)
        instructions = ["go forward", "turn left"]

        output = encoder(instructions)

        assert output.shape == (2, 256)

    def test_single_instruction(self):
        """Test single instruction input."""
        encoder = TextEncoder(embed_dim=128)
        instruction = "mine the block"

        output = encoder(instruction)

        assert output.shape == (1, 128)

    def test_long_instruction(self):
        """Test truncation of long instructions."""
        encoder = TextEncoder(embed_dim=256, max_length=32)
        long_instruction = "this is a very long instruction " * 10

        output = encoder([long_instruction])

        assert output.shape == (1, 256)


class TestMultimodalFusion:
    """Tests for MultimodalFusion."""

    def test_forward_shape(self):
        """Test output shape is correct."""
        fusion = MultimodalFusion(embed_dim=256)
        vision = torch.randn(2, 4, 256)  # (B, T, D)
        text = torch.randn(2, 256)  # (B, D)

        output = fusion(vision, text)

        assert output.shape == (2, 4, 256)

    def test_with_text_sequence(self):
        """Test with sequence text input."""
        fusion = MultimodalFusion(embed_dim=256)
        vision = torch.randn(2, 4, 256)
        text = torch.randn(2, 10, 256)  # (B, S, D)

        output = fusion(vision, text)

        assert output.shape == (2, 4, 256)


class TestTransformerXLMemory:
    """Tests for TransformerXLMemory."""

    def test_forward_shape(self):
        """Test output shape is correct."""
        memory_module = TransformerXLMemory(embed_dim=256, mem_len=64)
        x = torch.randn(2, 4, 256)

        output, new_memory = memory_module(x)

        assert output.shape == (2, 4, 256)
        assert len(new_memory) == memory_module.num_layers

    def test_memory_accumulation(self):
        """Test memory accumulates over time."""
        memory_module = TransformerXLMemory(embed_dim=256, mem_len=64)

        memory = None
        for t in range(5):
            x = torch.randn(2, 4, 256)
            output, memory = memory_module(x, memory)

        # Memory should have accumulated
        assert memory[0] is not None
        assert memory[0].shape[1] <= 64  # Should not exceed mem_len


class TestPolicyNetwork:
    """Tests for PolicyNetwork."""

    def test_forward_shape(self):
        """Test output shape is correct."""
        policy = PolicyNetwork(
            state_dim=256,
            num_actions=12,
            action_seq_len=8,
        )
        state = torch.randn(2, 256)

        action_logits, goal_logits = policy(state)

        assert action_logits.shape == (2, 8, 12)
        assert goal_logits.shape == (2, 1)

    def test_with_sequence_input(self):
        """Test with sequence state input."""
        policy = PolicyNetwork(state_dim=256, num_actions=12, action_seq_len=8)
        state = torch.randn(2, 4, 256)  # (B, T, D)

        action_logits, goal_logits = policy(state)

        # Should use last state
        assert action_logits.shape == (2, 8, 12)

    def test_get_action(self):
        """Test action sampling."""
        policy = PolicyNetwork(state_dim=256, num_actions=12, action_seq_len=8)
        state = torch.randn(2, 256)

        actions, probs = policy.get_action(state, sample=True)

        assert actions.shape == (2, 8)
        assert probs.shape == (2, 8, 12)
        assert (actions >= 0).all() and (actions < 12).all()


class TestSIMAAgent:
    """Tests for complete SIMAAgent."""

    @pytest.fixture
    def agent(self):
        """Create a SIMA agent for testing."""
        config = SIMAConfig(
            embed_dim=128,  # Smaller for faster tests
            num_actions=12,
            action_seq_len=8,
        )
        return SIMAAgent(config)

    def test_forward(self, agent):
        """Test full forward pass."""
        frames = torch.randn(2, 4, 3, 160, 256)
        instructions = ["go forward", "turn left"]

        output = agent(frames, instructions)

        assert "action_logits" in output
        assert "goal_logits" in output
        assert "memory" in output
        assert "state" in output

        assert output["action_logits"].shape == (2, 8, 12)

    def test_forward_with_cfg(self, agent):
        """Test forward with classifier-free guidance."""
        frames = torch.randn(2, 4, 3, 160, 256)
        instructions = ["mine the block", "jump"]

        output = agent.forward_with_cfg(frames, instructions, guidance_scale=1.5)

        assert output["action_logits"].shape == (2, 8, 12)

    def test_get_action(self, agent):
        """Test action generation."""
        frames = torch.randn(1, 4, 3, 160, 256)
        instruction = "explore"

        actions, memory = agent.get_action(frames, instruction)

        assert actions.shape == (1, 8)
        assert memory is not None

    def test_memory_persistence(self, agent):
        """Test memory persists across calls."""
        frames = torch.randn(1, 4, 3, 160, 256)
        instruction = "go forward"

        memory = agent.init_memory(batch_size=1)

        for _ in range(3):
            actions, memory = agent.get_action(
                frames, instruction, memory
            )

        # Memory should have content
        assert memory[0] is not None


class TestIntegration:
    """Integration tests for the full pipeline."""

    def test_training_step(self):
        """Test a single training step."""
        from src.training.losses import SIMALoss

        config = SIMAConfig(embed_dim=128, num_actions=12, action_seq_len=8)
        agent = SIMAAgent(config)
        loss_fn = SIMALoss()

        # Create batch
        frames = torch.randn(4, 4, 3, 160, 256)
        instructions = ["go", "turn", "mine", "jump"]
        target_actions = torch.randint(0, 12, (4, 8))
        target_goal = torch.randint(0, 2, (4,)).float()

        # Forward pass
        output = agent(frames, instructions, use_cfg_dropout=True)

        # Compute loss
        losses = loss_fn(
            output["action_logits"],
            target_actions,
            output["goal_logits"],
            target_goal,
        )

        assert "total_loss" in losses
        assert losses["total_loss"].requires_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
