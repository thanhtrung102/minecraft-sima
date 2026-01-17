#!/usr/bin/env python3
"""
Installation Verification Script

Verifies that all components are installed and working correctly.

Usage:
    python scripts/verify_installation.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def check_imports():
    """Check that all required packages can be imported."""
    print("Checking imports...")

    required_packages = [
        ('torch', 'PyTorch'),
        ('torchvision', 'TorchVision'),
        ('transformers', 'HuggingFace Transformers'),
        ('einops', 'einops'),
        ('omegaconf', 'OmegaConf'),
        ('tqdm', 'tqdm'),
    ]

    optional_packages = [
        ('wandb', 'Weights & Biases'),
        ('minerl', 'MineRL'),
    ]

    all_good = True

    for package, name in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - MISSING (required)")
            all_good = False

    for package, name in optional_packages:
        try:
            __import__(package)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ⚠ {name} - missing (optional)")

    return all_good


def check_model_components():
    """Check that all model components can be instantiated."""
    print("\nChecking model components...")

    import torch

    try:
        from src.models.vision_encoder import VisionEncoder
        encoder = VisionEncoder(embed_dim=256)
        print("  ✓ VisionEncoder")
    except Exception as e:
        print(f"  ✗ VisionEncoder - {e}")
        return False

    try:
        from src.models.text_encoder import TextEncoder
        encoder = TextEncoder(embed_dim=256)
        print("  ✓ TextEncoder")
    except Exception as e:
        print(f"  ✗ TextEncoder - {e}")
        return False

    try:
        from src.models.fusion import MultimodalFusion
        fusion = MultimodalFusion(embed_dim=256)
        print("  ✓ MultimodalFusion")
    except Exception as e:
        print(f"  ✗ MultimodalFusion - {e}")
        return False

    try:
        from src.models.memory import TransformerXLMemory
        memory = TransformerXLMemory(embed_dim=256)
        print("  ✓ TransformerXLMemory")
    except Exception as e:
        print(f"  ✗ TransformerXLMemory - {e}")
        return False

    try:
        from src.models.policy import PolicyNetwork
        policy = PolicyNetwork(state_dim=256, num_actions=12)
        print("  ✓ PolicyNetwork")
    except Exception as e:
        print(f"  ✗ PolicyNetwork - {e}")
        return False

    try:
        from src.models.sima_agent import SIMAAgent
        agent = SIMAAgent()
        print("  ✓ SIMAAgent")
    except Exception as e:
        print(f"  ✗ SIMAAgent - {e}")
        return False

    return True


def check_forward_pass():
    """Check that a forward pass works end-to-end."""
    print("\nTesting forward pass...")

    import torch
    from src.models.sima_agent import SIMAAgent, SIMAConfig

    try:
        # Create small model for testing
        config = SIMAConfig(embed_dim=128)
        agent = SIMAAgent(config)

        # Create dummy input
        frames = torch.randn(2, 4, 3, 160, 256)
        instructions = ["go forward", "turn left"]

        # Forward pass
        agent.eval()
        with torch.no_grad():
            output = agent(frames, instructions)

        # Check outputs
        assert "action_logits" in output
        assert "goal_logits" in output
        assert "memory" in output
        assert "state" in output

        assert output["action_logits"].shape == (2, 8, 12)

        print("  ✓ Forward pass successful")
        print(f"    Action logits shape: {output['action_logits'].shape}")
        print(f"    State shape: {output['state'].shape}")

        return True

    except Exception as e:
        print(f"  ✗ Forward pass failed - {e}")
        import traceback
        traceback.print_exc()
        return False


def check_cfg():
    """Check that Classifier-Free Guidance works."""
    print("\nTesting Classifier-Free Guidance...")

    import torch
    from src.models.sima_agent import SIMAAgent, SIMAConfig

    try:
        config = SIMAConfig(embed_dim=128)
        agent = SIMAAgent(config)

        frames = torch.randn(1, 4, 3, 160, 256)
        instruction = "mine the block"

        agent.eval()
        with torch.no_grad():
            output = agent.forward_with_cfg(
                frames, [instruction],
                guidance_scale=1.5
            )

        assert output["action_logits"].shape == (1, 8, 12)

        print("  ✓ CFG working correctly")
        return True

    except Exception as e:
        print(f"  ✗ CFG failed - {e}")
        return False


def check_get_action():
    """Check action generation."""
    print("\nTesting action generation...")

    import torch
    from src.models.sima_agent import SIMAAgent, SIMAConfig

    try:
        config = SIMAConfig(embed_dim=128)
        agent = SIMAAgent(config)

        frames = torch.randn(1, 4, 3, 160, 256)
        instruction = "explore"

        actions, memory = agent.get_action(frames, instruction)

        assert actions.shape == (1, 8)
        assert all(0 <= a < 12 for a in actions[0])

        print("  ✓ Action generation working")
        print(f"    Generated actions: {actions[0].tolist()}")

        return True

    except Exception as e:
        print(f"  ✗ Action generation failed - {e}")
        return False


def check_loss():
    """Check loss computation."""
    print("\nTesting loss computation...")

    import torch
    from src.training.losses import SIMALoss

    try:
        loss_fn = SIMALoss()

        action_logits = torch.randn(4, 8, 12)
        target_actions = torch.randint(0, 12, (4, 8))
        goal_logits = torch.randn(4, 1)
        target_goal = torch.randint(0, 2, (4,)).float()

        losses = loss_fn(action_logits, target_actions, goal_logits, target_goal)

        assert "total_loss" in losses
        assert "action_loss" in losses
        assert "goal_loss" in losses
        assert "action_accuracy" in losses

        print("  ✓ Loss computation working")
        print(f"    Total loss: {losses['total_loss'].item():.4f}")
        print(f"    Accuracy: {losses['action_accuracy'].item():.4f}")

        return True

    except Exception as e:
        print(f"  ✗ Loss computation failed - {e}")
        return False


def main():
    print("=" * 60)
    print("SIMA Implementation Verification")
    print("=" * 60)

    checks = [
        ("Imports", check_imports),
        ("Model Components", check_model_components),
        ("Forward Pass", check_forward_pass),
        ("Classifier-Free Guidance", check_cfg),
        ("Action Generation", check_get_action),
        ("Loss Computation", check_loss),
    ]

    results = []
    for name, check_func in checks:
        try:
            success = check_func()
            results.append((name, success))
        except Exception as e:
            print(f"\n✗ {name} check crashed: {e}")
            results.append((name, False))

    print("\n" + "=" * 60)
    print("Verification Summary")
    print("=" * 60)

    for name, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"  {status}: {name}")

    all_passed = all(success for _, success in results)

    print("\n" + "=" * 60)
    if all_passed:
        print("✓ All checks passed! Installation is complete.")
        print("\nNext steps:")
        print("  1. Collect demonstrations: python scripts/collect_demos.py")
        print("  2. Train model: python scripts/train.py")
        print("  3. Evaluate: python scripts/evaluate.py --checkpoint checkpoints/best.pt")
    else:
        print("✗ Some checks failed. Please review the errors above.")
        return 1

    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
