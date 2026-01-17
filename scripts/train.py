#!/usr/bin/env python3
"""
SIMA Training Script

Train a SIMA agent on Minecraft demonstrations using behavioral cloning.

Usage:
    python scripts/train.py --config configs/default.yaml
    python scripts/train.py --data-dir data/demos --epochs 50
"""

import argparse
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.sima_agent import SIMAAgent, SIMAConfig
from src.data.dataset import create_dataloaders
from src.training.trainer import SIMATrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train SIMA agent")

    # Data
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/demonstrations",
        help="Directory containing demonstration data",
    )

    # Model
    parser.add_argument(
        "--embed-dim",
        type=int,
        default=256,
        help="Embedding dimension",
    )
    parser.add_argument(
        "--num-actions",
        type=int,
        default=12,
        help="Number of discrete actions",
    )
    parser.add_argument(
        "--action-seq-len",
        type=int,
        default=8,
        help="Action sequence length",
    )

    # Training
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1000,
        help="LR warmup steps",
    )

    # Misc
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config file (overrides other args)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument(
        "--resume",
        type=str,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable W&B logging",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device for training",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # Load config if provided
    if args.config:
        config = OmegaConf.load(args.config)
    else:
        config = OmegaConf.create({
            "model": {
                "embed_dim": args.embed_dim,
                "num_actions": args.num_actions,
                "action_seq_len": args.action_seq_len,
            },
            "training": {
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "max_epochs": args.epochs,
                "warmup_steps": args.warmup_steps,
            },
            "data": {
                "frame_size": [160, 256],
                "frame_stack": 4,
            },
        })

    print("=" * 60)
    print("SIMA Agent Training")
    print("=" * 60)
    print(f"Device: {args.device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Checkpoint directory: {args.checkpoint_dir}")
    print("=" * 60)

    # Create model
    model_config = SIMAConfig(
        embed_dim=config.model.embed_dim,
        num_actions=config.model.num_actions,
        action_seq_len=config.model.action_seq_len,
    )
    model = SIMAAgent(model_config)

    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Create data loaders
    train_loader, val_loader = create_dataloaders(
        data_dir=args.data_dir,
        batch_size=config.training.batch_size,
        frame_size=tuple(config.data.frame_size),
        frame_stack=config.data.frame_stack,
        action_seq_len=config.model.action_seq_len,
    )

    # Create trainer
    trainer = SIMATrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=config.training.learning_rate,
        max_epochs=config.training.max_epochs,
        warmup_steps=config.training.warmup_steps,
        checkpoint_dir=args.checkpoint_dir,
        use_wandb=not args.no_wandb,
        device=args.device,
    )

    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # Train
    metrics = trainer.train()

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Final train loss: {metrics.get('train_loss', 'N/A'):.4f}")
    print(f"Final train accuracy: {metrics.get('train_accuracy', 'N/A'):.4f}")
    if 'val_loss' in metrics:
        print(f"Best val loss: {trainer.best_val_loss:.4f}")
    print(f"Checkpoints saved to: {args.checkpoint_dir}")


if __name__ == "__main__":
    main()
