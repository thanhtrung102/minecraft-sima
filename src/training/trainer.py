"""
SIMA Trainer

Training loop for behavioral cloning with:
- Mixed precision training
- Gradient accumulation
- Learning rate scheduling
- Logging to Weights & Biases
"""

from typing import Dict, Optional, Tuple, List
from pathlib import Path
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from src.models.sima_agent import SIMAAgent, SIMAConfig
from src.training.losses import SIMALoss


class SIMATrainer:
    """
    Trainer for SIMA agent using behavioral cloning.

    Features:
    - Mixed precision training (AMP)
    - Gradient clipping
    - Learning rate warmup and cosine decay
    - Memory-aware training (for Transformer-XL)
    - Weights & Biases logging
    - Checkpoint saving
    """

    def __init__(
        self,
        model: SIMAAgent,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        max_epochs: int = 100,
        warmup_steps: int = 1000,
        gradient_clip_val: float = 1.0,
        aux_loss_weight: float = 0.1,
        cfg_dropout_prob: float = 0.1,
        checkpoint_dir: str = "checkpoints",
        log_every_n_steps: int = 50,
        save_top_k: int = 3,
        project_name: str = "minecraft-sima",
        use_wandb: bool = True,
        device: str = "cuda",
    ):
        """
        Initialize the trainer.

        Args:
            model: SIMA agent model
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Peak learning rate
            weight_decay: AdamW weight decay
            max_epochs: Maximum training epochs
            warmup_steps: LR warmup steps
            gradient_clip_val: Gradient clipping value
            aux_loss_weight: Weight for goal prediction loss
            cfg_dropout_prob: CFG dropout probability
            checkpoint_dir: Directory for checkpoints
            log_every_n_steps: Logging frequency
            save_top_k: Number of best checkpoints to keep
            project_name: W&B project name
            use_wandb: Whether to use W&B logging
            device: Device for training
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.max_epochs = max_epochs
        self.gradient_clip_val = gradient_clip_val
        self.cfg_dropout_prob = cfg_dropout_prob
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_every_n_steps = log_every_n_steps
        self.save_top_k = save_top_k
        self.device = device
        self.use_wandb = use_wandb and WANDB_AVAILABLE

        # Create checkpoint directory
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Loss function
        self.loss_fn = SIMALoss(aux_weight=aux_loss_weight)

        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        # Learning rate scheduler with warmup
        total_steps = len(train_loader) * max_epochs
        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps - warmup_steps,
            eta_min=learning_rate * 0.01,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_steps],
        )

        # Mixed precision
        self.scaler = torch.amp.GradScaler()

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_val_loss = float("inf")
        self.best_checkpoints: List[Tuple[float, str]] = []

        # Initialize W&B
        if self.use_wandb:
            wandb.init(
                project=project_name,
                config={
                    "learning_rate": learning_rate,
                    "weight_decay": weight_decay,
                    "max_epochs": max_epochs,
                    "warmup_steps": warmup_steps,
                    "gradient_clip_val": gradient_clip_val,
                    "aux_loss_weight": aux_loss_weight,
                    "cfg_dropout_prob": cfg_dropout_prob,
                    "model_config": vars(model.config) if hasattr(model, 'config') else {},
                },
            )
            wandb.watch(model, log="gradients", log_freq=100)

    def train(self) -> Dict[str, float]:
        """
        Run the full training loop.

        Returns:
            Dictionary with final metrics
        """
        print(f"Starting training for {self.max_epochs} epochs")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")

        final_metrics = {}

        for epoch in range(self.max_epochs):
            self.current_epoch = epoch

            # Training epoch
            train_metrics = self._train_epoch()

            # Validation epoch
            if self.val_loader:
                val_metrics = self._validate_epoch()
                final_metrics.update(val_metrics)

                # Save best model
                if val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["val_loss"]
                    self._save_checkpoint(is_best=True)
            else:
                self._save_checkpoint(is_best=False)

            final_metrics.update(train_metrics)

            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{self.max_epochs}")
            print(f"  Train Loss: {train_metrics['train_loss']:.4f}")
            print(f"  Train Accuracy: {train_metrics['train_accuracy']:.4f}")
            if self.val_loader:
                print(f"  Val Loss: {val_metrics['val_loss']:.4f}")
                print(f"  Val Accuracy: {val_metrics['val_accuracy']:.4f}")

        if self.use_wandb:
            wandb.finish()

        return final_metrics

    def _train_epoch(self) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()

        epoch_loss = 0.0
        epoch_action_loss = 0.0
        epoch_goal_loss = 0.0
        epoch_accuracy = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")

        for batch in pbar:
            # Move data to device
            frames = batch["frames"].to(self.device)
            instructions = batch["instruction"]
            actions = batch["actions"].to(self.device)
            goal_achieved = batch["goal_achieved"].to(self.device)

            # Forward pass with mixed precision
            with torch.amp.autocast(device_type='cuda'):
                output = self.model(
                    frames,
                    instructions,
                    use_cfg_dropout=True,
                )

                losses = self.loss_fn(
                    output["action_logits"],
                    actions,
                    output["goal_logits"],
                    goal_achieved,
                )

            # Backward pass
            self.optimizer.zero_grad()
            self.scaler.scale(losses["total_loss"]).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.gradient_clip_val,
            )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Accumulate metrics
            epoch_loss += losses["total_loss"].item()
            epoch_action_loss += losses["action_loss"].item()
            epoch_goal_loss += losses["goal_loss"].item()
            epoch_accuracy += losses["action_accuracy"].item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({
                "loss": losses["total_loss"].item(),
                "acc": losses["action_accuracy"].item(),
            })

            # Logging
            if self.global_step % self.log_every_n_steps == 0 and self.use_wandb:
                wandb.log({
                    "train/loss": losses["total_loss"].item(),
                    "train/action_loss": losses["action_loss"].item(),
                    "train/goal_loss": losses["goal_loss"].item(),
                    "train/accuracy": losses["action_accuracy"].item(),
                    "train/lr": self.scheduler.get_last_lr()[0],
                    "global_step": self.global_step,
                })

            self.global_step += 1

        # Average metrics
        return {
            "train_loss": epoch_loss / num_batches,
            "train_action_loss": epoch_action_loss / num_batches,
            "train_goal_loss": epoch_goal_loss / num_batches,
            "train_accuracy": epoch_accuracy / num_batches,
        }

    @torch.no_grad()
    def _validate_epoch(self) -> Dict[str, float]:
        """Run one validation epoch."""
        self.model.eval()

        epoch_loss = 0.0
        epoch_accuracy = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating"):
            frames = batch["frames"].to(self.device)
            instructions = batch["instruction"]
            actions = batch["actions"].to(self.device)
            goal_achieved = batch["goal_achieved"].to(self.device)

            with torch.amp.autocast(device_type='cuda'):
                output = self.model(frames, instructions)

                losses = self.loss_fn(
                    output["action_logits"],
                    actions,
                    output["goal_logits"],
                    goal_achieved,
                )

            epoch_loss += losses["total_loss"].item()
            epoch_accuracy += losses["action_accuracy"].item()
            num_batches += 1

        metrics = {
            "val_loss": epoch_loss / num_batches,
            "val_accuracy": epoch_accuracy / num_batches,
        }

        if self.use_wandb:
            wandb.log({
                "val/loss": metrics["val_loss"],
                "val/accuracy": metrics["val_accuracy"],
                "epoch": self.current_epoch,
            })

        return metrics

    def _save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.model.config if hasattr(self.model, 'config') else None,
        }

        # Save latest
        latest_path = self.checkpoint_dir / "latest.pt"
        torch.save(checkpoint, latest_path)

        # Save best
        if is_best:
            best_path = self.checkpoint_dir / "best.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best model with val_loss: {self.best_val_loss:.4f}")

        # Save top-k checkpoints
        epoch_path = self.checkpoint_dir / f"epoch_{self.current_epoch}.pt"
        torch.save(checkpoint, epoch_path)

        # Manage checkpoint history
        self.best_checkpoints.append((self.best_val_loss, str(epoch_path)))
        self.best_checkpoints.sort(key=lambda x: x[0])

        if len(self.best_checkpoints) > self.save_top_k:
            _, to_remove = self.best_checkpoints.pop()
            Path(to_remove).unlink(missing_ok=True)

    def load_checkpoint(self, checkpoint_path: str):
        """Load from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])

        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        print(f"Loaded checkpoint from epoch {self.current_epoch}")
