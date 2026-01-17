"""
SIMA Training Losses

Implements the training objectives for behavioral cloning:
1. Primary: Action prediction (cross-entropy)
2. Auxiliary: Goal achievement prediction (binary cross-entropy)

Also includes Classifier-Free Guidance utilities.
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class SIMALoss(nn.Module):
    """
    Combined loss for SIMA behavioral cloning training.

    Loss = action_loss + aux_weight * goal_loss

    Where:
    - action_loss: Cross-entropy for action prediction
    - goal_loss: Binary cross-entropy for goal achievement

    Based on SIMA's training objectives.
    """

    def __init__(
        self,
        aux_weight: float = 0.1,
        label_smoothing: float = 0.0,
        focal_gamma: float = 0.0,
    ):
        """
        Initialize the loss module.

        Args:
            aux_weight: Weight for auxiliary goal prediction loss
            label_smoothing: Label smoothing for action loss
            focal_gamma: Focal loss gamma (0 = no focal loss)
        """
        super().__init__()
        self.aux_weight = aux_weight
        self.label_smoothing = label_smoothing
        self.focal_gamma = focal_gamma

        self.action_loss_fn = nn.CrossEntropyLoss(
            label_smoothing=label_smoothing,
            reduction="none",
        )
        self.goal_loss_fn = nn.BCEWithLogitsLoss(reduction="mean")

    def forward(
        self,
        pred_actions: torch.Tensor,
        true_actions: torch.Tensor,
        pred_goal: torch.Tensor,
        true_goal: torch.Tensor,
        action_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute the combined loss.

        Args:
            pred_actions: Predicted action logits (B, seq_len, num_actions)
            true_actions: True action indices (B, seq_len)
            pred_goal: Predicted goal logits (B, 1)
            true_goal: True goal labels (B,) or (B, 1)
            action_mask: Optional mask for valid actions (B, seq_len)

        Returns:
            Dictionary containing:
            - total_loss: Combined loss
            - action_loss: Action prediction loss
            - goal_loss: Goal prediction loss
            - action_accuracy: Action prediction accuracy
        """
        B, S, A = pred_actions.shape

        # Reshape for cross-entropy: (B*S, A) vs (B*S,)
        pred_flat = pred_actions.view(-1, A)
        true_flat = true_actions.view(-1)

        # Action loss
        action_loss = self.action_loss_fn(pred_flat, true_flat)  # (B*S,)

        # Apply focal loss if specified
        if self.focal_gamma > 0:
            pt = torch.exp(-action_loss)
            action_loss = ((1 - pt) ** self.focal_gamma) * action_loss

        # Reshape and apply mask
        action_loss = action_loss.view(B, S)

        if action_mask is not None:
            action_loss = action_loss * action_mask
            action_loss = action_loss.sum() / action_mask.sum().clamp(min=1)
        else:
            action_loss = action_loss.mean()

        # Goal loss
        if true_goal.dim() == 1:
            true_goal = true_goal.unsqueeze(1)
        goal_loss = self.goal_loss_fn(pred_goal, true_goal.float())

        # Combined loss
        total_loss = action_loss + self.aux_weight * goal_loss

        # Compute accuracy
        with torch.no_grad():
            pred_classes = pred_actions.argmax(dim=-1)  # (B, S)
            correct = (pred_classes == true_actions).float()
            if action_mask is not None:
                accuracy = (correct * action_mask).sum() / action_mask.sum().clamp(min=1)
            else:
                accuracy = correct.mean()

        return {
            "total_loss": total_loss,
            "action_loss": action_loss,
            "goal_loss": goal_loss,
            "action_accuracy": accuracy,
        }


def apply_cfg(
    logits_cond: torch.Tensor,
    logits_uncond: torch.Tensor,
    guidance_scale: float = 1.5,
) -> torch.Tensor:
    """
    Apply Classifier-Free Guidance to action logits.

    CFG formula:
    π_CFG = π(image, ·) + λ(π(image, language) - π(image, ·))

    This strengthens the influence of the language conditioning,
    making the agent follow instructions more precisely.

    From SIMA paper's use of CFG for language conditioning.

    Args:
        logits_cond: Logits with language conditioning (B, S, A)
        logits_uncond: Logits without language (B, S, A)
        guidance_scale: CFG strength (λ). 1.0 = no guidance

    Returns:
        Guided logits (B, S, A)
    """
    if guidance_scale == 1.0:
        return logits_cond

    return logits_uncond + guidance_scale * (logits_cond - logits_uncond)


class SequenceLoss(nn.Module):
    """
    Loss for autoregressive action sequence generation.
    """

    def __init__(
        self,
        num_actions: int,
        pad_idx: int = -1,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.num_actions = num_actions
        self.pad_idx = pad_idx
        self.loss_fn = nn.CrossEntropyLoss(
            ignore_index=pad_idx,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        pred_logits: torch.Tensor,
        target_actions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute sequence loss.

        Args:
            pred_logits: (B, S, num_actions)
            target_actions: (B, S)

        Returns:
            Scalar loss
        """
        B, S, A = pred_logits.shape
        return self.loss_fn(
            pred_logits.view(-1, A),
            target_actions.view(-1),
        )


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for learning vision-language alignment.

    Can be used to pre-train the fusion module on image-instruction pairs.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        vision_embed: torch.Tensor,
        text_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE contrastive loss.

        Args:
            vision_embed: (B, D) vision embeddings
            text_embed: (B, D) text embeddings

        Returns:
            Contrastive loss
        """
        # Normalize embeddings
        vision_embed = F.normalize(vision_embed, dim=-1)
        text_embed = F.normalize(text_embed, dim=-1)

        # Compute similarity matrix
        logits = torch.matmul(vision_embed, text_embed.T) / self.temperature

        # Labels are the diagonal (matching pairs)
        labels = torch.arange(len(logits), device=logits.device)

        # Symmetric loss
        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.T, labels)

        return (loss_v2t + loss_t2v) / 2
