"""
SIMA Dataset

PyTorch Dataset for behavioral cloning from human demonstrations.
Each sample contains frames, instruction, actions, and goal achievement.
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


@dataclass
class DemonstrationSample:
    """
    A single demonstration sample for behavioral cloning.

    Attributes:
        frames: Sequence of game frames (T, C, H, W)
        instruction: Natural language instruction
        actions: Sequence of discrete actions (T,)
        goal_achieved: Whether the instruction was completed
        episode_id: Identifier for the source episode
        timestamp: Frame timestamp within episode
    """
    frames: np.ndarray
    instruction: str
    actions: np.ndarray
    goal_achieved: bool
    episode_id: str = ""
    timestamp: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "frames_shape": list(self.frames.shape),
            "instruction": self.instruction,
            "actions": self.actions.tolist(),
            "goal_achieved": self.goal_achieved,
            "episode_id": self.episode_id,
            "timestamp": self.timestamp,
        }


class SIMADataset(Dataset):
    """
    PyTorch Dataset for SIMA behavioral cloning.

    Loads demonstration data and provides samples for training.
    Each sample contains:
    - Stacked frames (input to vision encoder)
    - Instruction text (input to text encoder)
    - Action sequence (target for policy network)
    - Goal achievement label (target for auxiliary objective)
    """

    def __init__(
        self,
        data_dir: str,
        frame_size: Tuple[int, int] = (160, 256),
        frame_stack: int = 4,
        action_seq_len: int = 8,
        transform: Optional[callable] = None,
        split: str = "train",
    ):
        """
        Initialize the dataset.

        Args:
            data_dir: Directory containing demonstration data
            frame_size: Target frame size (H, W)
            frame_stack: Number of frames to stack
            action_seq_len: Length of action sequences
            transform: Optional transform for frames
            split: Dataset split ("train" or "val")
        """
        self.data_dir = Path(data_dir)
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.action_seq_len = action_seq_len
        self.transform = transform
        self.split = split

        self.samples: List[Dict] = []
        self._load_demonstrations()

    def _load_demonstrations(self):
        """Load demonstration metadata from data directory."""
        split_file = self.data_dir / f"{self.split}_samples.json"

        if split_file.exists():
            with open(split_file, "r") as f:
                self.samples = json.load(f)
            print(f"Loaded {len(self.samples)} {self.split} samples from {split_file}")
        else:
            # If no pre-computed splits, load all and use simple split
            all_samples_file = self.data_dir / "samples.json"
            if all_samples_file.exists():
                with open(all_samples_file, "r") as f:
                    all_samples = json.load(f)

                # Simple 80/20 split
                split_idx = int(len(all_samples) * 0.8)
                if self.split == "train":
                    self.samples = all_samples[:split_idx]
                else:
                    self.samples = all_samples[split_idx:]
                print(f"Loaded {len(self.samples)} {self.split} samples")
            else:
                print(f"Warning: No demonstration data found in {self.data_dir}")
                print("Creating synthetic samples for testing...")
                self._create_synthetic_samples()

    def _create_synthetic_samples(self, num_samples: int = 100):
        """Create synthetic samples for testing the pipeline."""
        from src.env.minecraft_env import INSTRUCTION_TEMPLATES, ActionSpace

        all_instructions = []
        for instructions in INSTRUCTION_TEMPLATES.values():
            all_instructions.extend(instructions)

        for i in range(num_samples):
            instruction = all_instructions[i % len(all_instructions)]
            self.samples.append({
                "episode_id": f"synthetic_{i}",
                "instruction": instruction,
                "start_frame": 0,
                "num_frames": self.frame_stack + self.action_seq_len,
                "goal_achieved": np.random.random() > 0.5,
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a training sample.

        Returns:
            Dictionary containing:
            - frames: (frame_stack, C, H, W) tensor
            - instruction: string
            - actions: (action_seq_len,) tensor of action indices
            - goal_achieved: bool tensor
        """
        sample = self.samples[idx]

        # Load or generate frames
        frames = self._load_frames(sample)

        # Load or generate actions
        actions = self._load_actions(sample)

        # Apply transforms if provided
        if self.transform:
            frames = self.transform(frames)

        return {
            "frames": torch.from_numpy(frames).float(),
            "instruction": sample["instruction"],
            "actions": torch.from_numpy(actions).long(),
            "goal_achieved": torch.tensor(sample["goal_achieved"]).float(),
        }

    def _load_frames(self, sample: Dict) -> np.ndarray:
        """Load frames for a sample."""
        frames_path = self.data_dir / "frames" / sample["episode_id"]

        if frames_path.exists():
            frames = []
            start = sample["start_frame"]
            for i in range(self.frame_stack):
                frame_path = frames_path / f"frame_{start + i:06d}.npy"
                if frame_path.exists():
                    frame = np.load(frame_path)
                else:
                    frame = np.zeros((3, *self.frame_size), dtype=np.float32)
                frames.append(frame)
            return np.stack(frames, axis=0)
        else:
            # Generate synthetic frames
            return np.random.rand(
                self.frame_stack, 3, self.frame_size[0], self.frame_size[1]
            ).astype(np.float32)

    def _load_actions(self, sample: Dict) -> np.ndarray:
        """Load actions for a sample."""
        actions_path = self.data_dir / "actions" / f"{sample['episode_id']}.npy"

        if actions_path.exists():
            all_actions = np.load(actions_path)
            start = sample["start_frame"]
            return all_actions[start:start + self.action_seq_len]
        else:
            # Generate random actions for synthetic data
            from src.env.minecraft_env import ActionSpace
            return np.random.randint(
                0, ActionSpace.num_actions(), size=self.action_seq_len
            )


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    frame_size: Tuple[int, int] = (160, 256),
    frame_stack: int = 4,
    action_seq_len: int = 8,
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and validation dataloaders.

    Args:
        data_dir: Directory containing demonstration data
        batch_size: Batch size for training
        num_workers: Number of data loading workers
        frame_size: Target frame size
        frame_stack: Number of frames to stack
        action_seq_len: Length of action sequences

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = SIMADataset(
        data_dir=data_dir,
        frame_size=frame_size,
        frame_stack=frame_stack,
        action_seq_len=action_seq_len,
        split="train",
    )

    val_dataset = SIMADataset(
        data_dir=data_dir,
        frame_size=frame_size,
        frame_stack=frame_stack,
        action_seq_len=action_seq_len,
        split="val",
    )

    # Custom collate function to handle string instructions
    def collate_fn(batch):
        return {
            "frames": torch.stack([item["frames"] for item in batch]),
            "instruction": [item["instruction"] for item in batch],
            "actions": torch.stack([item["actions"] for item in batch]),
            "goal_achieved": torch.stack([item["goal_achieved"] for item in batch]),
        }

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return train_loader, val_loader
