"""
Demonstration Collector

Collects human demonstrations for behavioral cloning training.
Supports both interactive collection and replay annotation.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np

from src.env.minecraft_env import MinecraftEnv, ActionSpace, INSTRUCTION_TEMPLATES


@dataclass
class Episode:
    """Recorded episode data."""
    episode_id: str
    frames: List[np.ndarray] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    instructions: List[Dict] = field(default_factory=list)  # {start, end, text, achieved}
    rewards: List[float] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)

    def add_frame(self, frame: np.ndarray, action: int, reward: float):
        self.frames.append(frame)
        self.actions.append(action)
        self.rewards.append(reward)

    def add_instruction(self, text: str, start_frame: int, end_frame: int, achieved: bool):
        self.instructions.append({
            "text": text,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "achieved": achieved,
        })

    @property
    def num_frames(self) -> int:
        return len(self.frames)


class DemonstrationCollector:
    """
    Collects human demonstrations for SIMA training.

    Two collection modes:
    1. Interactive: Human plays while another provides instructions
    2. Replay: Human plays freely, then annotates replay with instructions

    Based on SIMA's data collection methodology.
    """

    def __init__(
        self,
        env: MinecraftEnv,
        save_dir: str,
        fps: int = 20,
    ):
        """
        Initialize the collector.

        Args:
            env: Minecraft environment instance
            save_dir: Directory to save demonstrations
            fps: Target frames per second for recording
        """
        self.env = env
        self.save_dir = Path(save_dir)
        self.fps = fps
        self.frame_interval = 1.0 / fps

        self.current_episode: Optional[Episode] = None
        self.episodes: List[str] = []

        # Create save directories
        (self.save_dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.save_dir / "actions").mkdir(parents=True, exist_ok=True)
        (self.save_dir / "metadata").mkdir(parents=True, exist_ok=True)

    def start_episode(self, instruction: str = "") -> np.ndarray:
        """
        Start a new episode.

        Args:
            instruction: Initial instruction for the episode

        Returns:
            Initial observation
        """
        episode_id = f"ep_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{len(self.episodes)}"
        self.current_episode = Episode(
            episode_id=episode_id,
            metadata={
                "timestamp": datetime.now().isoformat(),
                "env_name": self.env.env_name,
            }
        )

        obs = self.env.reset(instruction)

        # Record initial frame (take first from stack)
        self.current_episode.add_frame(obs[0].copy(), ActionSpace.NO_OP, 0.0)

        if instruction:
            self.current_episode.instructions.append({
                "text": instruction,
                "start_frame": 0,
                "end_frame": -1,  # Will be set on completion
                "achieved": False,
            })

        return obs

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take a step and record the transition.

        Args:
            action: Action to take

        Returns:
            observation, reward, terminated, truncated, info
        """
        if self.current_episode is None:
            raise RuntimeError("No episode in progress. Call start_episode first.")

        obs, reward, terminated, truncated, info = self.env.step(action)

        # Record frame (take most recent from stack)
        self.current_episode.add_frame(obs[-1].copy(), action, reward)

        return obs, reward, terminated, truncated, info

    def set_instruction(self, instruction: str, achieved: bool = False):
        """
        Set a new instruction for the current segment.

        Args:
            instruction: New instruction text
            achieved: Whether previous instruction was achieved
        """
        if self.current_episode is None:
            return

        current_frame = self.current_episode.num_frames - 1

        # Close previous instruction if exists
        if self.current_episode.instructions:
            self.current_episode.instructions[-1]["end_frame"] = current_frame
            self.current_episode.instructions[-1]["achieved"] = achieved

        # Start new instruction
        self.current_episode.instructions.append({
            "text": instruction,
            "start_frame": current_frame,
            "end_frame": -1,
            "achieved": False,
        })

        self.env.set_instruction(instruction)

    def mark_instruction_complete(self, achieved: bool = True):
        """Mark the current instruction as complete."""
        if self.current_episode is None or not self.current_episode.instructions:
            return

        current_frame = self.current_episode.num_frames - 1
        self.current_episode.instructions[-1]["end_frame"] = current_frame
        self.current_episode.instructions[-1]["achieved"] = achieved

    def end_episode(self) -> str:
        """
        End the current episode and save data.

        Returns:
            Episode ID
        """
        if self.current_episode is None:
            raise RuntimeError("No episode in progress.")

        # Close any open instruction
        if self.current_episode.instructions:
            last_instr = self.current_episode.instructions[-1]
            if last_instr["end_frame"] == -1:
                last_instr["end_frame"] = self.current_episode.num_frames - 1

        episode_id = self.current_episode.episode_id

        # Save episode data
        self._save_episode(self.current_episode)

        self.episodes.append(episode_id)
        self.current_episode = None

        return episode_id

    def _save_episode(self, episode: Episode):
        """Save episode data to disk."""
        episode_id = episode.episode_id

        # Save frames
        frames_dir = self.save_dir / "frames" / episode_id
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(episode.frames):
            np.save(frames_dir / f"frame_{i:06d}.npy", frame)

        # Save actions
        actions_path = self.save_dir / "actions" / f"{episode_id}.npy"
        np.save(actions_path, np.array(episode.actions))

        # Save metadata
        metadata = {
            "episode_id": episode_id,
            "num_frames": episode.num_frames,
            "instructions": episode.instructions,
            "total_reward": sum(episode.rewards),
            **episode.metadata,
        }
        metadata_path = self.save_dir / "metadata" / f"{episode_id}.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        print(f"Saved episode {episode_id} with {episode.num_frames} frames")

    def generate_samples(self, frame_stack: int = 4, action_seq_len: int = 8):
        """
        Generate training samples from all collected episodes.

        Creates samples.json with all sample metadata for the dataset.
        """
        samples = []

        # Load all episode metadata
        metadata_dir = self.save_dir / "metadata"
        for metadata_file in metadata_dir.glob("*.json"):
            with open(metadata_file, "r") as f:
                episode_meta = json.load(f)

            # Generate samples from each instruction segment
            for instr in episode_meta.get("instructions", []):
                start = instr["start_frame"]
                end = instr["end_frame"]

                if end < 0:
                    end = episode_meta["num_frames"] - 1

                # Create sliding window samples
                segment_len = end - start + 1
                min_sample_len = frame_stack + action_seq_len

                if segment_len >= min_sample_len:
                    # Sample every few frames to avoid too much overlap
                    step = max(1, action_seq_len // 2)
                    for sample_start in range(start, end - min_sample_len + 1, step):
                        samples.append({
                            "episode_id": episode_meta["episode_id"],
                            "instruction": instr["text"],
                            "start_frame": sample_start,
                            "num_frames": min_sample_len,
                            "goal_achieved": instr["achieved"],
                        })

        # Save samples
        samples_path = self.save_dir / "samples.json"
        with open(samples_path, "w") as f:
            json.dump(samples, f, indent=2)

        print(f"Generated {len(samples)} training samples from {len(self.episodes)} episodes")
        return samples


def keyboard_to_action(key: str) -> int:
    """
    Map keyboard input to action.

    Standard WASD + mouse control mapping.
    """
    key_map = {
        "w": ActionSpace.FORWARD,
        "s": ActionSpace.BACK,
        "a": ActionSpace.LEFT,
        "d": ActionSpace.RIGHT,
        "space": ActionSpace.JUMP,
        "left_click": ActionSpace.ATTACK,
        "right_click": ActionSpace.USE,
        "left": ActionSpace.CAMERA_LEFT,
        "right": ActionSpace.CAMERA_RIGHT,
        "up": ActionSpace.CAMERA_UP,
        "down": ActionSpace.CAMERA_DOWN,
    }
    return key_map.get(key.lower(), ActionSpace.NO_OP)
