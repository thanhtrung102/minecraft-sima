"""
Minecraft Environment Wrapper

Provides a standardized interface for interacting with MineRL environments,
with a simplified action space matching the SIMA approach.
"""

from typing import Dict, Tuple, Optional, Any
from dataclasses import dataclass
from enum import IntEnum
import numpy as np

try:
    import minerl
    import gymnasium as gym
    MINERL_AVAILABLE = True
except ImportError:
    MINERL_AVAILABLE = False
    print("Warning: MineRL not installed. Using mock environment for development.")


class ActionSpace(IntEnum):
    """
    Simplified discrete action space for SIMA agent.
    Maps to MineRL's continuous action space.
    """
    FORWARD = 0
    BACK = 1
    LEFT = 2
    RIGHT = 3
    JUMP = 4
    ATTACK = 5
    USE = 6
    CAMERA_LEFT = 7
    CAMERA_RIGHT = 8
    CAMERA_UP = 9
    CAMERA_DOWN = 10
    NO_OP = 11

    @classmethod
    def num_actions(cls) -> int:
        return len(cls)

    @classmethod
    def to_string(cls, action: int) -> str:
        return cls(action).name.lower().replace("_", " ")


@dataclass
class ActionConfig:
    """Configuration for action space mapping."""
    camera_delta: float = 10.0  # Degrees per camera action


class MinecraftEnv:
    """
    Wrapper for MineRL environments with simplified action space.

    Provides:
    - Discrete action space (12 actions)
    - Normalized image observations
    - Instruction annotation interface

    Based on SIMA's approach of using keyboard/mouse outputs.
    """

    def __init__(
        self,
        env_name: str = "MineRLBasaltFindCave-v0",
        frame_size: Tuple[int, int] = (160, 256),
        frame_stack: int = 4,
        action_config: Optional[ActionConfig] = None,
    ):
        """
        Initialize the Minecraft environment wrapper.

        Args:
            env_name: Name of the MineRL environment
            frame_size: Target frame size (H, W)
            frame_stack: Number of frames to stack
            action_config: Configuration for action mapping
        """
        self.env_name = env_name
        self.frame_size = frame_size
        self.frame_stack = frame_stack
        self.action_config = action_config or ActionConfig()

        self._env = None
        self._frame_buffer = None
        self._current_instruction = ""

    def _create_env(self):
        """Create the underlying MineRL environment."""
        if MINERL_AVAILABLE:
            self._env = gym.make(self.env_name)
        else:
            # Mock environment for development/testing
            self._env = MockMinecraftEnv(self.frame_size)

    def reset(self, instruction: str = "") -> np.ndarray:
        """
        Reset the environment and return initial observation.

        Args:
            instruction: Natural language instruction for the task

        Returns:
            Stacked frames as numpy array (frame_stack, C, H, W)
        """
        if self._env is None:
            self._create_env()

        obs, _ = self._env.reset()
        self._current_instruction = instruction

        # Process observation
        frame = self._process_frame(obs)

        # Initialize frame buffer with repeated first frame
        self._frame_buffer = [frame.copy() for _ in range(self.frame_stack)]

        return self._get_stacked_frames()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Take a step in the environment.

        Args:
            action: Discrete action from ActionSpace

        Returns:
            observation, reward, terminated, truncated, info
        """
        # Convert discrete action to MineRL action dict
        minerl_action = self._discrete_to_minerl_action(action)

        obs, reward, terminated, truncated, info = self._env.step(minerl_action)

        # Process and update frame buffer
        frame = self._process_frame(obs)
        self._frame_buffer.pop(0)
        self._frame_buffer.append(frame)

        # Add instruction to info
        info["instruction"] = self._current_instruction
        info["action_name"] = ActionSpace.to_string(action)

        return self._get_stacked_frames(), reward, terminated, truncated, info

    def _process_frame(self, obs: Dict[str, Any]) -> np.ndarray:
        """
        Process raw observation into normalized frame.

        Args:
            obs: Raw observation dict from MineRL

        Returns:
            Processed frame as (C, H, W) numpy array, normalized to [0, 1]
        """
        if isinstance(obs, dict):
            frame = obs.get("pov", obs.get("rgb", None))
        else:
            frame = obs

        if frame is None:
            raise ValueError("Could not extract frame from observation")

        # Resize frame
        import cv2
        frame = cv2.resize(frame, (self.frame_size[1], self.frame_size[0]))

        # Convert to CHW format and normalize
        frame = frame.transpose(2, 0, 1).astype(np.float32) / 255.0

        return frame

    def _get_stacked_frames(self) -> np.ndarray:
        """Get stacked frames from buffer."""
        return np.stack(self._frame_buffer, axis=0)

    def _discrete_to_minerl_action(self, action: int) -> Dict[str, Any]:
        """
        Convert discrete action to MineRL action dictionary.

        Based on SIMA's keyboard/mouse action interface.
        """
        # Initialize with no-op
        minerl_action = {
            "forward": 0,
            "back": 0,
            "left": 0,
            "right": 0,
            "jump": 0,
            "attack": 0,
            "use": 0,
            "camera": np.array([0.0, 0.0]),
        }

        camera_delta = self.action_config.camera_delta

        if action == ActionSpace.FORWARD:
            minerl_action["forward"] = 1
        elif action == ActionSpace.BACK:
            minerl_action["back"] = 1
        elif action == ActionSpace.LEFT:
            minerl_action["left"] = 1
        elif action == ActionSpace.RIGHT:
            minerl_action["right"] = 1
        elif action == ActionSpace.JUMP:
            minerl_action["jump"] = 1
        elif action == ActionSpace.ATTACK:
            minerl_action["attack"] = 1
        elif action == ActionSpace.USE:
            minerl_action["use"] = 1
        elif action == ActionSpace.CAMERA_LEFT:
            minerl_action["camera"] = np.array([0.0, -camera_delta])
        elif action == ActionSpace.CAMERA_RIGHT:
            minerl_action["camera"] = np.array([0.0, camera_delta])
        elif action == ActionSpace.CAMERA_UP:
            minerl_action["camera"] = np.array([-camera_delta, 0.0])
        elif action == ActionSpace.CAMERA_DOWN:
            minerl_action["camera"] = np.array([camera_delta, 0.0])
        # NO_OP: all zeros (already set)

        return minerl_action

    def set_instruction(self, instruction: str):
        """Update the current instruction."""
        self._current_instruction = instruction

    def get_instruction(self) -> str:
        """Get the current instruction."""
        return self._current_instruction

    def close(self):
        """Close the environment."""
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def num_actions(self) -> int:
        """Number of discrete actions."""
        return ActionSpace.num_actions()

    @property
    def observation_shape(self) -> Tuple[int, int, int, int]:
        """Shape of stacked observation: (frame_stack, C, H, W)."""
        return (self.frame_stack, 3, self.frame_size[0], self.frame_size[1])


class MockMinecraftEnv:
    """
    Mock environment for development without MineRL installation.
    Generates random frames for testing the pipeline.
    """

    def __init__(self, frame_size: Tuple[int, int]):
        self.frame_size = frame_size
        self._step_count = 0
        self._max_steps = 1000

    def reset(self):
        self._step_count = 0
        obs = self._generate_obs()
        return obs, {}

    def step(self, action):
        self._step_count += 1
        obs = self._generate_obs()
        reward = 0.0
        terminated = False
        truncated = self._step_count >= self._max_steps
        info = {}
        return obs, reward, terminated, truncated, info

    def _generate_obs(self):
        # Generate a random frame with some structure
        frame = np.random.randint(
            0, 256,
            (self.frame_size[0], self.frame_size[1], 3),
            dtype=np.uint8
        )
        # Add sky-like gradient at top
        for i in range(self.frame_size[0] // 3):
            frame[i, :, 2] = min(255, 150 + i * 2)  # Blue sky
        return {"pov": frame}

    def close(self):
        pass


# Instruction templates for different task categories
INSTRUCTION_TEMPLATES = {
    "navigation": [
        "go forward",
        "turn left",
        "turn right",
        "look up",
        "look down",
        "move backward",
        "jump",
    ],
    "mining": [
        "mine the block",
        "mine the tree",
        "dig down",
        "break the stone",
        "chop wood",
    ],
    "interaction": [
        "open inventory",
        "place a block",
        "use the item",
        "pick up the item",
        "craft an item",
    ],
    "exploration": [
        "find water",
        "find a cave",
        "climb the mountain",
        "cross the river",
        "explore the forest",
    ],
}


def get_all_instructions() -> list:
    """Get all instruction templates."""
    instructions = []
    for category_instructions in INSTRUCTION_TEMPLATES.values():
        instructions.extend(category_instructions)
    return instructions
