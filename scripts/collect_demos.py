#!/usr/bin/env python3
"""
Demonstration Collection Script

Collects human demonstrations for SIMA training.

Usage:
    python scripts/collect_demos.py --num-episodes 50
    python scripts/collect_demos.py --mode interactive
"""

import argparse
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.env.minecraft_env import MinecraftEnv, ActionSpace, INSTRUCTION_TEMPLATES
from src.data.collector import DemonstrationCollector, keyboard_to_action


def parse_args():
    parser = argparse.ArgumentParser(description="Collect demonstrations")

    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of episodes to collect",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="data/demonstrations",
        help="Directory to save demonstrations",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=20,
        help="Recording frames per second",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["interactive", "replay"],
        default="interactive",
        help="Collection mode",
    )

    return parser.parse_args()


def interactive_mode(collector: DemonstrationCollector, num_episodes: int):
    """
    Interactive collection mode.

    Two players: one plays, another provides instructions.
    """
    print("\n" + "=" * 60)
    print("Interactive Demonstration Collection")
    print("=" * 60)
    print("\nControls:")
    print("  W/A/S/D: Movement")
    print("  Space: Jump")
    print("  Mouse: Camera")
    print("  Left Click: Attack/Mine")
    print("  Right Click: Use/Place")
    print("  Q: Quit episode")
    print("\nInstructor will provide instructions via console.")
    print("=" * 60 + "\n")

    for episode_idx in range(num_episodes):
        print(f"\n--- Episode {episode_idx + 1}/{num_episodes} ---")

        # Get initial instruction
        instruction = input("Enter initial instruction: ")

        # Start episode
        obs = collector.start_episode(instruction)

        print("Playing... (Press Q to end episode)")

        done = False
        while not done:
            # In a real implementation, you would:
            # 1. Get keyboard/mouse input
            # 2. Display the game
            # 3. Allow instructor to change instructions

            # For now, simulate with random actions
            print("  [Placeholder: In real implementation, capture actual gameplay]")

            # Simulated action (replace with actual input)
            action = ActionSpace.NO_OP

            # Take step
            obs, reward, terminated, truncated, info = collector.step(action)

            done = terminated or truncated

            # Check for instruction changes
            if input("New instruction? (y/n): ").lower() == 'y':
                new_instruction = input("Enter new instruction: ")
                achieved = input("Was previous instruction achieved? (y/n): ").lower() == 'y'
                collector.set_instruction(new_instruction, achieved=achieved)

        # Mark final instruction complete
        achieved = input("Was final instruction achieved? (y/n): ").lower() == 'y'
        collector.mark_instruction_complete(achieved=achieved)

        # End episode
        episode_id = collector.end_episode()
        print(f"Episode {episode_id} saved!")

    # Generate training samples
    collector.generate_samples()


def replay_mode(collector: DemonstrationCollector, num_episodes: int):
    """
    Replay annotation mode.

    Player plays freely, then watches replay and annotates with instructions.
    """
    print("\n" + "=" * 60)
    print("Replay Demonstration Collection")
    print("=" * 60)
    print("\n1. First, play the game freely")
    print("2. Then, watch replay and annotate with instructions")
    print("=" * 60 + "\n")

    for episode_idx in range(num_episodes):
        print(f"\n--- Episode {episode_idx + 1}/{num_episodes} ---")
        print("Step 1: Recording gameplay...")

        # Start episode without instruction
        obs = collector.start_episode()

        # Record gameplay
        print("Playing... (Simulated)")

        # Simulate gameplay (replace with actual recording)
        for step in range(100):
            action = ActionSpace.NO_OP
            obs, reward, terminated, truncated, info = collector.step(action)

            if terminated or truncated:
                break

        print(f"\nRecorded {collector.current_episode.num_frames} frames")

        # Step 2: Annotate replay
        print("\nStep 2: Annotating replay...")

        while True:
            start_frame = int(input("  Start frame: "))
            end_frame = int(input("  End frame: "))
            instruction = input("  Instruction: ")
            achieved = input("  Achieved? (y/n): ").lower() == 'y'

            collector.current_episode.add_instruction(
                instruction,
                start_frame,
                end_frame,
                achieved,
            )

            if input("  Add another instruction? (y/n): ").lower() != 'y':
                break

        # End episode
        episode_id = collector.end_episode()
        print(f"Episode {episode_id} annotated and saved!")

    # Generate training samples
    collector.generate_samples()


def main():
    args = parse_args()

    print("SIMA Demonstration Collector")
    print(f"Mode: {args.mode}")
    print(f"Episodes to collect: {args.num_episodes}")
    print(f"Save directory: {args.save_dir}\n")

    # Create environment
    env = MinecraftEnv()

    # Create collector
    collector = DemonstrationCollector(
        env=env,
        save_dir=args.save_dir,
        fps=args.fps,
    )

    # Run collection
    if args.mode == "interactive":
        interactive_mode(collector, args.num_episodes)
    else:
        replay_mode(collector, args.num_episodes)

    env.close()

    print("\n" + "=" * 60)
    print("Collection Complete!")
    print("=" * 60)
    print(f"Collected {len(collector.episodes)} episodes")
    print(f"Data saved to: {args.save_dir}")
    print("\nNext steps:")
    print("  1. Review collected data")
    print("  2. Train agent: python scripts/train.py")


if __name__ == "__main__":
    main()
