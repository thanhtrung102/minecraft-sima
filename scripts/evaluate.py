#!/usr/bin/env python3
"""
SIMA Evaluation Script

Evaluate a trained SIMA agent on Minecraft tasks.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/best.pt
    python scripts/evaluate.py --checkpoint checkpoints/best.pt --record
"""

import argparse
from pathlib import Path
import sys
from typing import Dict, List
import json

import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.sima_agent import SIMAAgent
from src.env.minecraft_env import MinecraftEnv, ActionSpace, INSTRUCTION_TEMPLATES


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SIMA agent")

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes per instruction",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=200,
        help="Maximum steps per episode",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.5,
        help="CFG guidance scale",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=1.0,
        help="Sampling temperature",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record evaluation videos",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="evaluation_results",
        help="Output directory for results",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )

    return parser.parse_args()


class SIMAEvaluator:
    """Evaluator for SIMA agent."""

    def __init__(
        self,
        model: SIMAAgent,
        env: MinecraftEnv,
        device: str = "cuda",
    ):
        self.model = model.to(device).eval()
        self.env = env
        self.device = device

    @torch.no_grad()
    def evaluate_instruction(
        self,
        instruction: str,
        num_episodes: int = 10,
        max_steps: int = 200,
        guidance_scale: float = 1.5,
        temperature: float = 1.0,
    ) -> Dict:
        """
        Evaluate agent on a specific instruction.

        Returns metrics for this instruction.
        """
        results = []

        for episode in range(num_episodes):
            obs = self.env.reset(instruction)
            memory = self.model.init_memory(batch_size=1)

            episode_reward = 0.0
            episode_steps = 0
            actions_taken = []

            for step in range(max_steps):
                # Prepare observation
                frames = torch.from_numpy(obs).unsqueeze(0).to(self.device)

                # Get action
                actions, memory = self.model.get_action(
                    frames,
                    instruction,
                    memory,
                    temperature=temperature,
                    guidance_scale=guidance_scale,
                )

                # Take first action from sequence
                action = actions[0, 0].item()
                actions_taken.append(action)

                # Step environment
                obs, reward, terminated, truncated, info = self.env.step(action)

                episode_reward += reward
                episode_steps += 1

                if terminated or truncated:
                    break

            results.append({
                "episode": episode,
                "reward": episode_reward,
                "steps": episode_steps,
                "actions": actions_taken,
            })

        # Aggregate metrics
        return {
            "instruction": instruction,
            "num_episodes": num_episodes,
            "mean_reward": np.mean([r["reward"] for r in results]),
            "std_reward": np.std([r["reward"] for r in results]),
            "mean_steps": np.mean([r["steps"] for r in results]),
            "episodes": results,
        }

    def evaluate_all(
        self,
        instructions: List[str],
        num_episodes: int = 10,
        max_steps: int = 200,
        guidance_scale: float = 1.5,
        temperature: float = 1.0,
    ) -> Dict:
        """Evaluate on all instructions."""
        all_results = {}
        category_metrics = {}

        for category, category_instructions in INSTRUCTION_TEMPLATES.items():
            category_results = []

            for instruction in tqdm(category_instructions, desc=f"Evaluating {category}"):
                result = self.evaluate_instruction(
                    instruction,
                    num_episodes,
                    max_steps,
                    guidance_scale,
                    temperature,
                )
                category_results.append(result)
                all_results[instruction] = result

            # Aggregate category metrics
            category_metrics[category] = {
                "mean_reward": np.mean([r["mean_reward"] for r in category_results]),
                "mean_steps": np.mean([r["mean_steps"] for r in category_results]),
                "num_instructions": len(category_instructions),
            }

        return {
            "by_instruction": all_results,
            "by_category": category_metrics,
            "overall": {
                "mean_reward": np.mean([r["mean_reward"] for r in all_results.values()]),
                "total_instructions": len(all_results),
            },
        }


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SIMA Agent Evaluation")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {args.device}")
    print(f"Guidance scale: {args.guidance_scale}")
    print("=" * 60)

    # Load model
    print("\nLoading model...")
    model = SIMAAgent.load(args.checkpoint, device=args.device)

    # Create environment
    env = MinecraftEnv()

    # Create evaluator
    evaluator = SIMAEvaluator(model, env, device=args.device)

    # Collect all instructions
    all_instructions = []
    for instructions in INSTRUCTION_TEMPLATES.values():
        all_instructions.extend(instructions)

    print(f"\nEvaluating on {len(all_instructions)} instructions...")

    # Run evaluation
    results = evaluator.evaluate_all(
        all_instructions,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        guidance_scale=args.guidance_scale,
        temperature=args.temperature,
    )

    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=float)

    # Print summary
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)

    print("\nBy Category:")
    for category, metrics in results["by_category"].items():
        print(f"  {category}:")
        print(f"    Mean Reward: {metrics['mean_reward']:.4f}")
        print(f"    Mean Steps: {metrics['mean_steps']:.1f}")

    print(f"\nOverall Mean Reward: {results['overall']['mean_reward']:.4f}")
    print(f"Results saved to: {results_path}")

    env.close()


if __name__ == "__main__":
    main()
