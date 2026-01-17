"""
SIMA-Inspired Minecraft Agent

A language-instructable AI agent for Minecraft based on Google DeepMind's
SIMA (Scalable, Instructable, Multiworld Agent) architecture.

Components:
- Vision Encoder: Processes Minecraft frames using pretrained ResNet
- Text Encoder: Encodes natural language instructions using DistilBERT
- Multimodal Fusion: Combines vision and language representations
- Transformer-XL Memory: Maintains temporal context across frames
- Policy Network: Generates keyboard/mouse actions
"""

__version__ = "0.1.0"
__author__ = "Your Name"

from src.models.sima_agent import SIMAAgent

__all__ = ["SIMAAgent"]
