"""
SIMA Model Components

Based on Google DeepMind's SIMA architecture:
- Vision Encoder: Processes game frames (ResNet-18)
- Text Encoder: Encodes instructions (DistilBERT)
- Multimodal Fusion: Combines vision and language
- Transformer-XL Memory: Maintains temporal context
- Policy Network: Generates actions
"""

from src.models.vision_encoder import VisionEncoder
from src.models.text_encoder import TextEncoder
from src.models.fusion import MultimodalFusion
from src.models.memory import TransformerXLMemory
from src.models.policy import PolicyNetwork
from src.models.sima_agent import SIMAAgent

__all__ = [
    "VisionEncoder",
    "TextEncoder",
    "MultimodalFusion",
    "TransformerXLMemory",
    "PolicyNetwork",
    "SIMAAgent",
]
