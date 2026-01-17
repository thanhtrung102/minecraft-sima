# SIMA-Inspired Minecraft Agent

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A language-instructable AI agent for Minecraft based on Google DeepMind's **SIMA** (Scalable, Instructable, Multiworld Agent) architecture.

> **Portfolio Project**: This implementation demonstrates understanding of multimodal AI, behavioral cloning, transformer architectures, and game AI for game industry positions.

## 📋 Overview

This project implements a simplified version of SIMA that can follow natural language instructions in Minecraft:
- **"go forward"** → Agent moves forward
- **"mine the block"** → Agent mines blocks
- **"turn left"** → Agent rotates camera left
- **"jump"** → Agent jumps

### Key Features

- ✅ **Vision Encoder**: ResNet-18 backbone for processing Minecraft frames
- ✅ **Text Encoder**: DistilBERT for understanding natural language instructions
- ✅ **Multimodal Fusion**: Cross-attention mechanism to combine vision and language
- ✅ **Transformer-XL Memory**: Temporal memory for sequential reasoning
- ✅ **Policy Network**: Generates sequences of keyboard/mouse actions
- ✅ **Behavioral Cloning**: Learns from human demonstrations
- ✅ **Classifier-Free Guidance**: Strengthens instruction following

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐
│  Screen Image   │     │ Text Instruction│
│   (160x256)     │     │  "mine the tree"│
└────────┬────────┘     └────────┬────────┘
         │                       │
         ▼                       ▼
┌─────────────────┐     ┌─────────────────┐
│  Vision Encoder │     │  Text Encoder   │
│  (ResNet-18)    │     │  (DistilBERT)   │
└────────┬────────┘     └────────┬────────┘
         │                       │
         └───────────┬───────────┘
                     ▼
         ┌─────────────────────┐
         │  Multimodal Fusion  │
         │  + Transformer-XL   │
         │    (Memory)         │
         └──────────┬──────────┘
                    ▼
         ┌─────────────────────┐
         │   Policy Network    │
         │  (Action Decoder)   │
         └──────────┬──────────┘
                    ▼
         ┌─────────────────────┐
         │  Action Sequence    │
         │  (8 actions)        │
         └─────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/minecraft-sima.git
cd minecraft-sima

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install MineRL (requires Java 8)
pip install minerl
```

### Data Collection

Collect human demonstrations for training:

```bash
python scripts/collect_demos.py --num-episodes 50
```

This will:
1. Launch Minecraft with MineRL
2. Record gameplay and instructions
3. Save demonstrations to `data/demonstrations/`

### Training

Train the SIMA agent:

```bash
python scripts/train.py
```

Monitor training with Weights & Biases:
```bash
wandb login
python scripts/train.py
```

### Evaluation

Evaluate a trained model:

```bash
python scripts/evaluate.py --checkpoint checkpoints/best.pt
```

### Interactive Demo

Try the agent interactively:

```python
from src.models.sima_agent import SIMAAgent
from src.env.minecraft_env import MinecraftEnv

# Load trained agent
agent = SIMAAgent.load("checkpoints/best.pt")

# Create environment
env = MinecraftEnv()
obs = env.reset("mine the tree")

# Get action
memory = agent.init_memory()
for step in range(100):
    actions, memory = agent.get_action(obs, "mine the tree", memory)
    obs, reward, done, _, info = env.step(actions[0, 0].item())

    if done:
        break
```

## 📊 Training Details

### Dataset

- **Training samples**: 50-100 demonstration episodes
- **Episode length**: 10-30 seconds (~200-600 frames)
- **Instruction categories**:
  - Navigation (forward, back, left, right, camera control)
  - Object interaction (mine, place, use)
  - Resource gathering (chop tree, mine stone)

### Model Configuration

```yaml
model:
  embed_dim: 256
  vision_backbone: "resnet18"
  text_model: "distilbert-base-uncased"
  memory_num_layers: 2
  memory_len: 64
  action_seq_len: 8
  num_actions: 12

training:
  learning_rate: 1e-4
  batch_size: 32
  max_epochs: 100
  warmup_steps: 1000
```

### Training Pipeline

1. **Behavioral Cloning**: Primary loss on action prediction
2. **Goal Achievement**: Auxiliary loss predicting task success
3. **CFG Training**: Random text dropout (10%) for classifier-free guidance
4. **Optimization**: AdamW with cosine LR schedule + warmup

## 📈 Results

Expected performance after training:

| Category | Target Success Rate |
|----------|---------------------|
| Navigation | 60%+ |
| Mining | 40%+ |
| Object Use | 30%+ |

## 🛠️ Project Structure

```
minecraft-sima/
├── src/
│   ├── env/
│   │   └── minecraft_env.py       # MineRL environment wrapper
│   ├── data/
│   │   ├── collector.py           # Demonstration collection
│   │   └── dataset.py             # PyTorch Dataset
│   ├── models/
│   │   ├── vision_encoder.py      # ResNet-18 vision encoder
│   │   ├── text_encoder.py        # DistilBERT text encoder
│   │   ├── fusion.py              # Multimodal fusion
│   │   ├── memory.py              # Transformer-XL memory
│   │   ├── policy.py              # Action decoder
│   │   └── sima_agent.py          # Complete agent
│   └── training/
│       ├── trainer.py             # Training loop
│       └── losses.py              # Loss functions
├── scripts/
│   ├── train.py                   # Training script
│   └── evaluate.py                # Evaluation script
├── configs/
│   └── default.yaml               # Default configuration
├── notebooks/
│   └── 01_quick_start.ipynb       # Interactive demo
└── tests/
    └── test_models.py             # Unit tests
```

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v
```

## 📚 Key Components Explained

### Vision Encoder

Processes stacked frames using a pretrained ResNet-18:
- Input: (B, T, C, H, W) - Batch of frame stacks
- Output: (B, T, embed_dim) - Visual embeddings

### Text Encoder

Encodes instructions with DistilBERT:
- Input: List of instruction strings
- Output: (B, embed_dim) - Instruction embeddings

### Transformer-XL Memory

Maintains temporal context with memory cache:
- Attends to past 64 frames
- Relative positional encoding
- Enables long-term dependencies

### Classifier-Free Guidance

Strengthens text conditioning at inference:
```
π_CFG = π(image, ·) + λ(π(image, language) - π(image, ·))
```

## 🎓 Learning Resources

Based on the SIMA paper:
- [Original Paper (arXiv:2404.10179)](https://arxiv.org/abs/2404.10179)
- [DeepMind Blog Post](https://deepmind.google/blog/sima-generalist-ai-agent-for-3d-virtual-environments/)

Additional resources:
- [MineRL Documentation](https://minerl.io/docs/)
- [Transformer-XL Paper](https://arxiv.org/abs/1901.02860)
- [Classifier-Free Guidance](https://arxiv.org/abs/2207.12598)

## 🤝 Contributing

This is a portfolio project, but feedback and suggestions are welcome!

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 Citation

If you use this code, please cite:

```bibtex
@misc{minecraft-sima-2024,
  author = {Your Name},
  title = {SIMA-Inspired Minecraft Agent},
  year = {2024},
  howpublished = {\url{https://github.com/yourusername/minecraft-sima}},
  note = {Based on Google DeepMind's SIMA architecture}
}
```

Original SIMA paper:
```bibtex
@article{sima2024,
  title={Scaling Instructable Agents Across Many Simulated Worlds},
  author={SIMA Team and others},
  journal={arXiv preprint arXiv:2404.10179},
  year={2024}
}
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Google DeepMind for the original SIMA architecture
- MineRL team for the Minecraft environment
- HuggingFace for transformers library

---

**Built with ❤️ for game industry portfolio**

For questions or opportunities: [your.email@example.com](mailto:your.email@example.com)
