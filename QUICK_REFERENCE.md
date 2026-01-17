# SIMA Agent - Quick Reference Guide

## 🚀 Quick Start Commands

```bash
# Installation
pip install -r requirements.txt

# Verify installation
python scripts/verify_installation.py

# Collect demonstrations (optional)
python scripts/collect_demos.py --num-episodes 50

# Train model
python scripts/train.py

# Evaluate trained model
python scripts/evaluate.py --checkpoint checkpoints/best.pt

# Run tests
pytest tests/ -v
```

---

## 💻 Code Snippets

### Load and Use Trained Agent

```python
from src.models.sima_agent import SIMAAgent
import torch

# Load trained model
agent = SIMAAgent.load("checkpoints/best.pt", device="cuda")
agent.eval()

# Create dummy input (replace with actual Minecraft frames)
frames = torch.randn(1, 4, 3, 160, 256)  # (B, T, C, H, W)
instruction = "mine the tree"

# Get action
with torch.no_grad():
    actions, memory = agent.get_action(
        frames,
        instruction,
        guidance_scale=1.5,  # CFG strength
        temperature=1.0,     # Sampling temperature
        sample=True          # Sample vs. greedy
    )

print(f"Actions: {actions[0].tolist()}")
```

### Create Custom Agent

```python
from src.models.sima_agent import SIMAAgent, SIMAConfig

# Custom configuration
config = SIMAConfig(
    embed_dim=256,
    num_actions=12,
    action_seq_len=8,
    memory_len=64,
    vision_pretrained=True,
    freeze_text=True,
)

agent = SIMAAgent(config)
```

### Training Loop

```python
from src.training.trainer import SIMATrainer
from torch.utils.data import DataLoader

trainer = SIMATrainer(
    model=agent,
    train_loader=train_loader,
    val_loader=val_loader,
    learning_rate=1e-4,
    max_epochs=100,
    device="cuda",
)

# Train
trainer.train()
```

### Evaluation

```python
from src.models.sima_agent import SIMAAgent
from src.env.minecraft_env import MinecraftEnv

agent = SIMAAgent.load("checkpoints/best.pt")
env = MinecraftEnv()

obs = env.reset("go forward")
memory = agent.init_memory()

for step in range(100):
    actions, memory = agent.get_action(obs, "go forward", memory)
    obs, reward, done, _, _ = env.step(actions[0, 0].item())
    if done:
        break
```

---

## 📁 File Locations

```
Key Components:
├── src/models/sima_agent.py          # Main agent
├── src/models/vision_encoder.py      # Vision processing
├── src/models/text_encoder.py        # Language processing
├── src/models/memory.py              # Transformer-XL
├── src/training/trainer.py           # Training loop
└── scripts/train.py                  # Training script

Configuration:
└── configs/default.yaml              # Default config

Documentation:
├── README.md                         # Usage guide
├── IMPLEMENTATION.md                 # Technical details
├── PROJECT_SUMMARY.md                # Completion summary
└── QUICK_REFERENCE.md                # This file
```

---

## ⚙️ Configuration Options

### Model Config ([src/models/sima_agent.py](src/models/sima_agent.py))

```python
@dataclass
class SIMAConfig:
    embed_dim: int = 256                    # Embedding dimension
    vision_backbone: str = "resnet18"       # Vision encoder
    vision_pretrained: bool = True          # Use pretrained weights
    freeze_vision: bool = False             # Freeze vision encoder
    text_model: str = "distilbert-..."      # Text encoder
    freeze_text: bool = True                # Freeze text encoder
    fusion_num_heads: int = 4               # Fusion attention heads
    memory_num_layers: int = 2              # Memory layers
    memory_len: int = 64                    # Memory cache size
    num_actions: int = 12                   # Action space size
    action_seq_len: int = 8                 # Actions per forward pass
    cfg_dropout_prob: float = 0.1           # CFG training dropout
```

### Training Config ([configs/default.yaml](configs/default.yaml))

```yaml
training:
  learning_rate: 1e-4
  weight_decay: 1e-5
  batch_size: 32
  max_epochs: 100
  warmup_steps: 1000
  gradient_clip_val: 1.0
  aux_loss_weight: 0.1
  cfg_dropout_prob: 0.1
```

---

## 🎮 Action Space Reference

```python
from src.env.minecraft_env import ActionSpace

# Available actions (0-11)
FORWARD = 0      # Move forward
BACK = 1         # Move backward
LEFT = 2         # Strafe left
RIGHT = 3        # Strafe right
JUMP = 4         # Jump
ATTACK = 5       # Attack/mine
USE = 6          # Use/place
CAMERA_LEFT = 7  # Look left
CAMERA_RIGHT = 8 # Look right
CAMERA_UP = 9    # Look up
CAMERA_DOWN = 10 # Look down
NO_OP = 11       # No operation

# Convert action to string
action_name = ActionSpace.to_string(action_id)

# Total actions
num_actions = ActionSpace.num_actions()  # Returns 12
```

---

## 📊 Model I/O Shapes

### Agent Forward Pass

```python
# Input
frames: Tensor         # (B, T, C, H, W) = (2, 4, 3, 160, 256)
instructions: List[str] # ["go forward", "mine block"]

# Output dict
{
    'action_logits': Tensor,  # (B, 8, 12) - 8 actions, 12 classes
    'goal_logits': Tensor,    # (B, 1) - goal achieved probability
    'memory': List[Tensor],   # Memory states per layer
    'state': Tensor,          # (B, 256) - final state embedding
}
```

### Component Shapes

```python
# Vision Encoder
frames (B, T, C, H, W) → embeddings (B, T, 256)

# Text Encoder
instructions [List[str]] → embeddings (B, 256)

# Fusion
vision (B, T, 256) + text (B, 256) → fused (B, T, 256)

# Memory
x (B, T, 256) + memory → output (B, T, 256) + new_memory

# Policy
state (B, 256) → actions (B, 8, 12) + goal (B, 1)
```

---

## 🔧 Common Tasks

### Change Action Sequence Length

```python
config = SIMAConfig(action_seq_len=16)  # Default is 8
agent = SIMAAgent(config)
```

### Adjust Memory Length

```python
config = SIMAConfig(memory_len=128)  # Default is 64
agent = SIMAAgent(config)
```

### Use Different Vision Encoder

```python
config = SIMAConfig(vision_backbone="resnet34")
agent = SIMAAgent(config)
```

### Disable CFG

```python
# At inference
actions, memory = agent.get_action(
    frames, instruction,
    guidance_scale=1.0  # No CFG (default is 1.5)
)
```

### Resume Training

```bash
python scripts/train.py --resume checkpoints/latest.pt
```

---

## 🐛 Troubleshooting

### Out of Memory

```python
# Reduce batch size
# In configs/default.yaml
data:
  batch_size: 16  # Instead of 32

# Or use gradient accumulation
# In trainer.py (modify as needed)
accumulation_steps = 2
```

### Slow Training

```python
# Use smaller model
config = SIMAConfig(
    embed_dim=128,        # Instead of 256
    memory_len=32,        # Instead of 64
    freeze_text=True,     # Freeze text encoder
)

# Enable mixed precision (already enabled in trainer)
# Uses torch.amp.autocast automatically
```

### MineRL Installation Issues

```bash
# Install Java 8 (required for MineRL)
# On Windows: Download from Oracle
# On Ubuntu: sudo apt install openjdk-8-jdk

# Then install MineRL
pip install minerl
```

---

## 📈 Monitoring Training

### Weights & Biases

```bash
# Login to W&B
wandb login

# Training automatically logs to W&B
python scripts/train.py

# View at: https://wandb.ai/your-username/minecraft-sima
```

### Metrics to Watch

- **train_loss**: Should decrease steadily
- **train_accuracy**: Action prediction accuracy (target: >50%)
- **val_loss**: Validation loss (watch for overfitting)
- **val_accuracy**: Validation accuracy

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_models.py::TestSIMAAgent -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

---

## 📝 Logging

### Enable Debug Logging

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Disable W&B

```bash
python scripts/train.py --no-wandb
```

---

## 🔗 Useful Links

- **SIMA Paper**: https://arxiv.org/abs/2404.10179
- **MineRL Docs**: https://minerl.io/docs/
- **PyTorch Docs**: https://pytorch.org/docs/
- **Transformers**: https://huggingface.co/docs/transformers/

---

## 💡 Tips

1. **Start Small**: Train on a small dataset first to verify everything works
2. **Monitor Memory**: Use `nvidia-smi` to watch GPU memory usage
3. **Save Checkpoints**: Training can be interrupted - checkpoints are auto-saved
4. **Experiment**: Try different guidance scales, temperatures, and architectures
5. **Visualize**: Use the notebook to understand model behavior

---

**For detailed technical information, see [IMPLEMENTATION.md](IMPLEMENTATION.md)**

**For full usage guide, see [README.md](README.md)**
