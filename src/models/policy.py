"""
Policy Network

Generates keyboard and mouse actions from the state representation.
Based on SIMA's approach of outputting sequences of actions.
"""

from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PolicyNetwork(nn.Module):
    """
    Policy network that predicts action sequences from state representation.

    Takes the fused vision-language-memory state and outputs a sequence
    of discrete actions (like SIMA's 8-action sequences).

    Architecture:
        Input: State representation (B, D) or (B, T, D)
        Hidden MLP layers
        Action head for each timestep
        Output: Action logits (B, seq_len, num_actions)

    Supports both autoregressive and parallel action generation.
    """

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dims: Tuple[int, ...] = (512, 256),
        num_actions: int = 12,
        action_seq_len: int = 8,
        dropout: float = 0.1,
        autoregressive: bool = False,
    ):
        """
        Initialize the policy network.

        Args:
            state_dim: Input state dimension
            hidden_dims: Hidden layer dimensions
            num_actions: Number of discrete actions
            action_seq_len: Length of action sequence to predict
            dropout: Dropout probability
            autoregressive: Whether to use autoregressive generation
        """
        super().__init__()
        self.state_dim = state_dim
        self.num_actions = num_actions
        self.action_seq_len = action_seq_len
        self.autoregressive = autoregressive

        # State encoder MLP
        layers = []
        in_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim

        self.state_encoder = nn.Sequential(*layers)

        if autoregressive:
            # Autoregressive: use action embeddings and transformer
            self.action_embed = nn.Embedding(num_actions + 1, hidden_dims[-1])  # +1 for start token
            self.action_decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(
                    d_model=hidden_dims[-1],
                    nhead=4,
                    dim_feedforward=hidden_dims[-1] * 2,
                    dropout=dropout,
                    batch_first=True,
                ),
                num_layers=2,
            )
            self.action_head = nn.Linear(hidden_dims[-1], num_actions)
        else:
            # Parallel: predict all actions at once
            self.action_heads = nn.ModuleList([
                nn.Linear(hidden_dims[-1], num_actions)
                for _ in range(action_seq_len)
            ])

        # Goal prediction head (auxiliary objective)
        self.goal_head = nn.Sequential(
            nn.Linear(hidden_dims[-1], hidden_dims[-1] // 2),
            nn.GELU(),
            nn.Linear(hidden_dims[-1] // 2, 1),
        )

    def forward(
        self,
        state: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            state: State representation (B, D) or (B, T, D)
            actions: Previous actions for autoregressive (B, seq_len) - teacher forcing

        Returns:
            action_logits: (B, action_seq_len, num_actions)
            goal_logits: (B, 1)
        """
        # Handle sequence input by taking last state
        if state.dim() == 3:
            state = state[:, -1, :]  # (B, D)

        B = state.shape[0]

        # Encode state
        hidden = self.state_encoder(state)  # (B, hidden_dim)

        # Goal prediction
        goal_logits = self.goal_head(hidden)  # (B, 1)

        if self.autoregressive:
            action_logits = self._autoregressive_forward(hidden, actions)
        else:
            action_logits = self._parallel_forward(hidden)

        return action_logits, goal_logits

    def _parallel_forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Predict all actions in parallel."""
        B = hidden.shape[0]

        # Apply each action head
        action_logits = []
        for head in self.action_heads:
            logits = head(hidden)  # (B, num_actions)
            action_logits.append(logits)

        # Stack: (B, seq_len, num_actions)
        action_logits = torch.stack(action_logits, dim=1)

        return action_logits

    def _autoregressive_forward(
        self,
        hidden: torch.Tensor,
        actions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressive action generation."""
        B = hidden.shape[0]
        device = hidden.device

        if actions is not None:
            # Teacher forcing during training
            # Prepend start token (use num_actions as start token index)
            start_token = torch.full((B, 1), self.num_actions, device=device, dtype=torch.long)
            action_input = torch.cat([start_token, actions[:, :-1]], dim=1)

            # Embed actions
            action_embed = self.action_embed(action_input)  # (B, seq_len, hidden)

            # Decode
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(
                self.action_seq_len, device=device
            )
            memory = hidden.unsqueeze(1)  # (B, 1, hidden)

            output = self.action_decoder(
                action_embed,
                memory,
                tgt_mask=tgt_mask,
            )

            # Project to action logits
            action_logits = self.action_head(output)  # (B, seq_len, num_actions)
        else:
            # Autoregressive inference
            action_logits = []
            current_action = torch.full((B,), self.num_actions, device=device, dtype=torch.long)

            for _ in range(self.action_seq_len):
                action_embed = self.action_embed(current_action).unsqueeze(1)
                memory = hidden.unsqueeze(1)

                output = self.action_decoder(action_embed, memory)
                logits = self.action_head(output[:, -1, :])

                action_logits.append(logits)
                current_action = logits.argmax(dim=-1)

            action_logits = torch.stack(action_logits, dim=1)

        return action_logits

    def get_action(
        self,
        state: torch.Tensor,
        temperature: float = 1.0,
        sample: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get actions for inference.

        Args:
            state: State representation (B, D) or (B, T, D)
            temperature: Sampling temperature
            sample: Whether to sample or take argmax

        Returns:
            actions: Discrete action indices (B, seq_len)
            action_probs: Action probabilities (B, seq_len, num_actions)
        """
        with torch.no_grad():
            action_logits, _ = self.forward(state)

            # Apply temperature
            action_logits = action_logits / temperature

            # Get probabilities
            action_probs = F.softmax(action_logits, dim=-1)

            if sample:
                # Sample from distribution
                actions = torch.multinomial(
                    action_probs.view(-1, self.num_actions),
                    num_samples=1,
                ).view(action_logits.shape[0], -1)
            else:
                # Greedy
                actions = action_logits.argmax(dim=-1)

        return actions, action_probs


class ValueNetwork(nn.Module):
    """
    Value network for estimating state values (optional, for RL fine-tuning).
    """

    def __init__(
        self,
        state_dim: int = 256,
        hidden_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """Estimate state value."""
        if state.dim() == 3:
            state = state[:, -1, :]
        return self.network(state)
