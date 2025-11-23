import torch
import torch.nn as nn

class InverseDynamicsProbe(nn.Module):
    """
    A probe to evaluate if the latent space captures action-relevant information.
    Input: Concatenation of z_t and z_{t+1}
    Output: Predicted action token logits
    """
    def __init__(self, embedding_dim, action_vocab_size, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_vocab_size)
        )
        
    def forward(self, z_t, z_next):
        # Concatenate embeddings along the feature dimension
        x = torch.cat([z_t, z_next], dim=-1)
        return self.net(x)
