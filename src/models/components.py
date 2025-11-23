import torch
import torch.nn as nn
import torchvision.models as models

class Encoder(nn.Module):
    def __init__(self, backbone_name="vit_b_16", embedding_dim=256, pretrained=False):
        super().__init__()
        if backbone_name == "vit_b_16":
            # Use torchvision's ViT-Base
            weights = 'DEFAULT' if pretrained else None
            self.backbone = models.vit_b_16(weights=weights)
            # Replace the head
            self.backbone.heads = nn.Linear(self.backbone.hidden_dim, embedding_dim)
        elif backbone_name == "resnet18":
             # Fallback/Alternative
            weights = 'DEFAULT' if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            self.backbone.fc = nn.Linear(self.backbone.fc.in_features, embedding_dim)
        else:
            raise ValueError(f"Unknown backbone: {backbone_name}")
            
    def forward(self, x):
        return self.backbone(x).contiguous()

class Predictor(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=512, output_dim=256, num_layers=3):
        super().__init__()
        # Input is concatenation of state embedding and action embedding
        # But here we assume the input to forward is already concatenated or handled
        # The plan says: Input: Concatenation of z_t and Action Embedding Emb(a_t).
        
        layers = []
        in_dim = input_dim + action_dim
        
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.LayerNorm(hidden_dim))
            in_dim = hidden_dim
            
        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)
        
    def forward(self, z, a_emb):
        x = torch.cat([z, a_emb], dim=-1)
        return self.net(x)

class ToyEncoder(nn.Module):
    """
    Simple MLP Encoder for Toy Problem verification (e.g. on random vectors or flattened MNIST)
    """
    def __init__(self, input_dim, output_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
        
    def forward(self, x):
        return self.net(x)
