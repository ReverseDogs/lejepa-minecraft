import torch
import torch.optim as optim
from src.models.components import ToyEncoder
from src.models.loss import lejepa_loss
import matplotlib.pyplot as plt
import os

def verify_sigreg():
    print("Starting SIGReg Verification on Toy Problem...")
    
    # Hyperparameters
    input_dim = 100
    embedding_dim = 64
    batch_size = 128
    iterations = 500
    lambd = 0.5 # Trade-off
    
    # 1. Setup Model and Optimizer
    encoder = ToyEncoder(input_dim, embedding_dim)
    optimizer = optim.AdamW(encoder.parameters(), lr=1e-3)
    
    # 2. Synthetic Data Loop
    # We simulate "views" by taking a random vector and adding noise
    
    losses = []
    std_devs = []
    
    for i in range(iterations):
        optimizer.zero_grad()
        
        # Generate random data (simulating a batch of images)
        # Latent structure: 10 clusters
        # But for simplicity, just random gaussian data
        data = torch.randn(batch_size, input_dim)
        
        # Create views
        # Global views (V_g=2)
        v1 = data + 0.1 * torch.randn_like(data)
        v2 = data + 0.1 * torch.randn_like(data)
        
        # Local views (V_l=0 for this simple test, or just treat v1, v2 as all views)
        # The loss expects global_views and all_views
        global_views = [v1, v2]
        all_views = [v1, v2]
        
        # Compute Loss
        # We pass the encoder instance to lejepa_loss
        loss, loss_dict = lejepa_loss(encoder, global_views, all_views, lambd, batch_size, embedding_dim, global_step=i)
        
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        # Check for collapse
        with torch.no_grad():
            emb = encoder(v1)
            # Calculate standard deviation per dimension, averaged
            std = emb.std(dim=0).mean().item()
            std_devs.append(std)
            
        if i % 50 == 0:
            print(f"Iter {i}: Loss={loss.item():.4f}, Pred={loss_dict['pred_loss']:.4f}, SIGReg={loss_dict['sigreg_loss']:.4f}, StdDev={std:.4f}")

    print("Verification Complete.")
    print(f"Final StdDev: {std_devs[-1]:.4f}")
    
    if std_devs[-1] < 0.1:
        print("FAILURE: Embeddings have collapsed (StdDev < 0.1).")
    else:
        print("SUCCESS: Embeddings have maintained variance (StdDev >= 0.1).")

if __name__ == "__main__":
    verify_sigreg()
