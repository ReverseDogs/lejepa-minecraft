import matplotlib.pyplot as plt
import torch
import os
import numpy as np

def plot_embedding_norms(norms, log_dir, step):
    """
    Plots a histogram of embedding norms.
    
    Args:
        norms: List or tensor of embedding norms.
        log_dir: Directory to save the plot.
        step: Current training step.
    """
    plt.figure(figsize=(10, 6))
    plt.hist(norms, bins=50, alpha=0.7, color='blue', edgecolor='black')
    plt.title(f"Embedding Norm Distribution (Step {step})")
    plt.xlabel("Norm (L2)")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    
    save_path = os.path.join(log_dir, f"embedding_norms_step_{step}.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved embedding norm plot to {save_path}")
