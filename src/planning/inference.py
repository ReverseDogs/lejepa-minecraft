import torch
import torch.nn as nn
import argparse
import os
import sys
from pathlib import Path

# Add project root to sys.path to allow running script directly
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.models.components import Encoder, Predictor
from src.data.minerl_dataset import MineRLDataset
from src.planning.planner import LatentPlanner
from torch.utils.data import DataLoader
from tqdm import tqdm

def run_inference(args):
    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("cpu") # Force CPU for now on Mac
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # 1. Load Data
    print("Loading Dataset...")
    dataset = MineRLDataset(data_dir=args.data_dir, mode='test' if args.data_dir else 'train')
    dataloader = DataLoader(dataset, batch_size=1, num_workers=0) # Batch size 1 for sequential inference
    
    # 2. Load Models
    print("Loading Models...")
    # Hyperparams should match training (TODO: Load from config)
    embedding_dim = 256
    action_dim = 64
    
    encoder = Encoder(embedding_dim=embedding_dim).to(device)
    predictor = Predictor(input_dim=embedding_dim, action_dim=action_dim).to(device)
    action_embedding = nn.Embedding(dataset.quantizer.vocab_size, action_dim).to(device)
    
    if args.checkpoint_path and os.path.exists(args.checkpoint_path):
        print(f"Loading checkpoint from {args.checkpoint_path}")
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        encoder.load_state_dict(checkpoint['encoder_state_dict'])
        predictor.load_state_dict(checkpoint['predictor_state_dict'])
        action_embedding.load_state_dict(checkpoint['action_embedding_state_dict'])
    else:
        print("WARNING: No checkpoint found. Using random weights.")

    # 3. Initialize Planner
    planner = LatentPlanner(encoder, predictor, dataset.quantizer, device=device)
    
    # 4. Evaluation Loop
    total_samples = 0
    correct_top1 = 0
    
    print("Starting Inference...")
    # We iterate through the dataset. 
    # For each step (s_t, a_t, s_{t+1}), we pretend we want to reach s_{t+1}.
    # We ask the planner: "Which action gets me closest to s_{t+1}?"
    # We compare the planner's choice to a_t.
    
    for i, (state, action_token, next_state) in tqdm(enumerate(dataloader)):
        state = state.to(device)
        next_state = next_state.to(device)
        action_token = action_token.to(device)
        
        # Encode current and goal state
        with torch.no_grad():
            z_t = encoder(state).contiguous()
            z_next_target = encoder(next_state).contiguous()
            
        # Plan
        # We use z_next_target as the "goal" for this single-step evaluation
        predicted_action_token = planner.plan_with_embeddings(
            z_t, z_next_target, action_embedding, num_samples=args.num_samples
        )
        
        # Evaluate
        if predicted_action_token.item() == action_token.item():
            correct_top1 += 1
            
        total_samples += 1
        
        if args.dry_run and i >= 10:
            break
            
    accuracy = correct_top1 / total_samples
    print(f"Inference Complete.")
    print(f"Top-1 Accuracy: {accuracy:.2%}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--checkpoint_path', type=str, default=None)
    parser.add_argument('--num_samples', type=int, default=34, help="Number of actions to sample (max 34)")
    parser.add_argument('--dry_run', action='store_true')
    
    args = parser.parse_args()
    run_inference(args)
