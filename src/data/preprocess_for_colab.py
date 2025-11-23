import argparse
import torch
import os
import sys
from pathlib import Path

# Add project root to sys.path to allow running script directly
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

from src.data.minerl_dataset import MineRLDataset
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.transforms import unnormalize

def preprocess_dataset(args):
    """
    Iterates through MineRLDataset and saves processed batches to disk.
    """
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Initializing dataset from {args.data_dir}...")
    dataset = MineRLDataset(data_dir=args.data_dir, mode='train')
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    
    print(f"Starting preprocessing. Output: {output_dir}")
    
    chunk_size = args.chunk_size
    current_chunk = []
    chunk_idx = 0
    
    for i, batch in tqdm(enumerate(dataloader)):
        # batch is (state, action, next_state)
        state, action, next_state = batch
        
        # Un-normalize and convert to uint8 to save space (4x reduction)
        # state: (B, 3, H, W) float32 normalized
        state = unnormalize(state)
        state = (state * 255).clamp(0, 255).to(torch.uint8)
        
        next_state = unnormalize(next_state)
        next_state = (next_state * 255).clamp(0, 255).to(torch.uint8)
        
        # Re-pack batch
        batch = (state, action, next_state)
        
        current_chunk.append(batch)
        
        if len(current_chunk) >= chunk_size:
            save_chunk(current_chunk, output_dir, chunk_idx)
            current_chunk = []
            chunk_idx += 1
            
        if args.dry_run and i >= 10:
            print("Dry run complete.")
            break
            
        if args.max_batches and i >= args.max_batches:
            print(f"Reached max batches ({args.max_batches}). Stopping.")
            break
            
    # Save remaining
    if current_chunk:
        save_chunk(current_chunk, output_dir, chunk_idx)
        
    print("Preprocessing complete.")

def save_chunk(chunk_list, output_dir, idx):
    """
    Concatenates a list of batches and saves to .pt file.
    """
    # chunk_list is list of (state, action, next_state) tuples
    # We want to stack them
    states = torch.cat([b[0] for b in chunk_list], dim=0)
    actions = torch.cat([b[1] for b in chunk_list], dim=0)
    next_states = torch.cat([b[2] for b in chunk_list], dim=0)
    
    data = {
        'state': states,
        'action': actions,
        'next_state': next_states
    }
    
    save_path = output_dir / f"chunk_{idx:04d}.pt"
    torch.save(data, save_path)
    # print(f"Saved {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='processed_data')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--chunk_size', type=int, default=10, help="Number of batches per file")
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--dry_run', action='store_true')
    parser.add_argument('--max_batches', type=int, default=50, help="Maximum number of batches to process (default 50)")
    
    args = parser.parse_args()
    preprocess_dataset(args)
