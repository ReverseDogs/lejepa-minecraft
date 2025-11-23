import argparse
import logging
import os
import sys
import time
from pathlib import Path

# Add project root to sys.path to allow running script directly
project_root = str(Path(__file__).resolve().parent.parent.parent)
if project_root not in sys.path:
    sys.path.append(project_root)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.data.actions import ActionQuantizer
from src.data.minerl_dataset import MineRLDataset
from src.models.components import Encoder, Predictor
from src.models.loss import lejepa_loss
from src.models.probe import InverseDynamicsProbe
from src.training.utils import setup_logger, save_checkpoint, load_checkpoint

def train(args):
    logger = setup_logger(args.log_dir)
    # Device selection logic
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        # MPS has stride/view issues with this specific architecture/loss.
        # Fallback to CPU for local verification stability.
        logger.warning("MPS detected but disabled due to known stride issues. Using CPU.")
        device = torch.device("cpu")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")
    
    # 1. Data Setup
    logger.info("Initializing Data Pipeline...")
    dataset = MineRLDataset(data_dir=args.data_dir, mode='train')
    dataloader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers)
    
    # Get vocab size from dataset's quantizer
    action_vocab_size = dataset.quantizer.vocab_size
    
    # 2. Model Setup
    logger.info("Initializing Models...")
    encoder = Encoder(backbone_name=args.backbone, embedding_dim=args.embedding_dim).to(device)
    
    # Action embedding layer (part of predictor logic, but useful to have separate)
    # We embed the discrete action token into a vector
    action_embedding = torch.nn.Embedding(action_vocab_size, args.embedding_dim).to(device)
    
    predictor = Predictor(
        input_dim=args.embedding_dim, 
        action_dim=args.embedding_dim, # We pass the embedded action
        output_dim=args.embedding_dim
    ).to(device)
    
    # Probe for evaluation
    probe = InverseDynamicsProbe(args.embedding_dim, action_vocab_size).to(device)
    
    # Optimizers
    # We train Encoder and Predictor end-to-end
    optimizer = optim.AdamW(
        list(encoder.parameters()) + list(predictor.parameters()) + list(action_embedding.parameters()),
        lr=args.lr, weight_decay=args.wd
    )
    
    # Probe optimizer (trained separately/concurrently but doesn't affect encoder)
    probe_optimizer = optim.AdamW(probe.parameters(), lr=1e-3)
    probe_criterion = torch.nn.CrossEntropyLoss()
    
    # 3. Training Loop
    logger.info("Starting Training...")
    global_step = 0
    
    for epoch in range(args.epochs):
        encoder.train()
        predictor.train()
        probe.train()
        
        for batch_idx, (state, action_token, next_state) in enumerate(dataloader):
            state = state.to(device)           # (B, C, H, W)
            action_token = action_token.to(device).squeeze(1) # (B,)
            next_state = next_state.to(device) # (B, C, H, W)
            
            # --- LeJEPA Step ---
            optimizer.zero_grad()
            
            # 1. Encode current state
            z_t = encoder(state).contiguous() # (B, K)
            
            # 2. Embed action
            a_emb = action_embedding(action_token).contiguous() # (B, K)
            
            # 3. Predict next state
            z_next_pred = predictor(z_t, a_emb).contiguous() # (B, K)
            
            # 4. Encode actual next state (Target)
            z_next_target = encoder(next_state).contiguous() # (B, K)
            
            # 5. Compute LeJEPA Loss
            # Adaptation: 
            # Prediction Loss: || z_next_pred - z_next_target ||^2
            # SIGReg: Applied to z_t and z_next_target to keep them on manifold
            
            pred_loss = (z_next_pred - z_next_target).pow(2).sum(dim=1).mean()
            
            # SIGReg on both current and next embeddings
            # We treat them as a batch of 2*B embeddings for SIGReg efficiency?
            # Or separate? Let's do separate or combined.
            # Tech specs say: SIGReg on "all views". Here z_t and z_next are "views" of the trajectory.
            
            # Let's use the lejepa_loss function structure if possible, but we have a specific predictor here.
            # The standard LeJEPA loss assumes we want z_v' to be close to mean(z_global).
            # Here we have a directed prediction: z_t + a -> z_{t+1}.
            # So we manually construct the loss components as per Plan Phase 1 Step 3.
            
            from src.models.sigreg import SIGReg
            sigreg_t = SIGReg(z_t, global_step)
            sigreg_next = SIGReg(z_next_target, global_step)
            sigreg_loss = (sigreg_t + sigreg_next) / 2.0
            # sigreg_loss = torch.tensor(0.0, device=device, requires_grad=True)
            
            total_loss = (1.0 - args.lambd) * pred_loss + args.lambd * sigreg_loss
            
            total_loss.backward()
            optimizer.step()
            
            # --- Probe Step ---
            # Train probe to predict action from (z_t, z_next_target)
            # Detach embeddings so probe doesn't affect encoder
            probe_optimizer.zero_grad()
            probe_logits = probe(z_t.detach(), z_next_target.detach())
            probe_loss = probe_criterion(probe_logits, action_token)
            probe_loss.backward()
            probe_optimizer.step()
            
            # Calculate Probe Accuracy
            preds = torch.argmax(probe_logits, dim=1)
            acc = (preds == action_token).float().mean().item()
            
            # --- Verification Mode Logic ---
            if args.verify_mode:
                # Collect norms of z_t
                norms = z_t.norm(p=2, dim=1).detach().cpu().numpy()
                
                if batch_idx % 10 == 0:
                    from src.training.visualize import plot_embedding_norms
                    plot_embedding_norms(norms, args.log_dir, global_step)
            
            global_step += 1
            
            if batch_idx % args.log_freq == 0:
                logger.info(
                    f"Epoch {epoch} | Step {global_step} | "
                    f"Loss: {total_loss.item():.4f} (Pred: {pred_loss.item():.4f}, SIGReg: {sigreg_loss.item():.4f}) | "
                    f"Probe Acc: {acc:.2%}"
                )
                
            if args.dry_run and batch_idx >= 5:
                logger.info("Dry run complete.")
                return

        # Save checkpoint
        save_checkpoint({
            'epoch': epoch,
            'global_step': global_step,
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, os.path.join(args.log_dir, f'checkpoint_epoch_{epoch}.pth'))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--log_dir', type=str, default='logs/experiment_1')
    parser.add_argument('--backbone', type=str, default='vit_b_16')
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--wd', type=float, default=1e-2)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lambd', type=float, default=0.5)
    parser.add_argument('--log_freq', type=int, default=10)
    parser.add_argument('--dry_run', action='store_true', help="Run for a few batches only")
    parser.add_argument('--num_workers', type=int, default=0, help="Number of dataloader workers (0 for Mac/Debug, 4 for Colab)")
    parser.add_argument('--verify_mode', action='store_true', help="Run verification on tiny dataset and plot embedding norms")
    
    args = parser.parse_args()
    train(args)
