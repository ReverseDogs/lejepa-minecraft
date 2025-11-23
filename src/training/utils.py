import torch
import os
import logging

def setup_logger(log_dir):
    """
    Sets up a simple logger to write to console and file.
    """
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'train.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def save_checkpoint(state, filename):
    """
    Saves the training state (model weights, optimizer, etc.)
    """
    torch.save(state, filename)

def load_checkpoint(filename, model, optimizer=None):
    """
    Loads a checkpoint.
    """
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"Checkpoint file not found: {filename}")
        
    checkpoint = torch.load(filename)
    model.load_state_dict(checkpoint['state_dict'])
    
    if optimizer and 'optimizer' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer'])
        
    return checkpoint.get('epoch', 0), checkpoint.get('global_step', 0)
