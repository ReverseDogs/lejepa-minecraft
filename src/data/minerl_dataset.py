import torch
from torch.utils.data import IterableDataset
import numpy as np
import os
from pathlib import Path
from src.data.transforms import get_transforms
from src.data.actions import ActionQuantizer

# Try to import minerl, handle failure gracefully for development without full install
try:
    import minerl
    MINERL_AVAILABLE = True
except ImportError:
    MINERL_AVAILABLE = False
    print("WARNING: MineRL not found. Using Mock Data mode.")

class MineRLDataset(IterableDataset):
    """
    Iterable Dataset for MineRL.
    Yields (current_state, action_token, next_state) tuples.
    """
    def __init__(self, env_id='MineRLTreechop-v0', data_dir=None, seq_len=16, mode='train'):
        self.env_id = env_id
        self.data_dir = Path(data_dir) if data_dir else None
        self.seq_len = seq_len
        self.transform = get_transforms(mode)
        self.quantizer = ActionQuantizer()
        
        self.is_preprocessed = False
        if self.data_dir and any(self.data_dir.glob("*.pt")):
            self.is_preprocessed = True
            self.pt_files = sorted(list(self.data_dir.glob("*.pt")))
            print(f"Found {len(self.pt_files)} preprocessed .pt files. Using Preprocessed mode.")
        elif MINERL_AVAILABLE and self.data_dir:
            # Initialize MineRL data pipeline
            # minerl expects string path
            self.data = minerl.data.make(env_id, data_dir=str(self.data_dir))
        else:
            self.data = None

    def __iter__(self):
        if self.is_preprocessed:
            # Iterate over preprocessed chunks
            import torchvision.transforms as T
            # Define normalization transform (same as in transforms.py)
            normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            
            for pt_file in self.pt_files:
                data = torch.load(pt_file)
                states = data['state']
                actions = data['action']
                next_states = data['next_state']
                
                num_samples = states.shape[0]
                for i in range(num_samples):
                    # s, ns are uint8 (C, H, W)
                    s = states[i].float() / 255.0
                    ns = next_states[i].float() / 255.0
                    
                    # Apply normalization
                    s = normalize(s)
                    ns = normalize(ns)
                    
                    a = actions[i]
                    
                    yield s, a, ns
                    
        elif self.data is None:
            # Yield mock data for testing/development
            while True:
                # Random images (C, H, W)
                state = torch.rand(3, 224, 224)
                next_state = torch.rand(3, 224, 224)
                # Random action token
                action = torch.randint(0, self.quantizer.vocab_size, (1,))
                yield state, action, next_state
        else:
            # Real MineRL data iteration
            # minerl.data.make returns a generator of trajectories
            for current_state, action, reward, next_state, done in self.data.batch_iter(
                batch_size=1, seq_len=2, num_epochs=1
            ):
                # Process the batch (which is actually a sequence)
                # pov: (B, T, H, W, C) -> we want (C, H, W)
                
                # Note: minerl batch_iter returns numpy arrays
                # We need to extract the frames and actions
                
                # Extract frames (take first element of batch since batch_size=1)
                curr_pov = current_state['pov'][0][0] # (H, W, C)
                next_pov = next_state['pov'][0][0]    # (H, W, C)
                
                # Apply transforms
                curr_tensor = self.transform(curr_pov)
                next_tensor = self.transform(next_pov)
                
                # Discretize action
                # Action is a dict of arrays, we need to extract the scalar values
                # action_dict = {k: v[0][0] for k, v in action.items()}
                # But batch_iter structure is complex, let's simplify:
                # We assume action keys are present
                
                # Construct action dict for a single step
                single_action = {}
                for k, v in action.items():
                    # v is (B, T, ...) -> (1, 2, ...)
                    # We want the action taken at t=0
                    val = v[0][0]
                    if isinstance(val, np.ndarray):
                        val = val.item() if val.size == 1 else val.tolist()
                    single_action[k] = val
                
                action_token = self.quantizer.quantize(single_action)
                action_tensor = torch.tensor([action_token], dtype=torch.long)
                
                yield curr_tensor, action_tensor, next_tensor
