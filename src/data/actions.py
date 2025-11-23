import numpy as np
import torch

class ActionQuantizer:
    """
    Discretizes MineRL actions into tokens.
    Based on the VPT/STEVE-1 approach:
    - Camera: Binned into 11x11 grid (yaw, pitch)
    - Buttons: Flattened combinations or specific key actions
    
    For simplicity in this initial version, we will use a simplified action space:
    - Camera: 5 bins for yaw, 3 bins for pitch (15 combinations)
    - Buttons: 'attack', 'forward', 'jump', 'sprint', 'sneak', 'camera' (no-op)
    
    Total vocabulary size will be calculated dynamically.
    """
    def __init__(self):
        # Camera bins (degrees per frame)
        # 0 is center (no movement)
        self.camera_bins = [-10, -2, 0, 2, 10] 
        
        # Buttons we care about
        self.buttons = ['attack', 'forward', 'jump', 'back', 'left', 'right', 'sprint', 'sneak']
        
        # Create a mapping from index to action
        self.idx_to_action = []
        
        # 1. Camera Actions (only camera movement, no buttons)
        # Yaw x Pitch combinations
        for yaw in self.camera_bins:
            for pitch in self.camera_bins:
                self.idx_to_action.append({
                    'camera': [pitch, yaw],
                    **{b: 0 for b in self.buttons}
                })
                
        # 2. Button Actions (no camera movement)
        # Simple: one button at a time (plus forward+jump)
        for btn in self.buttons:
            action = {b: 0 for b in self.buttons}
            action[btn] = 1
            action['camera'] = [0, 0]
            self.idx_to_action.append(action)
            
        # Add forward+jump (common combo)
        action = {b: 0 for b in self.buttons}
        action['forward'] = 1
        action['jump'] = 1
        action['camera'] = [0, 0]
        self.idx_to_action.append(action)
        
        self.vocab_size = len(self.idx_to_action)
        print(f"Action Quantizer initialized with {self.vocab_size} tokens.")

    def quantize(self, action_dict):
        """
        Convert a raw MineRL action dictionary to the closest token index.
        """
        # 1. Extract camera
        cam = action_dict.get('camera', [0, 0])
        pitch, yaw = cam[0], cam[1]
        
        # Find closest bin
        closest_pitch = min(self.camera_bins, key=lambda x: abs(x - pitch))
        closest_yaw = min(self.camera_bins, key=lambda x: abs(x - yaw))
        
        # 2. Extract buttons
        active_buttons = [b for b in self.buttons if action_dict.get(b, 0) > 0]
        
        # 3. Match to vocabulary
        # This is a simple nearest neighbor search in "semantic" space
        # We prioritize buttons over camera if buttons are pressed
        
        best_idx = 0
        best_score = -float('inf')
        
        for i, template in enumerate(self.idx_to_action):
            score = 0
            
            # Match camera
            t_pitch, t_yaw = template['camera']
            if t_pitch == closest_pitch and t_yaw == closest_yaw:
                score += 2
            elif t_pitch == 0 and t_yaw == 0 and (closest_pitch != 0 or closest_yaw != 0):
                 # Penalty for ignoring camera movement if it exists
                 pass
            
            # Match buttons
            matches = 0
            misses = 0
            for btn in self.buttons:
                if template[btn] == (1 if btn in active_buttons else 0):
                    matches += 1
                else:
                    misses += 1
            
            score += matches - misses
            
            if score > best_score:
                best_score = score
                best_idx = i
                
        return best_idx

    def decode(self, token_idx):
        """
        Convert a token index back to a MineRL action dictionary.
        """
        if token_idx < 0 or token_idx >= self.vocab_size:
            return self.idx_to_action[0] # Default (noop)
        return self.idx_to_action[token_idx]
