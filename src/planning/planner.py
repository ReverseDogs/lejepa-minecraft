import torch
import torch.nn as nn

class LatentPlanner:
    """
    Latent Forward Consistency Planner.
    Uses the World Model (Encoder + Predictor) to plan actions.
    """
    def __init__(self, encoder, predictor, action_quantizer, device='cpu'):
        self.encoder = encoder
        self.predictor = predictor
        self.quantizer = action_quantizer
        self.device = device
        
    def encode_goal(self, goal_frame):
        """
        Encodes a goal frame into the latent space.
        Args:
            goal_frame: (C, H, W) tensor
        Returns:
            z_goal: (1, K) tensor
        """
        self.encoder.eval()
        with torch.no_grad():
            z_goal = self.encoder(goal_frame.unsqueeze(0).to(self.device))
        return z_goal

    def plan(self, current_state_emb, goal_emb, num_samples=64):
        """
        Selects the best action to reach the goal embedding.
        Strategy: Random Shooting (Sample N actions, predict next state, pick closest to goal).
        
        Args:
            current_state_emb: (1, K) tensor, z_t
            goal_emb: (1, K) tensor, z_goal
            num_samples: Number of random actions to sample
            
        Returns:
            best_action_token: (1,) tensor
        """
        self.predictor.eval()
        
        # 1. Sample N random actions
        # Shape: (num_samples, 1)
        action_tokens = torch.randint(
            0, self.quantizer.vocab_size, (num_samples, 1), device=self.device
        )
        
        # 2. Prepare inputs for batch prediction
        # Expand z_t to (num_samples, K)
        z_t_expanded = current_state_emb.repeat(num_samples, 1)
        
        # Get action embeddings (we need the predictor's embedding layer if it exists, 
        # or we assume the predictor handles raw tokens? 
        # Wait, the Predictor in components.py takes (z, a_emb).
        # We need the action embedding layer.
        # Let's assume we pass the action embedding function or layer to this planner, 
        # OR we can just use the one from the training loop if we refactor.
        # For now, let's assume the predictor has an 'action_embedding' submodule or we pass it.
        # Actually, in train.py we defined `action_embedding = nn.Embedding(...)`.
        # We should probably pass that as well.
        pass 
        
    def plan_with_embeddings(self, current_state_emb, goal_emb, action_embedding_layer, num_samples=64):
        """
        Refined plan method taking the embedding layer.
        """
        self.predictor.eval()
        
        # 1. Sample N random actions
        action_tokens = torch.randint(
            0, self.quantizer.vocab_size, (num_samples, 1), device=self.device
        )
        
        # 2. Embed actions
        # Shape: (num_samples, action_dim)
        # Squeeze to remove the extra dim if needed, embedding expects (N,) or (N, 1) -> (N, 1, D)
        # Let's assume action_embedding_layer takes (N,)
        a_emb = action_embedding_layer(action_tokens.squeeze(1)) 
        
        # 3. Predict next states
        z_t_expanded = current_state_emb.repeat(num_samples, 1)
        
        with torch.no_grad():
            # Predictor forward: (z, a) -> z_next
            z_next_pred = self.predictor(z_t_expanded, a_emb)
            
        # 4. Calculate distances to goal
        # z_next_pred: (num_samples, K)
        # goal_emb: (1, K) -> broadcast to (num_samples, K)
        diff = z_next_pred - goal_emb
        dists = diff.norm(p=2, dim=1) # (num_samples,)
        
        # 5. Select best action
        best_idx = torch.argmin(dists)
        best_action_token = action_tokens[best_idx]
        
        return best_action_token
