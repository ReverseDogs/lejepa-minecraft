import torch
from src.models.sigreg import SIGReg

def lejepa_loss(encoder, global_views, all_views, lambd, bs, K, global_step):
    """
    Implements Algorithm 2: LeJEPA Loss Function
    
    Args:
        encoder: Model with a forward method (f_theta)
        global_views: list of V_g tensors (global views)
        all_views: list of V tensors (all views, V_g + V_l)
        lambd: scalar trade-off parameter
        bs: batch size
        K: embedding dimension
        global_step: current training step (for SIGReg seed)
        
    Returns:
        total_loss: The combined LeJEPA loss
        log_dict: Dictionary containing individual loss components for logging
    """
    # 1. Embedding of views
    # global_views is a list of tensors, each (bs, C, H, W)
    # Concatenate along batch dimension for efficient processing
    g_input = torch.cat(global_views, dim=0) # (V_g * bs, ...)
    a_input = torch.cat(all_views, dim=0)    # (V * bs, ...)
    
    g_emb = encoder(g_input) # (V_g * bs, K)
    a_emb = encoder(a_input) # (V * bs, K)
    
    # 2. Calculate Prediction Loss (L_pred)
    # centers = mu_n: (bs, K) - mean over V_g
    # g_emb.view(-1, bs, K) -> shape (V_g, bs, K)
    centers = g_emb.view(-1, bs, K).mean(0) 
    
    # a_emb_reshaped: (V, bs, K)
    a_emb_reshaped = a_emb.view(-1, bs, K)
    
    # L_pred: mean over all views of || mu_n - z_v'||^2
    # Re-ordering terms for explicit prediction objective:
    diff = a_emb_reshaped - centers.unsqueeze(0)
    # sum(dim=2) sums over K (squared euclidean distance)
    # mean() averages over V and B
    sim = diff.square().sum(dim=2).mean() 
    
    # 3. Calculate SIGReg Loss
    # Ensure input to SIGReg is (N, K) format (bs, K)
    # sig_reg_list is computed for each view v in V
    sig_reg_tensors = []
    for emb in a_emb_reshaped: 
        # emb is (bs, K)
        sig_reg_tensors.append(SIGReg(emb, global_step, num_slices=1024))
    
    sig_reg = torch.mean(torch.stack(sig_reg_tensors)) # Mean over all V views
    
    # 4. Total LeJEPA Loss
    total_loss = (1.0 - lambd) * sim + lambd * sig_reg
    
    return total_loss, {"loss": total_loss, "pred_loss": sim, "sigreg_loss": sig_reg}
