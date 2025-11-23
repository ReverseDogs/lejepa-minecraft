import torch

def SIGReg(x, global_step, num_slices=256):
    """
    Implements Algorithm 1: SIGReg (Epps-Pulley Statistic)
    
    Args:
        x: (N, K) tensor of embeddings, N=minibatch size, K=embedding dim.
        global_step: used for generator seed synchronization (DDP support)
        num_slices: number of random projections to use
        
    Returns:
        Scalar tensor representing the SIGReg loss
    """
    # Force CPU execution for SIGReg to avoid MPS complex number issues
    original_device = x.device
    x = x.cpu()
    
    # 1. Slice sampling (A: (K, num_slices) matrix)
    g = torch.Generator(device=x.device)
    g.manual_seed(global_step)
    proj_shape = (x.size(1), num_slices)
    A = torch.randn(proj_shape, generator=g, device=x.device)
    A /= A.norm(p=2, dim=0)
    
    # 2. Integration points (t: 1D tensor)
    # Tech specs: Integration domain [-5, 5], 17 points
    t = torch.linspace(-5, 5, 17, device=x.device) 
    
    # 3. Theoretical CF for N(0, 1) and Gaussian window weight (exp_f)
    # exp_f corresponds to the theoretical CF of N(0,1) weighted by the window function
    # In the paper implementation: exp_f = torch.exp(-0.5 * t**2)
    exp_f = torch.exp(-0.5 * t**2) 
    
    # 4. Empirical Characteristic Function (ECF) Calculation 
    # Projection of embeddings onto slices (x_t: N x M matrix of projections)
    x_proj = (x @ A).contiguous()
    
    # (N, M, T) calculation
    # x_proj: (N, M) -> (N, M, 1)
    # t: (T) -> (1, 1, T)
    x_t_projection_time = (x_proj.unsqueeze(2) * t.unsqueeze(0).unsqueeze(0)).contiguous()
    
    # ECF: Average of complex exponentials over N samples
    # Result shape: (M, T)
    ecf = (1j * x_t_projection_time).exp().mean(0) 
    
    # Distributed synchronization would go here (all_reduce)
    # For single GPU/CPU, we skip it.
    
    # 5. Weighted L2 distance (trapezoidal integration)
    # err: (M, T)
    err = (ecf - exp_f).abs().square().mul(exp_f)
    
    # Trapezoidal integration along T dimension (dim=1)
    # T_stat: (M,)
    T_stat = torch.trapz(err, t, dim=1) 
    
    # Return mean SIGReg loss over all slices
    return T_stat.mean().to(original_device)
