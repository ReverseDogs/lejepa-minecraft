import torch
import torchvision.transforms as T

def get_transforms(mode="train"):
    """
    Returns the data transformation pipeline for MineRL frames.
    
    Args:
        mode: "train" or "eval" (currently same for both, but extensible)
        
    Returns:
        torchvision.transforms.Compose
    """
    # MineRL frames are usually (H, W, C) numpy arrays in [0, 255]
    # We need to convert to Tensor (C, H, W) in [0, 1]
    # Then resize to 224x224 (ViT standard)
    # Then normalize with ImageNet stats
    
    return T.Compose([
        T.ToTensor(), # Converts numpy (H, W, C) [0, 255] -> tensor (C, H, W) [0.0, 1.0]
        T.Resize((224, 224), antialias=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def unnormalize(tensor):
    """
    Reverse normalization for visualization.
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device).view(3, 1, 1)
    return tensor * std + mean
