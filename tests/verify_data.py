import torch
from src.data.minerl_dataset import MineRLDataset
from torch.utils.data import DataLoader

def verify_data():
    print("Starting Data Pipeline Verification...")
    
    # Initialize Dataset (will use Mock mode if MineRL not installed)
    dataset = MineRLDataset()
    
    # Create DataLoader
    loader = DataLoader(dataset, batch_size=4)
    
    print("Iterating through DataLoader...")
    for i, batch in enumerate(loader):
        state, action, next_state = batch
        
        print(f"Batch {i}:")
        print(f"  State Shape: {state.shape} (Expected: [4, 3, 224, 224])")
        print(f"  Action Shape: {action.shape} (Expected: [4, 1])")
        print(f"  Next State Shape: {next_state.shape} (Expected: [4, 3, 224, 224])")
        
        # Verify value ranges
        print(f"  State Range: [{state.min():.2f}, {state.max():.2f}]")
        
        # Verify action tokens
        print(f"  Action Tokens: {action.flatten().tolist()}")
        
        if i >= 2:
            break
            
    print("Data Pipeline Verification Complete.")

if __name__ == "__main__":
    verify_data()
