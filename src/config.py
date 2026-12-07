import torch

# Weak GPU - Local
class DTConfig:
    # System
    seed = 42
    use_wandb = True          
    project_name = "metadrive-decision-transformer-local"
    
    # Data
    context_len = 15           # Reduced (K) from 30 to 15 to save massive VRAM
    max_ep_len = 1000          # Maximum length of an episode
    state_dim = 768            # DINOv2 vit-base output dimension remains the same
    act_dim = 2                # MetaDrive actions (Steering, Gas/Brake)
    
    # Model
    embed_dim = 128          
    n_layer = 3        
    n_head = 4              
    n_inner = 512            
    dropout = 0.1
    
    # Training
    epochs = 10
    batch_size = 16      
    learning_rate = 1e-4
    weight_decay = 1e-4
    warmup_steps = 100    
    max_iters = 1000     
    num_workers = 0         
    
    # Precision
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16     

# # Strong GPU - DDP
# class DTConfig:
#     # System
#     seed = 42
#     use_wandb = True
#     project_name = "metadrive-decision-transformer"
    
#     # Data
#     context_len = 30           # (K) How many steps the model looks back
#     max_ep_len = 1000          # Maximum length of an episode
#     state_dim = 768            # DINOv2 vit-base output dimension
#     act_dim = 2                # MetaDrive actions (Steering, Gas/Brake)
    
#     # Model
#     embed_dim = 256
#     n_layer = 4
#     n_head = 8
#     n_inner = 1024
#     dropout = 0.1
    
#     # Training
#     epochs = 100
#     batch_size = 64        
#     learning_rate = 1e-4
#     weight_decay = 1e-4
#     warmup_steps = 5000    
#     max_iters = 50000    
#     num_workers = 8   
    
#     # Precision
#     device = 'cuda'
#     dtype = torch.bfloat16