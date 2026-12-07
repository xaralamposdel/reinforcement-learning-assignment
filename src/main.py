import argparse
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import wandb
import numpy as np
import os

from config import DTConfig
from dataset import MetaDriveDataset
from model import VisualDecisionTransformer
from trainer import DTTrainer
from data_prehandling.data_preview import calculate_returns_to_go

def setup_ddp():
    if not torch.cuda.is_available():
        return 'cpu'
        
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return local_rank
    else:
        print("[SYSTEM] Distributed network elements not found. Reverting system execution to Single GPU mode.")
        return 0

def main(dataset_path):
    config = DTConfig()
    local_rank = setup_ddp()
    
    is_main_process = (local_rank == 0) or (local_rank == 'cpu')
    is_ddp_active = "RANK" in os.environ

    if is_main_process and config.use_wandb:
        print("[SYSTEM] Weights & Biases telemetry tracking initializing...")
        wandb.init(project=config.project_name, config=config)

    if is_main_process:
        print(f"[SYSTEM] Streaming dataset matrices into host system RAM from {dataset_path}...")
        
    archive = np.load(dataset_path)
    X_images = archive["X_images"]
    Y_actions = archive["Y_actions"]
    R_rewards = archive["R_rewards"]
    D_dones = archive["D_dones"]
    R_rtgs = calculate_returns_to_go(R_rewards.squeeze(), D_dones.squeeze())
    
    dataset = MetaDriveDataset(X_images, Y_actions, R_rtgs, D_dones, context_len=config.context_len)
    
    sampler = DistributedSampler(dataset) if is_ddp_active else None
    
    dataloader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        sampler=sampler, 
        shuffle=(sampler is None),
        num_workers=config.num_workers,
        pin_memory=True
    )

    if is_main_process:
        print(f"[SYSTEM] Data ingestion complete. Train batches: {len(dataloader)}")
        print(f"[SYSTEM] Fabricating network model layers...")

    model = VisualDecisionTransformer(config).to(local_rank if isinstance(local_rank, int) else config.device)
    if is_ddp_active:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    elif is_main_process:
        print("[SYSTEM] Network allocated directly without parallel wrappers.")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=config.learning_rate, 
        total_steps=config.max_iters, 
        pct_start=0.05
    )
    
    # Train
    trainer = DTTrainer(model, dataloader, optimizer, scheduler, config, local_rank)
    trainer.train()
    
    if torch.distributed.is_initialized():
        dist.destroy_process_group()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Main script for model training")
    parser.add_argument("--dataset_path", type=str, required=True, help="Dataset path")
    args = parser.parse_args()
    
    main(dataset_path=args.dataset_path)