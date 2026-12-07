import torch
import torch.nn.functional as F
import os
import time
import wandb

class DTTrainer:
    def __init__(self, model, dataloader, optimizer, scheduler, config, local_rank):
        self.model = model
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.local_rank = local_rank
        self.is_main_process = (local_rank == 0) or (isinstance(local_rank, str) and local_rank == 'cpu')
        
    def train(self):
        self.model.train()
        step = 0
        total_batches = len(self.dataloader)
        
        if self.is_main_process:
            print(f"\n[TRAINER] Initiating training loop. Max steps: {self.config.max_iters}")
            print(f"[TRAINER] Checkpoints destination directory: {os.path.abspath('checkpoints')}\n")
        
        epoch = 0
        running_loss = 0.0
        start_time = time.time()
        
        while step < self.config.max_iters:
            epoch += 1
            if hasattr(self.dataloader.sampler, 'set_epoch'):
                self.dataloader.sampler.set_epoch(epoch)
            
            for batch_idx, batch in enumerate(self.dataloader):
                if step >= self.config.max_iters:
                    break
                    
                device_target = self.local_rank if isinstance(self.local_rank, int) else self.config.device
                states, actions, rtgs, timesteps, masks = [b.to(device_target, non_blocking=True) for b in batch]
                
                device_type = 'cuda' if 'cuda' in str(device_target) else 'cpu'
                with torch.autocast(device_type=device_type, dtype=self.config.dtype):
                    action_preds = self.model(states, actions, rtgs, timesteps, attention_mask=masks)
                    
                    # Compute mse loss
                    action_loss = F.mse_loss(action_preds, actions, reduction='none')
                    action_loss = (action_loss * masks.unsqueeze(-1)).mean()

                self.optimizer.zero_grad()
                action_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.optimizer.step()
                self.scheduler.step()
                
                step += 1
                running_loss += action_loss.item()
                
                if self.is_main_process and step % 50 == 0:
                    elapsed = time.time() - start_time
                    current_batch_size = states.size(0)
                    fps = (50 * current_batch_size * self.config.context_len) / elapsed
                    
                    avg_loss = running_loss / 50
                    current_lr = self.scheduler.get_last_lr()[0]
                    progress_percentage = ((batch_idx + 1) / total_batches) * 100
                    
                    print(
                        f"Step: {step:05d}/{self.config.max_iters} | "
                        f"Epoch: {epoch:02d} [{batch_idx+1:04d}/{total_batches:04d} ({progress_percentage:.1f}%)] | "
                        f"Loss: {avg_loss:.4f} | "
                        f"FPS: {fps:.1f} | "
                        f"LR: {current_lr:.2e}"
                    )
                    
                    if self.config.use_wandb and wandb.run is not None:
                        wandb.log({
                            "train/loss": avg_loss,
                            "train/lr": current_lr,
                            "train/step": step,
                            "train/fps": fps,
                            "train/epoch": epoch
                        })
                    
                    running_loss = 0.0
                    start_time = time.time()

                if self.is_main_process and step % 5000 == 0:
                    self.save_checkpoint(step, action_loss.item())
                    
        if self.is_main_process:
            print("\n[TRAINER] Training routine execution finalized successfully.")
            self.save_checkpoint(step, action_loss.item(), is_final=True)

    def save_checkpoint(self, step, loss, is_final=False):
        checkpoint_dir = "checkpoints"
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        filename = "dt_final.pt" if is_final else f"dt_step_{step}.pt"
        final_path = os.path.join(checkpoint_dir, filename)
        temp_path = f"{final_path}.tmp"
        
        raw_model = self.model.module if hasattr(self.model, 'module') else self.model
        
        checkpoint = {
            'model_state': raw_model.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'step': step,
            'loss': loss,
            'config': {k: v for k, v in vars(self.config).items() if not k.startswith('__')}
        }
        
        try:
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, final_path)
            print(f"[CHECKPOINT] Target preserved safely at -> {final_path}")
        except Exception as e:
            print(f"[ERROR] Safe serialization failed: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)