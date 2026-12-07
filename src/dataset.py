import torch
from torch.utils.data import Dataset
import numpy as np

class MetaDriveDataset(Dataset):
    def __init__(self, states, actions, rtgs, dones, context_len=30):
        self.context_len = context_len
        self.episodes = self._process_episodes(states, actions, rtgs, dones)
        
    def _process_episodes(self, states, actions, rtgs, dones):
        episodes = []
        start_idx = 0
        done_indices = np.where(dones)[0]
        
        for done_idx in done_indices:
            end_idx = done_idx + 1
            episode = {
                'states': states[start_idx:end_idx],
                'actions': actions[start_idx:end_idx],
                'rtgs': rtgs[start_idx:end_idx],
                'timesteps': np.arange(end_idx - start_idx)
            }
            episodes.append(episode)
            start_idx = end_idx
        return episodes

    def __len__(self):
        return len(self.episodes)

    def __getitem__(self, idx):
        ep = self.episodes[idx]
        ep_len = len(ep['states'])
        
        start_t = np.random.randint(0, max(1, ep_len - self.context_len + 1))
        end_t = start_t + self.context_len
        
        s = ep['states'][start_t:end_t]
        a = ep['actions'][start_t:end_t]
        r = ep['rtgs'][start_t:end_t]
        t = ep['timesteps'][start_t:end_t]
        
        actual_len = len(s)
        mask = np.ones(self.context_len)
        
        if actual_len < self.context_len:
            pad_len = self.context_len - actual_len

            s = np.concatenate([s, np.zeros((pad_len, *s.shape[1:]))])
            a = np.concatenate([a, np.zeros((pad_len, *a.shape[1:]))])
            r = np.concatenate([r, np.zeros((pad_len,))])
            t = np.concatenate([t, np.zeros((pad_len,))])
            mask[actual_len:] = 0 # 0 means ignore in attention
            
        r = np.expand_dims(r, axis=-1)

        s_tensor = torch.tensor(s, dtype=torch.float32)
        
        if s_tensor.shape[-1] == 3:
            s_tensor = s_tensor.permute(0, 3, 1, 2)
            
        if s_tensor.max() > 1.0:
            s_tensor = s_tensor / 255.0

        return (
            s_tensor,
            torch.tensor(a, dtype=torch.float32),
            torch.tensor(r, dtype=torch.float32),
            torch.tensor(t, dtype=torch.long),
            torch.tensor(mask, dtype=torch.bool)
        )