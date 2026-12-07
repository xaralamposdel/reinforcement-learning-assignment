import torch
import torch.nn as nn
from transformers import DecisionTransformerConfig, DecisionTransformerModel

class VisualDecisionTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        
        self.vision_encoder = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')
        for param in self.vision_encoder.parameters():
            param.requires_grad = False # Freeze DINOv2 weights
            
        hf_config = DecisionTransformerConfig(
            state_dim=config.state_dim,  
            act_dim=config.act_dim,    
            hidden_size=config.embed_dim,   
            max_ep_len=config.max_ep_len, 
            vocab_size=1,                 
            action_tanh=True,           
            n_positions=1024,               
            n_layer=config.n_layer,         
            n_head=config.n_head,           
            n_inner=config.n_inner,          
            resid_pdrop=config.dropout,
            embd_pdrop=config.dropout,
            attn_pdrop=config.dropout,
        )
        
        self.dt = DecisionTransformerModel(hf_config)

    def forward(self, images, actions, rtgs, timesteps, attention_mask=None):
        B, T = images.shape[0], images.shape[1]
        
        # Pass through DINOv2 to get embeddings
        with torch.no_grad():
            images_flat = images.reshape(B * T, *images.shape[2:])
            state_feats = self.vision_encoder(images_flat)
            state_feats = state_feats.view(B, T, -1)
            
        # Pass through Decision Transformer
        dt_outputs = self.dt(
            states=state_feats,
            actions=actions,
            returns_to_go=rtgs,
            timesteps=timesteps,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        return dt_outputs.action_preds