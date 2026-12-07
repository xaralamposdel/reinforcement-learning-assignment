import argparse
import torch
import numpy as np
import cv2
import time
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera

from config import DTConfig
from model import VisualDecisionTransformer

def extract_state(obs, env):
    if isinstance(obs, dict) and "image" in obs:
        img = obs["image"]
    else:
        img = env.render(mode="rgb_array")

    if img.ndim == 4:
        img = img[:, :, :, -1]
        
    img_tensor = torch.tensor(img, dtype=torch.float32)

    if img_tensor.shape[-1] == 3:
        img_tensor = img_tensor.permute(2, 0, 1)
        
    if img_tensor.max() > 1.0:
        img_tensor = img_tensor / 255.0
        
    return img_tensor


def main(checkpoint_path, target_rtg, num_episodes, num_scenarios):
    print("[EVAL] Initializing...")
    
    config = DTConfig()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"[EVAL] Loading weights from {checkpoint_path} into {device}...")
    model = VisualDecisionTransformer(config).to(device)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state'])
    except FileNotFoundError:
        print(f"[ERROR] File {checkpoint_path} not found")
        return
        
    model.eval() 
    
    print("[EVAL] Booting MetaDrive Simulator...")
    env_config = {
        "use_render": True,
        "image_observation": True,
        "image_on_cuda": False,
        "window_size": (400, 400),
        "norm_pixel": False,  
        "sensors": {"rgb_camera": (RGBCamera, 84, 84)},
        "vehicle_config": {
            "image_source": "rgb_camera",
            "lidar": {"num_lasers": 0, "distance": 0}, 
            "side_detector": {"num_lasers": 0, "distance": 0}, 
            "lane_line_detector": {"num_lasers": 0, "distance": 0}, 
        },
        "out_of_road_penalty": 0.0,
        "num_scenarios": num_scenarios,
    }
    env = MetaDriveEnv(env_config)

    K = config.context_len
    
    eval_rewards = []
    eval_lengths = []
    success_count = 0

    print(f"\n[EVAL] Starting for {num_episodes} episodes (Target RTG: {target_rtg})...\n")

    for ep in range(num_episodes):
        state_history = []
        action_history = []
        rtg_history = []
        timestep_history = []
        
        obs, info = env.reset()
        
        current_state = extract_state(obs, env)
        
        state_history.append(current_state)
        rtg_history.append(target_rtg)
        timestep_history.append(0)
        action_history.append(torch.zeros(config.act_dim)) 

        done = False
        truncated = False
        step = 0
        total_reward = 0.0
        stuck_steps = 0

        print(f"[Ep {ep+1}/{num_episodes}] Started...")
        
        with torch.no_grad(): 
            while not (done or truncated):
                actual_len = len(state_history[-K:])
                s = torch.stack(state_history[-K:]).unsqueeze(0).to(device)
                a = torch.stack(action_history[-K:]).unsqueeze(0).to(device)
                r = torch.tensor(rtg_history[-K:], dtype=torch.float32).unsqueeze(-1).unsqueeze(0).to(device)
                t = torch.tensor(timestep_history[-K:], dtype=torch.long).unsqueeze(0).to(device)

                mask = torch.ones((1, actual_len), dtype=torch.long, device=device)

                if torch.isnan(s).any():
                    s = torch.nan_to_num(s, nan=0.0)

                action_preds = model(s, a, r, t, attention_mask=mask)
                
                pred_action = action_preds[0, -1].cpu().detach().numpy()
                pred_action = np.nan_to_num(pred_action, nan=0.0)
                pred_action = np.clip(pred_action, -1.0, 1.0) # Safety clip
                
                obs, reward, done, truncated, info = env.step(pred_action)

                total_reward += reward
                step += 1

                # Anti-stuck mechanism
                speed = env.agent.speed if hasattr(env, 'agent') else env.vehicle.speed 
                if speed < 1.0:
                    stuck_steps += 1
                else:
                    stuck_steps = 0 
                if stuck_steps > 100:
                    print("Vehicle is stuck. Aborting episode..")
                    done = True 
                
                action_history[-1] = torch.tensor(pred_action, dtype=torch.float32)
                
                state_history.append(extract_state(obs, env))
                new_rtg = rtg_history[-1] - reward
                rtg_history.append(new_rtg)
                timestep_history.append(step)
                action_history.append(torch.zeros(config.act_dim))
                
        is_success = info.get("arrive_dest", False)
        if is_success:
            success_count += 1
            
        eval_rewards.append(total_reward)
        eval_lengths.append(step)
        
        print(f"[Ep {ep+1}] Results: {'Success' if is_success else 'Failure'} | Reward: {total_reward:.2f} | Steps: {step}")

    # Final Stats
    print("\n" + "="*50)
    print("[EVALUATION RESULTS]")
    print("="*50)
    print(f"Target RTG Prompt: {target_rtg}")
    print(f"Total Episodes:    {num_episodes}")
    print(f"Success Rate:      {(success_count / num_episodes) * 100:.1f}%")
    print(f"Mean Reward:       {np.mean(eval_rewards):.2f} ± {np.std(eval_rewards):.2f}")
    print(f"Mean Steps:        {np.mean(eval_lengths):.1f}")
    print("="*50)
    
    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalution script for the model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Weight path")
    parser.add_argument("--target_rtg", type=float, default=90.0, help="Target RTG")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--scenarios", type=int, default=1, help="Number of different maps")
    args = parser.parse_args()
    
    main(checkpoint_path=args.checkpoint, 
         target_rtg=args.target_rtg, 
         num_episodes=args.episodes, 
         num_scenarios=args.scenarios)