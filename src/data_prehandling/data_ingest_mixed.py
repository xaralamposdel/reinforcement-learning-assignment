import os
import argparse
import multiprocessing
import numpy as np
import logging
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive.envs.metadrive_env import MetaDriveEnv
from metadrive.policy.expert_policy import ExpertPolicy

def collect_worker(worker_args):
    worker_id, frames_to_collect, scenarios, temp_dir = worker_args
    
    import time
    time.sleep(worker_id * 2.0)
    
    config = {
        "use_render": False,
        "image_observation": True,
        "image_on_cuda": False,
        "window_size": (84, 84),
        "norm_pixel": False,
        "out_of_road_penalty": 0.0,
        "num_scenarios": scenarios,      
        "start_seed": 1000,        
        "sensors": {"rgb_camera": (RGBCamera, 84, 84)},
        "vehicle_config": {
            "image_source": "rgb_camera",
            "lidar": {"num_lasers": 0, "distance": 0},
            "side_detector": {"num_lasers": 0, "distance": 0},
            "lane_line_detector": {"num_lasers": 0, "distance": 0},
        }
    }
    
    env = MetaDriveEnv(config)
    obs, info = env.reset()

    expert = ExpertPolicy(env.vehicle) 
    
    episode_style = np.random.choice(["expert", "medium", "random"], p=[0.4, 0.4, 0.2])
    
    X_images = np.zeros((frames_to_collect, 84, 84, 3), dtype=np.uint8)
    Y_actions = np.zeros((frames_to_collect, 2), dtype=np.float32)
    R_rewards = np.zeros((frames_to_collect, 1), dtype=np.float32)
    D_dones = np.zeros((frames_to_collect, 1), dtype=bool)
    
    for step in range(frames_to_collect):
        expert_action = expert.act(env.vehicle.id)
        
        if episode_style == "expert":
            action = expert_action
        elif episode_style == "medium":
            noise = np.random.normal(loc=0.0, scale=0.3, size=2)
            action = np.clip(expert_action + noise, -1.0, 1.0)
        else:
            action = env.action_space.sample()

        obs, reward, terminated, truncated, info = env.step(action)
        img = obs["image"]
        if img.ndim == 4:
            img = img[:, :, :, -1]
        X_images[step] = img.astype(np.uint8)
        Y_actions[step] = action
        R_rewards[step, 0] = reward 
        D_dones[step, 0] = terminated or truncated
        
        if terminated or truncated:
            obs, info = env.reset()
            expert = ExpertPolicy(env.vehicle)
            episode_style = np.random.choice(["expert", "medium", "random"], p=[0.4, 0.4, 0.2])
            
    env.close()
    
    chunk_path = os.path.join(temp_dir, f"chunk_{worker_id}.npz")
    np.savez_compressed(chunk_path, X_images=X_images, Y_actions=Y_actions, R_rewards=R_rewards, D_dones=D_dones)
    return chunk_path

def main(total_frames, scenarios, workers, final_path):
    multiprocessing.set_start_method('spawn', force=True)
    
    CHUNK_SIZE = 25000 
    num_chunks = total_frames // CHUNK_SIZE
    TEMP_DIR = "data_storage/temp_chunks"
    
    os.makedirs(TEMP_DIR, exist_ok=True)
    print(f"Collecting {total_frames} frames in {num_chunks} small chunks using {workers} concurrent workers...")
    
    worker_args = [(i, CHUNK_SIZE, scenarios, TEMP_DIR) for i in range(num_chunks)]
    chunk_files = []
    
    with ProcessPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(executor.map(collect_worker, worker_args), total=num_chunks))
        chunk_files.extend(results)
            
    print("Merging...")
    
    # Preallocate ram memory
    final_X = np.empty((total_frames, 84, 84, 3), dtype=np.uint8)
    final_Y = np.empty((total_frames, 2), dtype=np.float32)
    final_R = np.empty((total_frames, 1), dtype=np.float32)
    final_D = np.empty((total_frames, 1), dtype=bool)
    
    current_idx = 0
    for file in chunk_files:
        with np.load(file) as data:
            chunk_size = data['X_images'].shape[0]
            final_X[current_idx : current_idx+chunk_size] = data['X_images']
            final_Y[current_idx : current_idx+chunk_size] = data['Y_actions']
            final_R[current_idx : current_idx+chunk_size] = data['R_rewards']
            final_D[current_idx : current_idx+chunk_size] = data['D_dones']
            current_idx += chunk_size
            
    print("Saving...")
    np.savez_compressed(final_path, 
                        X_images=final_X, 
                        Y_actions=final_Y, 
                        R_rewards=final_R, 
                        D_dones=final_D)
    
    print("Cleaning temp files...")
    for file in chunk_files:
        try:
            os.remove(file)
        except:
            pass
            
    try:
        os.rmdir(TEMP_DIR)
    except:
        pass
        
    print(f"Ready.. Saved in {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for mixed data ingestion")
    parser.add_argument("--total_frames", type=int, default=500000, help="Number of frames to collect")
    parser.add_argument("--scenarios", type=int, default=10, help="Amount of scenarios")
    parser.add_argument("--workers", type=int, default=4, help="Amount of workers")
    parser.add_argument("--save_path", type=str, default="data_storage/metadrive_mixed_final.npz", help="Dataset storing path")
    args = parser.parse_args()
    
    main(total_frames=args.total_frames, scenarios=args.scenarios, workers=args.workers, final_path=args.save_path)