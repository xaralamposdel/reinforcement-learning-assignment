import argparse
from metadrive.component.sensors.rgb_camera import RGBCamera
from metadrive import MetaDriveEnv
from tqdm import tqdm
import numpy as np
import logging

def data_ingest(total_frames, save_path):
    print("INITIALIZING METADRIVE ENVIROMENT...")
    
    config = {
        "use_render": True,
        "image_observation": True,    
        "image_on_cuda": False,
        "window_size": (84, 84),
        "norm_pixel": False,
        
        "sensors": {"rgb_camera": (RGBCamera, 84, 84)},
        "vehicle_config": {
            "image_source": "rgb_camera",
            "lidar": {"num_lasers": 0, "distance": 0}, 
            "side_detector": {"num_lasers": 0, "distance": 0}, 
            "lane_line_detector": {"num_lasers": 0, "distance": 0}, 
        },
        "out_of_road_penalty": 0.0,
        "log_level": logging.CRITICAL,
    }
    
    env = MetaDriveEnv(config)
    obs, info = env.reset()
    
    print(f"ALLOCATING RAM FOR {total_frames} FRAMES...")
    X_images = np.zeros((total_frames, 84, 84, 3), dtype=np.uint8)
    Y_actions = np.zeros((total_frames, 2), dtype=np.float32)
    R_rewards = np.zeros((total_frames, 1), dtype=np.float32)
    D_dones = np.zeros((total_frames, 1), dtype=bool)  # True when the episode ends
    
    print("STARTING...")
    for step in tqdm(range(total_frames), desc="COLLECTING FRAMES", unit="frames"):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        frame = obs["image"][..., -1] 
            
        X_images[step] = frame.astype(np.uint8)
        Y_actions[step] = action
        R_rewards[step, 0] = reward 
        D_dones[step, 0] = terminated or truncated  # True when the episode ends
        
        # If the car crashed or timed out, teleport it back to the start
        if terminated or truncated:
            env.reset()
            
    env.close()
    
    np.savez_compressed(
        save_path, 
        X_images=X_images, 
        Y_actions=Y_actions, 
        R_rewards=R_rewards,
        D_dones=D_dones
    )
    print(f"SAVED IN {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script for random data ingestion")
    parser.add_argument("--total_frames", type=int, default=1000, help="Number of frames to collect")
    parser.add_argument("--save_path", type=str, default="data_storage/metadrive_dataset_random.npz", help="Dataset storing path")
    args = parser.parse_args()
    
    data_ingest(total_frames=args.total_frames, save_path=args.save_path)