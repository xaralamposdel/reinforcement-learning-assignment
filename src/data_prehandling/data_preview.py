import argparse
import matplotlib.pyplot as plt
import numpy as np

def show_frame(frame_index, X_images, Y_actions, R_rewards, D_dones):
    if frame_index >= len(X_images) or frame_index < 0:
        print(f"[ERROR] Frame index provided ({frame_index}) is out of bounds (0 to {len(X_images)-1}).")
        return

    image = X_images[frame_index]
    steering = Y_actions[frame_index][0]
    gas_brake = Y_actions[frame_index][1]
    reward = R_rewards[frame_index][0]
    dones = D_dones[frame_index]

    plt.figure(figsize=(6, 6))
    plt.imshow(image)
    plt.title(f"Frame #{frame_index}\nSteering: {steering:.2f} | Gas/Brake: {gas_brake:.2f}\nReward: {reward:.3f}\nDone: {dones}", fontsize=12, fontweight="bold")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def calculate_returns_to_go(rewards, dones):
    rtgs = np.zeros_like(rewards, dtype=np.float32)
    running_return = 0.0
    
    for t in reversed(range(len(rewards))):
        if dones[t]:
            running_return = 0.0
            
        running_return += rewards[t]
        rtgs[t] = running_return
        
    return rtgs

def main(dataset_path, show_stats, frame_index):
    print(f"LOADING DATASET FROM: {dataset_path} ...")
    try:
        dataset = np.load(dataset_path)
    except FileNotFoundError:
        print(f"[ERROR] Path not found:{dataset_path}")
        return

    X_images = dataset["X_images"]
    Y_actions = dataset["Y_actions"]
    R_rewards = dataset["R_rewards"]
    D_dones = dataset["D_dones"]
    print(f"LOADED {len(X_images)} FRAMES\n")

    if show_stats:
        print("DATA PREVIEW STATS:")
        print("=" * 40)
        print(f"Global Max Steering Value: {np.max(Y_actions[:, 0]):.4f}")
        print(f"Global Min Steering Value: {np.min(Y_actions[:, 0]):.4f}")
        print(f"Global Max Gas/Brake Value: {np.max(Y_actions[:, 1]):.4f}")
        print(f"Global Min Gas/Brake Value: {np.min(Y_actions[:, 1]):.4f}")
        print(f"Global Max Reward Value: {np.max(R_rewards):.4f}")
        print(f"Global Min Reward Value: {np.min(R_rewards):.4f}")
        print(f"Total Dones (Completed Episodes): {np.sum(D_dones)}")
        R_rtgs = calculate_returns_to_go(R_rewards.squeeze(), D_dones.squeeze())
        print(f"Global Max RTGS Value: {np.max(R_rtgs):.4f}")
        print(f"Global Min RTGS Value: {np.min(R_rtgs):.4f}")
        print("=" * 40)

    if frame_index != -1:
        print(f"\nViewing frame #{frame_index}...")
        show_frame(frame_index, X_images, Y_actions, R_rewards, D_dones)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data preview script")
    parser.add_argument("--dataset_path", type=str, default="data_storage/metadrive_mixed_final.npz", help="Dataset path")
    parser.add_argument("--no_stats", action="store_true", help="Disables printing statistics")
    parser.add_argument("--frame", type=int, default=-1, help="Frame to view. If it is empty then viewing is disabled")
    args = parser.parse_args()
    show_stats = not args.no_stats 
    
    main(dataset_path=args.dataset_path, show_stats=show_stats, frame_index=args.frame)