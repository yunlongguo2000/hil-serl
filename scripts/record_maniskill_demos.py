import os
import sys
import numpy as np
import pygame
import pickle as pkl
import datetime
from tqdm import tqdm
import copy

# --- ENVIRONMENT FIXES ---
system_libstdc = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(system_libstdc):
    os.environ["LD_PRELOAD"] = system_libstdc
os.environ["SDL_AUDIODRIVER"] = "dummy"
os.environ["SAPIEN_NO_VULKAN_CHECK"] = "1"

# Add relevant paths
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, ".."))
infra_path = os.path.join(repo_root, "serl_robot_infra")
examples_path = os.path.join(repo_root, "examples")
for path in [repo_root, infra_path, examples_path]:
    if path not in sys.path:
        sys.path.append(path)

try:
    from experiments.peg_insertion_maniskill.config import TrainConfig
    from franka_env.spacemouse.keyboard_expert import KeyboardTeleop
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

def print_tutorial():
    print("\n" + "="*60)
    print("      MANISKILL DEMO RECORDER (LE-ROBOT STYLE)")
    print("="*60)
    print("1. 移动: Arrows (XY), Shifts (Z Up/Down)")
    print("2. 旋转: I/K (Pitch), J/L (Yaw), U/O (Roll)")
    print("3. 夹爪: Right Ctrl (Open), Left Ctrl (Close)")
    print("4. 管理: [S] 保存当前成功轨迹 | [R] 放弃当前重置")
    print("="*60)

def main():
    print("Initializing environment and teleop...")
    config = TrainConfig()
    env = config.get_environment()
    teleop = KeyboardTeleop()
    
    # Storage Path (Configurable via Environment Variable)
    demo_dir = os.environ.get("DEMO_DIR", "./demo_data")
    os.makedirs(demo_dir, exist_ok=True)
    
    obs, info = env.reset()
    print_tutorial()
    
    transitions = []
    trajectory = []
    success_count = 0
    
    pbar = tqdm(desc="Collecting Demos")
    
    try:
        while True:
            action, quit_flag = teleop.get_action()
            if quit_flag: break
            
            save_success = False
            manual_reset = False
            
            if isinstance(action, str):
                if action == "success":
                    save_success = True
                    action = np.zeros(7)
                elif action == "reset":
                    manual_reset = True
                    action = np.zeros(7)
            
            # Step the environment
            next_obs, reward, terminated, truncated, info = env.step(action)
            env.render()
            
            # Record transition
            transition = dict(
                observations=obs,
                actions=action,
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - (terminated or truncated),
                dones=terminated or truncated,
            )
            trajectory.append(copy.deepcopy(transition))
            
            # Update GUI status
            success_val = info.get("success", False)
            if hasattr(success_val, "item"): success_val = success_val.item()
            
            teleop.draw_status(obs, {
                "Demos": success_count,
                "Current Steps": len(trajectory),
                "Success": bool(success_val),
                "Intervening": str(teleop.is_intervening)
            })
            
            obs = next_obs
            
            # Episode management logic
            is_done = bool(terminated.item() if hasattr(terminated, "item") else terminated) or \
                      bool(truncated.item() if hasattr(truncated, "item") else truncated)
            
            if save_success or (is_done and success_val):
                print(f"\n✅ Saving successful trajectory ({len(trajectory)} steps)...")
                transitions.extend(trajectory)
                success_count += 1
                pbar.update(1)
                trajectory = []
                obs, info = env.reset()
            elif manual_reset or is_done:
                if is_done: print("\n🏁 Episode truncated/failed. Resetting...")
                trajectory = []
                obs, info = env.reset()
                
    except KeyboardInterrupt: pass
    finally:
        if success_count > 0:
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            file_name = f"{demo_dir}/maniskill_peg_insertion_{success_count}_demos_{timestamp}.pkl"
            with open(file_name, "wb") as f:
                pkl.dump(transitions, f)
            print(f"\n💾 Saved {success_count} demos to {file_name}")
        
        env.close()
        pygame.quit()

if __name__ == "__main__":
    main()
