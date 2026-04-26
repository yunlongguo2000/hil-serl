#!/usr/bin/env python3
"""Sanity check script for ManiSkillEnv (wrapped for SERL)."""

import argparse
import sys
import os
import numpy as np

# Add the infra path to sys.path to allow importing the new env
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
infra_path = os.path.join(repo_root, "serl_robot_infra")
if infra_path not in sys.path:
    sys.path.append(infra_path)

try:
    import gymnasium as gym
    from franka_env.envs.maniskill_env import ManiSkillEnv
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("Hint: Make sure you are in the correct environment and PYTHONPATH is set.")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    print("=" * 70)
    print("SERL-ManiSkill Wrapper Sanity Check")
    print("=" * 70)

    # Mock config
    class MockConfig:
        MAX_EPISODE_LENGTH = 100
        REALSENSE_CAMERAS = ["base_camera", "hand_camera"]

    print("\n1️⃣  Creating wrapped ManiSkillEnv...")
    try:
        env = ManiSkillEnv(
            env_id="PegInsertionSide-v1",
            config=MockConfig(),
            render_mode="rgb_array" if args.render else None,
        )
        print("✅ OK")
    except Exception as e:
        print(f"❌ Failed to create env: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("2️⃣  Resetting environment...")
    try:
        obs, info = env.reset(seed=args.seed)
        print("✅ OK")
        print(f"   Obs keys: {obs.keys()}")
        print(f"   State keys: {obs['state'].keys()}")
        if "images" in obs:
            print(f"   Image keys: {obs['images'].keys()}")
    except Exception as e:
        print(f"❌ Reset failed: {e}")
        return False

    print(f"3️⃣  Action space: {env.action_space}")
    
    print(f"\n4️⃣  Running {args.steps} steps...")
    for step in range(args.steps):
        action = env.action_space.sample()
        try:
            obs, reward, terminated, truncated, info = env.step(action)
            if (step + 1) % 5 == 0:
                print(f"   Step {step + 1}/{args.steps} - Reward: {reward:.4f}")
            
            # Check if images are being returned if in RGB mode
            if args.render and "images" in obs:
                for cam_name, img in obs["images"].items():
                    if img.shape != (128, 128, 3):
                        print(f"⚠️ Warning: Image {cam_name} has wrong shape {img.shape}")
                        
        except Exception as e:
            print(f"❌ Step {step} failed: {e}")
            return False

    print("\n" + "=" * 70)
    print("✅ WRAPPER SANITY CHECK PASSED")
    print("=" * 70)

    env.close()
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
