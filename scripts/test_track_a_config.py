import os
import sys

# --- ENVIRONMENT FIXES ---
system_libstdc = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(system_libstdc):
    os.environ["LD_PRELOAD"] = system_libstdc
os.environ["SAPIEN_NO_VULKAN_CHECK"] = "1"
# -------------------------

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
    import jax
    print(f"✅ JAX Version: {jax.__version__}")
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

def main():
    print("Testing Track A Experiment Config...")
    config = TrainConfig()
    
    try:
        print("Initializing environment from config...")
        env = config.get_environment()
        print("✅ Environment initialized successfully!")
        
        obs, info = env.reset()
        print(f"✅ Reset successful.")
        print(f"   Obs keys: {obs.keys()}")
        if 'pixels' in obs:
            print(f"   Pixel keys: {obs['pixels'].keys()}")
            for k, v in obs['pixels'].items():
                print(f"   - {k} shape: {v.shape}")
        
        print(f"   Proprio shape: {obs['state'].shape}")
        
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"✅ Step successful. Reward: {reward}")
        
        env.close()
        print("\n🎉 TRACK A CONFIG TEST PASSED!")
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
