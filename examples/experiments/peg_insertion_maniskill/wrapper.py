import gymnasium as gym
import numpy as np
import time
import os
import sys

# Add infra path
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, "../../../.."))
infra_path = os.path.join(repo_root, "serl_robot_infra")
if infra_path not in sys.path:
    sys.path.append(infra_path)

from franka_env.spacemouse.keyboard_expert import KeyboardTeleop

class ManiSkillActionWrapper(gym.ActionWrapper):
    """
    Optional: Scaling or limiting actions specifically for PegInsertion.
    For now, we pass them through but ensure dtype is float32.
    """
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(-1, 1, shape=(7,), dtype=np.float32)

    def action(self, action: np.ndarray) -> np.ndarray:
        return action.astype(np.float32)

class ManiSkillInterventionWrapper(gym.Wrapper):
    """
    The core HIL wrapper that listens to keyboard and replaces agent actions.
    This is what makes HIL-SERL work in simulation.
    """
    def __init__(self, env):
        super().__init__(env)
        self.expert = KeyboardTeleop()
        self.last_intervene_time = 0
        self.intervene_threshold = 0.5 # Stay in intervention mode for 0.5s after last key
        
    def step(self, action):
        # 1. Get action from keyboard expert
        expert_action, quit_flag = self.expert.get_action()
        
        # 2. Check if human is actually pressing something
        # We check norm of the first 6 dims (translation + rotation)
        is_human_active = expert_action is not None and \
                         not isinstance(expert_action, str) and \
                         np.linalg.norm(expert_action[:6]) > 0.0001
        
        if is_human_active:
            self.last_intervene_time = time.time()
            
        # 3. If within threshold, use human action, else use policy action
        if time.time() - self.last_intervene_time < self.intervene_threshold:
            final_action = expert_action
            is_intervened = True
        else:
            final_action = action
            is_intervened = False
            
        # 4. Execute in ManiSkill
        obs, reward, terminated, truncated, info = self.env.step(final_action)
        
        # 5. Signal to SERL that this transition was an intervention
        if is_intervened:
            info["intervene_action"] = final_action
            
        # UI Feedback via existing draw_status in KeyboardTeleop
        self.expert.draw_status(obs, {
            "Mode": "HIL-INTERVENTION" if is_intervened else "AUTONOMOUS",
            "Reward": f"{reward:.4f}",
            "Success": info.get("success", False)
        })
        
        return obs, reward, terminated, truncated, info

class ManiSkillRewardWrapper(gym.Wrapper):
    """
    Ensures rewards are formatted correctly for RLPD and handles sparse/dense conversion.
    """
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # RLPD often benefits from a small penalty for each step or specific scaling
        # For ManiSkill official tasks, 'reward' is usually dense.
        # We can pass it through or adjust it here.
        
        # Convert terminated/truncated to 'done' for standard RL loops
        # though serl_launcher usually handles this.
        
        return obs, reward, terminated, truncated, info
