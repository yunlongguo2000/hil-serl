import gymnasium as gym
import jax 
import numpy as np
import os
import sys

# Add relevant paths
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
infra_path = os.path.join(repo_root, "serl_robot_infra")
if infra_path not in sys.path:
    sys.path.append(infra_path)

from franka_env.envs.wrappers import Quat2EulerWrapper
from franka_env.envs.maniskill_env import ManiSkillEnv
from experiments.peg_insertion_maniskill.wrapper import (
    ManiSkillActionWrapper,
    ManiSkillInterventionWrapper,
)
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from experiments.config import DefaultTrainingConfig

class ManiSkillPegInsertionConfig:
    """ManiSkill specific environment configuration."""
    MAX_EPISODE_LENGTH = 1000
    REALSENSE_CAMERAS = ["base_camera"] 
    TARGET_POSE = np.array([0.5, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]) 

class TrainConfig(DefaultTrainingConfig):
    # SERL training specifics
    image_keys = ['base_camera']
    proprio_keys = ['tcp_pose', 'tcp_vel', 'gripper_pose']
    discount = 0.98
    buffer_period = 1000
    checkpoint_period = 2000
    encoder_type = "resnet-pretrained"
    setup_mode = "single-arm-fixed-gripper"
    
    def get_environment(self, fake_env=False, save_video=False, classifier=False):
        # Instantiate our custom ManiSkillEnv
        env = ManiSkillEnv(
            env_id="PegInsertionSide-v1",
            config=ManiSkillPegInsertionConfig(),
            render_mode="human" if not fake_env else "rgb_array", 
            sim_backend="cpu" if not fake_env else "gpu"
        )
        
        env = ManiSkillActionWrapper(env)
        env = ManiSkillInterventionWrapper(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)
        
        return env
