import numpy as np
import gymnasium as gym
import cv2
from scipy.spatial.transform import Rotation
from typing import Dict, Any, Tuple

try:
    import mani_skill.envs
    from mani_skill.utils.wrappers import RecordVideo
except ImportError:
    pass

def to_numpy(x):
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        return x.numpy()
    return np.array(x)

class ManiSkillEnv(gym.Env):
    """
    A wrapper for ManiSkill environments that mimics the interface of FrankaEnv.
    """
    def __init__(
        self,
        env_id: str = "PegInsertionSide-v1",
        hz: int = 10,
        config: Any = None,
        render_mode: str = "rgb_array",
        sim_backend: str = "cpu",
        **kwargs
    ):
        super().__init__()
        self.hz = hz
        self.config = config
        self.max_episode_length = config.MAX_EPISODE_LENGTH if config else 100
        
        # Initialize ManiSkill env
        # Mirroring RoboFactory's explicit shader configuration
        self.env = gym.make(
            env_id,
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pose",
            render_mode=render_mode,
            robot_uids="panda",
            max_episode_steps=self.max_episode_length,
            sim_backend=sim_backend,
            sensor_configs=dict(shader_pack="default"),
            human_render_camera_configs=dict(shader_pack="default"),
            viewer_camera_configs=dict(shader_pack="default"),
            **kwargs
        )
        
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(7,), dtype=np.float32
        )
        
        # Define observation space to match FrankaEnv
        self.observation_space = gym.spaces.Dict({
            "state": gym.spaces.Dict({
                "tcp_pose": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                "gripper_pose": gym.spaces.Box(-1, 1, shape=(1,)),
                "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
            }),
            "images": gym.spaces.Dict({
                key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
                for key in (config.REALSENSE_CAMERAS if config else ["base_camera", "hand_camera"])
            }),
        })

        self.curr_path_length = 0

    def _get_obs(self, ms_obs: Any) -> Dict:
        """Convert ManiSkill observation to FrankaEnv format."""
        # Extract state from ManiSkill Panda robot
        if isinstance(ms_obs, dict) and "agent" in ms_obs:
            agent_obs = ms_obs["agent"]
            # Extract TCP pose (position + quaternion)
            tcp_pose_raw = self.env.unwrapped.agent.tcp.pose
            # Explicitly flatten and convert to numpy to avoid dimension/device mismatch
            p = to_numpy(tcp_pose_raw.p).flatten()
            q = to_numpy(tcp_pose_raw.q).flatten()
            tcp_pose = np.concatenate([p, q])
            
            # Gripper pose (mapped to [-1, 1])
            qpos = to_numpy(self.env.unwrapped.agent.robot.get_qpos()).flatten()
            # Panda gripper is usually the last two joints
            gripper_width = qpos[-1] + qpos[-2] 
            gripper_pose = np.array([gripper_width * 20.0 - 1.0]) # Scale to approx [-1, 1]
            
            # Images
            images = {}
            if "sensor_data" in ms_obs:
                sensor_data = ms_obs["sensor_data"]
                
                # Determine camera names to use for SERL
                if self.config and hasattr(self.config, "REALSENSE_CAMERAS"):
                    if isinstance(self.config.REALSENSE_CAMERAS, dict):
                        serl_cam_names = list(self.config.REALSENSE_CAMERAS.keys())
                    else:
                        serl_cam_names = list(self.config.REALSENSE_CAMERAS)
                else:
                    serl_cam_names = ["wrist_1", "wrist_2"]

                # Handle sensor_data being a dict or a list
                if isinstance(sensor_data, dict):
                    ms_cam_names = list(sensor_data.keys())
                    for i, ms_name in enumerate(ms_cam_names):
                        if i < len(serl_cam_names):
                            serl_name = serl_cam_names[i]
                            if "rgb" in sensor_data[ms_name]:
                                rgb = to_numpy(sensor_data[ms_name]["rgb"])
                                # ManiSkill images can be [H, W, 3] or [B, H, W, 3]
                                if len(rgb.shape) == 4: rgb = rgb[0]
                                # Increase resolution for teleop visibility, fallback to 128 for training if needed later
                                images[serl_name] = cv2.resize(rgb, (512, 512))
                elif isinstance(sensor_data, list):
                    for i, cam_data in enumerate(sensor_data):
                        if i < len(serl_cam_names):
                            serl_name = serl_cam_names[i]
                            if "rgb" in cam_data:
                                rgb = to_numpy(cam_data["rgb"])
                                if len(rgb.shape) == 4: rgb = rgb[0]
                                images[serl_name] = cv2.resize(rgb, (512, 512))
                elif hasattr(sensor_data, "items"): # Generic dict-like
                    for i, (ms_name, cam_data) in enumerate(sensor_data.items()):
                        if i < len(serl_cam_names):
                            serl_name = serl_cam_names[i]
                            if "rgb" in cam_data:
                                rgb = to_numpy(cam_data["rgb"])
                                if len(rgb.shape) == 4: rgb = rgb[0]
                                images[serl_name] = cv2.resize(rgb, (512, 512))
            
            return {
                "state": {
                    "tcp_pose": tcp_pose,
                    "tcp_vel": np.zeros(6), # TODO: Extract actual velocity if needed
                    "gripper_pose": gripper_pose,
                    "tcp_force": np.zeros(3),
                    "tcp_torque": np.zeros(3),
                },
                "images": images
            }
        else:
            # Fallback for state-only or other modes
            return {
                "state": {
                    "tcp_pose": np.zeros(7),
                    "tcp_vel": np.zeros(6),
                    "gripper_pose": np.zeros(1),
                    "tcp_force": np.zeros(3),
                    "tcp_torque": np.zeros(3),
                },
                "images": {}
            }

    def reset(self, seed=None, options=None) -> Tuple[Dict, Dict]:
        self.curr_path_length = 0
        ms_obs, info = self.env.reset(seed=seed, options=options)
        obs = self._get_obs(ms_obs)
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[Dict, float, bool, bool, Dict]:
        # action is [dx, dy, dz, drot_x, drot_y, drot_z, gripper]
        # ManiSkill pd_ee_delta_pose expects 7 or 8 dims depending on setup
        ms_obs, reward, terminated, truncated, info = self.env.step(action)
        self.curr_path_length += 1
        
        obs = self._get_obs(ms_obs)
        
        # Success signal from info
        done = terminated or truncated or self.curr_path_length >= self.max_episode_length
        if "success" in info:
            done = done or info["success"]
            
        return obs, float(reward), terminated, truncated, info

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()
