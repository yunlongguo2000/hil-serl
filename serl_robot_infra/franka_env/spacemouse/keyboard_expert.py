import os
import sys

# --- CRITICAL ENVIRONMENT FIXES ---
system_libstdc = "/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
if os.path.exists(system_libstdc):
    os.environ["LD_PRELOAD"] = system_libstdc
os.environ["SDL_AUDIODRIVER"] = "dummy"
if os.path.exists("/usr/lib/x86_64-linux-gnu/dri"):
    os.environ["LIBGL_DRIVERS_PATH"] = "/usr/lib/x86_64-linux-gnu/dri"
os.environ["SAPIEN_NO_VULKAN_CHECK"] = "1"
# ---------------------------------

import numpy as np
import pygame
import gymnasium as gym
import cv2

# Add infra path to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
infra_path = os.path.abspath(os.path.join(current_dir, "../.."))
if infra_path not in sys.path:
    sys.path.append(infra_path)

try:
    from franka_env.envs.maniskill_env import ManiSkillEnv
except ImportError as e:
    print(f"❌ Failed to import ManiSkillEnv: {e}")
    sys.exit(1)

class KeyboardTeleop:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((900, 600))
        pygame.display.set_caption("HIL-SERL Keyboard Teleop (Accelerated Control)")
        self.font = pygame.font.SysFont("Arial", 18)
        self.big_font = pygame.font.SysFont("Arial", 24, bold=True)
        
        # Acceleration parameters
        self.min_pos_step = 0.05  # 5cm (Very precise)
        self.max_pos_step = 0.30   # 30cm (Fast moving)
        self.min_rot_step = 0.01   # ~0.5 degrees
        self.max_rot_step = 0.15   # ~8 degrees
        self.accel_rate = 0.05     # Speed increase per frame while holding
        
        # Hold counters for each axis [X, Y, Z, P, Y, R]
        self.hold_counts = np.zeros(6)
        self.is_intervening = False

    def _get_stepped_value(self, index, is_moving, is_pos=True):
        if is_moving:
            self.hold_counts[index] += 1
            base_step = self.min_pos_step if is_pos else self.min_rot_step
            max_step = self.max_pos_step if is_pos else self.max_rot_step
            # Linear acceleration: current = base * (1 + count * rate)
            step = base_step * (1.0 + self.hold_counts[index] * self.accel_rate)
            return min(step, max_step)
        else:
            self.hold_counts[index] = 0
            return 0

    def get_action(self):
        pygame.event.pump()
        keys = pygame.key.get_pressed()
        action = np.zeros(7)
        self.is_intervening = False
        
        # 1. XY Translation (X: Up/Down, Y: Left/Right)
        x_moving = keys[pygame.K_UP] or keys[pygame.K_DOWN]
        if x_moving:
            val = self._get_stepped_value(0, True, True)
            action[0] = val if keys[pygame.K_UP] else -val
            self.is_intervening = True
        else: self._get_stepped_value(0, False)

        y_moving = keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]
        if y_moving:
            val = self._get_stepped_value(1, True, True)
            action[1] = val if keys[pygame.K_LEFT] else -val
            self.is_intervening = True
        else: self._get_stepped_value(1, False)

        # 2. Z Translation (Up: LShift, Down: RShift)
        z_moving = keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]
        if z_moving:
            val = self._get_stepped_value(2, True, True)
            action[2] = val if keys[pygame.K_LSHIFT] else -val
            self.is_intervening = True
        else: self._get_stepped_value(2, False)

        # 3. RPY Rotation
        p_moving = keys[pygame.K_i] or keys[pygame.K_k]
        if p_moving:
            val = self._get_stepped_value(3, True, False)
            action[3] = val if keys[pygame.K_i] else -val
            self.is_intervening = True
        else: self._get_stepped_value(3, False)

        yaw_moving = keys[pygame.K_j] or keys[pygame.K_l]
        if yaw_moving:
            val = self._get_stepped_value(4, True, False)
            action[4] = val if keys[pygame.K_j] else -val
            self.is_intervening = True
        else: self._get_stepped_value(4, False)

        r_moving = keys[pygame.K_u] or keys[pygame.K_o]
        if r_moving:
            val = self._get_stepped_value(5, True, False)
            action[5] = val if keys[pygame.K_u] else -val
            self.is_intervening = True
        else: self._get_stepped_value(5, False)

        # 4. Gripper
        if keys[pygame.K_RCTRL]: 
            action[6] = 1.0
            self.is_intervening = True
        if keys[pygame.K_LCTRL]: 
            action[6] = -1.0
            self.is_intervening = True
        
        # 5. Management
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                return None, True
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r: return "reset", False
                if event.key == pygame.K_s: return "success", False

        return action, False

    def draw_status(self, obs, info_dict):
        self.screen.fill((30, 30, 30))
        if "images" in obs and "base_camera" in obs["images"]:
            img = obs["images"]["base_camera"]
            img_surface = pygame.surfarray.make_surface(img.swapaxes(0, 1))
            self.screen.blit(img_surface, (20, 20))
        
        if self.is_intervening:
            banner = self.big_font.render("--- INTERVENING ---", True, (255, 165, 0))
            self.screen.blit(banner, (20, 540))
        
        # Display Current Effective Step Sizes
        # We can derive these from the current hold_counts
        max_pos_hold = np.max(self.hold_counts[:3])
        max_rot_hold = np.max(self.hold_counts[3:])
        
        curr_pos_step = self.min_pos_step * (1.0 + max_pos_hold * self.accel_rate)
        curr_rot_step = self.min_rot_step * (1.0 + max_rot_hold * self.accel_rate)
        
        # Display steps in human-friendly units: cm and degrees
        step_info = f"Pos Step: {min(curr_pos_step, self.max_pos_step)*100:.2f} cm | Rot Step: {np.degrees(min(curr_rot_step, self.max_rot_step)):.1f}°"
        speed_text = self.font.render(step_info, True, (0, 191, 255))
        self.screen.blit(speed_text, (20, 570))

        y = 20
        x_start = 550
        for key, value in info_dict.items():
            color = (0, 255, 0) if key == "Success" and value == "True" else (200, 200, 200)
            text = self.font.render(f"{key}: {value}", True, color)
            self.screen.blit(text, (x_start, y))
            y += 30
        
        # On-screen keys
        y += 40
        self.screen.blit(self.font.render("Game-Style Accelerated Control", True, (255, 255, 255)), (x_start, y))
        pygame.display.flip()

def main():
    print("Initializing Environment...")
    class MockConfig:
        MAX_EPISODE_LENGTH = 5000 
        REALSENSE_CAMERAS = ["base_camera", "hand_camera"]

    env = ManiSkillEnv(env_id="PegInsertionSide-v1", config=MockConfig(), render_mode="human", sim_backend="cpu")
    teleop = KeyboardTeleop()
    obs, info = env.reset()
    
    print("\n" + "="*60)
    print("      GAME-STYLE ACCELERATED TELEOP ENABLED")
    print("="*60)
    print("💡 按住按键开始会比较慢，持续按住会逐渐加速。")
    print("   - 适用于：快速大范围移动 + 极高精度对齐")
    print("="*60 + "\n")

    done = False
    step_count = 0
    try:
        while not done:
            action, quit_flag = teleop.get_action()
            if quit_flag: break
            
            force_success = False
            if isinstance(action, str):
                if action == "reset":
                    obs, info = env.reset()
                    step_count = 0
                    continue
                elif action == "success":
                    force_success = True
                    action = np.zeros(7)
            
            obs, reward, terminated, truncated, info = env.step(action)
            step_count += 1
            env.render()
            
            success_val = info.get("success", False)
            if hasattr(success_val, "item"): success_val = success_val.item()
            success_val = bool(success_val) or force_success
            
            teleop.draw_status(obs, {
                "Steps": step_count,
                "Reward": f"{reward:.4f}",
                "Success": str(success_val),
                "Intervening": str(teleop.is_intervening)
            })
            
            is_terminated = bool(terminated.item()) if hasattr(terminated, "item") else bool(terminated)
            is_truncated = bool(truncated.item()) if hasattr(truncated, "item") else bool(truncated)
            
            if is_terminated or is_truncated or force_success:
                print(f"🏁 Episode Finished. Success: {success_val}")
                obs, info = env.reset()
                step_count = 0
                
    except KeyboardInterrupt: pass
    finally:
        env.close()
        pygame.quit()

if __name__ == "__main__":
    main()
