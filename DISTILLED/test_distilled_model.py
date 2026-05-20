import gymnasium as gym
import numpy as np
import time
from stable_baselines3 import PPO
from go1_mujoco_env_distill import Go1MujocoEnvDistill

# Import the wrapper if needed
class GaitConditionedEnv(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        original_shape = self.observation_space.shape[0]
        low = np.append(self.observation_space.low, [-np.inf, -np.inf])
        high = np.append(self.observation_space.high, [np.inf, np.inf])
        self.observation_space = gym.spaces.Box(low=low, high=high, 
                                                shape=(original_shape + 2,))
        self.current_gait = 0
        self.time_in_gait = 0.0
        self.step_counter = 0
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.step_counter += 1
        self.time_in_gait += self.env.dt
        
        # Add gait info
        norm_time = self.time_in_gait / 10.0
        conditioned_obs = np.append(obs, [self.current_gait, norm_time])
        info['current_gait'] = self.current_gait
        
        return conditioned_obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.current_gait = 0
        self.time_in_gait = 0.0
        self.step_counter = 0
        norm_time = 0.0
        conditioned_obs = np.append(obs, [self.current_gait, norm_time])
        info['current_gait'] = self.current_gait
        return conditioned_obs, info

def test_model():
    # Load environment
    env = Go1MujocoEnvDistill(
        ctrl_type="position",
        terrain_type="multi",
        render_mode="human"
    )
    
    # Wrap with gait conditioning
    env = GaitConditionedEnv(env)
    
    # Load model
    model_path = "distilled_models/distilled_20260109_050938/bc_model.zip"
    model = PPO.load(model_path, env=env)
    
    print(f"Testing model: {model_path}")
    print("Starting test...")
    
    obs, info = env.reset()
    done = False
    episode_reward = 0
    steps = 0
    
    gait_names = ["Walk", "Trot", "Gallop", "Multi-terrain"]
    
    while not done and steps < 1000:  # Max 1000 steps
        # Get action
        action, _ = model.predict(obs, deterministic=True)
        
        # Step
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        episode_reward += reward
        steps += 1
        
        # Print info every 50 steps
        if steps % 50 == 0:
            current_gait = info.get('current_gait', 0)
            x_pos = info.get('x_position', 0)
            print(f"Step {steps}: Gait={gait_names[current_gait]}, X={x_pos:.1f}m, Reward={reward:.3f}")
        
        # Render
        env.render()
        time.sleep(0.02)  # Slow down for visualization
    
    print(f"\nTest completed!")
    print(f"Total steps: {steps}")
    print(f"Total reward: {episode_reward:.2f}")
    print(f"Final X position: {info.get('x_position', 0):.1f}m")
    
    env.close()

if __name__ == "__main__":
    test_model()