import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.env_util import make_vec_env

# Import the unified environment
from go1_mujoco_env_distill import Go1MujocoEnvDistill

MODEL_DIR = "distilled_models"
LOG_DIR = "distilled_logs"


class ObservationAdapter:
    """Adapter to handle different observation dimensions across expert models."""
    
    @staticmethod
    def get_expected_dim(model_path):
        """Check what observation dimension the model expects."""
        try:
            model = PPO.load(model_path)
            # Extract observation dimension from model
            if hasattr(model, 'observation_space'):
                return model.observation_space.shape[0]
        except:
            pass
        return None
    
    @staticmethod
    def adapt_observation(obs, target_dim, source_dim):
        """Adapt observation to match target dimension."""
        if target_dim == source_dim:
            return obs
        
        # Pad or truncate as needed
        if target_dim > source_dim:
            # Pad with zeros
            pad_size = target_dim - source_dim
            padded_obs = np.concatenate([obs, np.zeros(pad_size)])
            return padded_obs
        else:
            # Truncate
            truncated_obs = obs[:target_dim]
            return truncated_obs


class GaitConditionedEnv(gym.Wrapper):
    """
    Wrapper to condition the environment with gait parameter and terrain detection.
    Condition encoding:
    0: Walk (0-10 seconds)
    1: Trot (10-20 seconds)  
    2: Gallop (20+ seconds until uneven terrain detected)
    3: Multi-terrain (when uneven terrain detected)
    """
    def __init__(self, env):
        super().__init__(env)
        # Extend observation with condition and time
        original_shape = self.observation_space.shape[0]
        low = np.append(self.observation_space.low, [-np.inf, -np.inf])
        high = np.append(self.observation_space.high, [np.inf, np.inf])
        self.observation_space = gym.spaces.Box(low=low, high=high, 
                                                shape=(original_shape + 2,))
        
        # Gait parameters
        self.current_gait = 0  # Start with walk
        self.time_in_gait = 0.0
        self.step_counter = 0
        self.gait_duration = 10.0  # seconds per gait (for walk and trot)
        
        # Terrain detection
        self.force_multi_terrain = False  # Force multi-terrain mode
        self.last_terrain_state = False
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        # Update timing
        self.step_counter += 1
        self.time_in_gait += self.env.dt
        
        # Check terrain detection from info
        terrain_uneven = info.get('terrain_uneven', False)
        
        # Only print when terrain state changes
        if terrain_uneven != self.last_terrain_state:
            self.last_terrain_state = terrain_uneven
            if terrain_uneven:
                print(f"Terrain changed to uneven at step {self.step_counter}, x={info.get('x_position', 0):.1f}m")
        
        # Automatic gait switching logic
        if not self.force_multi_terrain:
            if terrain_uneven:
                # Switch to multi-terrain gait when uneven terrain detected
                if self.current_gait != 3:
                    self.current_gait = 3
                    self.force_multi_terrain = True
                    print(f"Switching to multi-terrain gait at step {self.step_counter}")
            else:
                # Time-based gait progression
                if self.current_gait == 0 and self.time_in_gait >= self.gait_duration:
                    self.current_gait = 1  # Switch to trot
                    self.time_in_gait = 0.0
                    print(f"Switching to trot gait at step {self.step_counter}")
                elif self.current_gait == 1 and self.time_in_gait >= self.gait_duration:
                    self.current_gait = 2  # Switch to gallop
                    self.time_in_gait = 0.0
                    print(f"Switching to gallop gait at step {self.step_counter}")
                # Stay in gallop until terrain changes
        
        # Add gait condition and normalized time to observation
        norm_time = self.time_in_gait / self.gait_duration
        conditioned_obs = np.append(obs, [self.current_gait, norm_time])
        
        # Add gait info to info dict
        info['current_gait'] = self.current_gait
        info['time_in_gait'] = self.time_in_gait
        info['force_multi_terrain'] = self.force_multi_terrain
        
        return conditioned_obs, reward, terminated, truncated, info
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        
        # Reset gait parameters
        self.current_gait = 0
        self.time_in_gait = 0.0
        self.step_counter = 0
        self.force_multi_terrain = False
        self.last_terrain_state = False
        
        # Add initial condition
        norm_time = 0.0
        conditioned_obs = np.append(obs, [self.current_gait, norm_time])
        
        info['current_gait'] = self.current_gait
        info['time_in_gait'] = self.time_in_gait
        
        return conditioned_obs, info


class ExpertDataset(Dataset):
    """Dataset for expert trajectories with gait labels."""
    def __init__(self, data):
        self.obs = [d[0] for d in data]  # Already conditioned observations
        self.actions = [d[1] for d in data]
        self.gait_labels = [d[2] for d in data]  # Gait condition at each step
        
    def __len__(self):
        return len(self.obs)
    
    def __getitem__(self, idx):
        return {
            'obs': self.obs[idx],
            'act': self.actions[idx],
            'gait': self.gait_labels[idx]
        }


def collect_expert_data(experts, cond_env, num_episodes_per_expert=50, max_steps=500):
    """
    Collect trajectories from each expert with appropriate gait labeling.
    experts: list of (gait_label, expert_model, obs_adapter_fn)
    """
    data = []
    
    for gait_label, expert, adapter_fn in tqdm(experts, desc="Collecting expert data"):
        print(f"\nCollecting data for gait {gait_label}")
        
        for episode in range(num_episodes_per_expert):
            obs, _ = cond_env.reset()
            
            # Set initial gait for this expert
            cond_env.current_gait = gait_label
            cond_env.force_multi_terrain = (gait_label == 3)  # Force multi-terrain for multi-terrain expert
            
            done = False
            steps = 0
            
            while not done and steps < max_steps:
                # Get base observation (remove conditioning)
                base_obs = obs[:-2]  # Remove gait and time conditioning
                
                # Adapt observation to match expert's expected input
                if adapter_fn:
                    adapted_obs = adapter_fn(base_obs)
                else:
                    adapted_obs = base_obs
                
                # Get expert action
                action, _ = expert.predict(adapted_obs, deterministic=True)
                
                # Store with gait label
                data.append((obs.copy(), action, gait_label))
                
                # Step environment
                obs, _, terminated, truncated, _ = cond_env.step(action)
                done = terminated or truncated
                steps += 1
                
            if (episode + 1) % 10 == 0:
                print(f"  Completed {episode + 1}/{num_episodes_per_expert} episodes")
    
    print(f"\nTotal collected samples: {len(data)}")
    return data


def train_distilled_policy(args):
    """Train a distilled policy from multiple experts."""
    
    # Create observation adapters for each expert
    def create_walk_adapter(obs):
        """Adapter for walk model (trained on go1_mujoco_env.py)"""
        # Original walk env had 48 dims, our env has 49
        # Pad or truncate as needed
        if len(obs) > 48:
            return obs[:48]  # Truncate
        else:
            return np.pad(obs, (0, 48 - len(obs)), 'constant')  # Pad
    
    def create_trot_adapter(obs):
        """Adapter for trot model (trained on go1_mujoco_env_trot1.py)"""
        # Trot env had ~50 dims, our env has 49
        if len(obs) > 50:
            return obs[:50]  # Truncate
        else:
            return np.pad(obs, (0, 50 - len(obs)), 'constant')  # Pad
    
    def create_gallop_adapter(obs):
        """Adapter for gallop model (trained on go1_mujoco_env_trot3.py)"""
        # Gallop env had ~50 dims, our env has 49
        if len(obs) > 50:
            return obs[:50]  # Truncate
        else:
            return np.pad(obs, (0, 50 - len(obs)), 'constant')  # Pad
    
    def create_multi_adapter(obs):
        """Adapter for multi-terrain model (trained on go1_mujoco_env_trot3.py)"""
        # Multi-terrain env had ~50 dims, our env has 49
        if len(obs) > 50:
            return obs[:50]  # Truncate
        else:
            return np.pad(obs, (0, 50 - len(obs)), 'constant')  # Pad
    
    print("Loading expert models...")
    
    # Try to load models with custom adapters
    try:
        expert_normal = PPO.load(args.walk_model)
        expert_fast = PPO.load(args.trot_model)
        expert_gallop = PPO.load(args.gallop_model)
        expert_multi = PPO.load(args.multi_model)
    except Exception as e:
        print(f"Error loading models: {e}")
        print("Trying to load with custom environment...")
        # Try loading with custom env to bypass observation space checks
        from stable_baselines3.common.env_util import make_vec_env as make_vec_env_sb3
        dummy_env = Go1MujocoEnvDistill(ctrl_type=args.ctrl_type)
        expert_normal = PPO.load(args.walk_model, env=dummy_env)
        expert_fast = PPO.load(args.trot_model, env=dummy_env)
        expert_gallop = PPO.load(args.gallop_model, env=dummy_env)
        expert_multi = PPO.load(args.multi_model, env=dummy_env)
    
    experts = [
        (0, expert_normal, create_walk_adapter),      # Walk
        (1, expert_fast, create_trot_adapter),        # Trot
        (2, expert_gallop, create_gallop_adapter),    # Gallop
        (3, expert_multi, create_multi_adapter)       # Multi-terrain
    ]
    
    # Create conditioned environment
    print("Creating conditioned environment...")
    base_env = Go1MujocoEnvDistill(ctrl_type=args.ctrl_type, terrain_type="multi")
    cond_env = GaitConditionedEnv(base_env)
    
    # Collect expert data
    print("\nCollecting expert demonstrations...")
    expert_data = collect_expert_data(
        experts, 
        cond_env, 
        num_episodes_per_expert=args.expert_episodes,
        max_steps=1000
    )
    
    # Create dataset
    dataset = ExpertDataset(expert_data)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    
    # Create student policy
    print("\nCreating student policy...")
    student = PPO(
        "MlpPolicy", 
        cond_env, 
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    
    # Behavioral cloning phase
    print("\nStarting behavioral cloning...")
    optimizer = torch.optim.Adam(student.policy.parameters(), lr=1e-4)
    
    for epoch in range(args.bc_epochs):
        total_loss = 0
        for batch in dataloader:
            obs = torch.tensor(np.array(batch['obs']), dtype=torch.float32).to(student.device)
            act = torch.tensor(np.array(batch['act']), dtype=torch.float32).to(student.device)
            gait = torch.tensor(np.array(batch['gait']), dtype=torch.float32).to(student.device)
            
            # Get student prediction
            pred_act, _, _ = student.policy(obs)
            
            # Weighted loss based on gait (give more weight to multi-terrain)
            weights = torch.ones_like(gait)
            weights[gait == 3] = 2.0  # Double weight for multi-terrain
            
            loss = F.mse_loss(pred_act, act, reduction='none')
            loss = (loss * weights.unsqueeze(1)).mean()
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        if (epoch + 1) % 5 == 0:
            print(f"BC Epoch {epoch + 1}/{args.bc_epochs}: Loss = {total_loss/len(dataloader):.4f}")
    
    # Save intermediate model
    save_dir = f"{MODEL_DIR}/distilled_{time.strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(save_dir, exist_ok=True)
    student.save(f"{save_dir}/bc_model")
    print(f"\nBehavioral cloning completed. Model saved to: {save_dir}/bc_model.zip")
    
    # Fine-tune with RL (optional)
    if args.rl_timesteps > 0:
        print("\nFine-tuning with RL...")
        
        # Create vectorized environment for RL fine-tuning
        vec_env = make_vec_env(
            lambda: GaitConditionedEnv(Go1MujocoEnvDistill(ctrl_type=args.ctrl_type, terrain_type="multi")),
            n_envs=args.num_envs,
            seed=args.seed,
            vec_env_cls=SubprocVecEnv,
        )
        
        # Update student to use vec_env
        student.set_env(vec_env)
        
        # Fine-tune
        student.learn(
            total_timesteps=args.rl_timesteps,
            reset_num_timesteps=False,
            progress_bar=True,
            tb_log_name=f"distilled_{time.strftime('%Y%m%d_%H%M%S')}"
        )
        
        # Save final model
        student.save(f"{save_dir}/distilled_policy")
        print(f"\nRL fine-tuning completed. Model saved to: {save_dir}/distilled_policy.zip")
    else:
        # Just save the BC model as final
        student.save(f"{save_dir}/distilled_policy")
    
    return student, save_dir


def test_distilled_policy(args, model_path):
    """Test the distilled policy with automatic gait switching."""
    
    # Load environment
    env = Go1MujocoEnvDistill(
        ctrl_type=args.ctrl_type, 
        terrain_type="multi",
        render_mode="human" if not args.record else "rgb_array"
    )
    
    # Wrap with gait conditioning
    env = GaitConditionedEnv(env)
    
    if args.record:
        env = gym.wrappers.RecordVideo(
            env, 
            video_folder="distilled_recordings/",
            name_prefix=f"distilled_test_{time.strftime('%Y%m%d_%H%M%S')}"
        )
    
    # Load model
    model = PPO.load(model_path, env=env)
    
    # Test loop
    num_episodes = args.test_episodes
    results = []
    
    for episode in range(num_episodes):
        print(f"\n=== Episode {episode + 1}/{num_episodes} ===")
        
        obs, info = env.reset()
        done = False
        episode_reward = 0
        episode_steps = 0
        gait_history = []
        terrain_history = []
        
        while not done:
            # Get action
            action, _ = model.predict(obs, deterministic=True)
            
            # Step
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            
            # Track
            episode_reward += reward
            episode_steps += 1
            gait_history.append(info.get('current_gait', 0))
            terrain_history.append(info.get('terrain_uneven', False))
            
            # Render
            if not args.record:
                env.render()
            
            # Slow down for visualization
            if not args.record:
                time.sleep(0.02)
        
        # Analyze gait usage
        gait_counts = np.bincount(gait_history, minlength=4)
        gait_names = ["Walk", "Trot", "Gallop", "Multi-terrain"]
        terrain_changes = sum(1 for i in range(1, len(terrain_history)) if terrain_history[i] != terrain_history[i-1])
        
        print(f"Episode {episode + 1}:")
        print(f"  Steps: {episode_steps}, Reward: {episode_reward:.2f}")
        print(f"  Terrain changes detected: {terrain_changes}")
        print(f"  Gait usage:")
        for i, count in enumerate(gait_counts):
            if count > 0:
                percentage = (count / episode_steps) * 100
                print(f"    {gait_names[i]}: {count} steps ({percentage:.1f}%)")
        
        results.append({
            'steps': episode_steps,
            'reward': episode_reward,
            'gaits': gait_counts,
            'terrain_changes': terrain_changes
        })
    
    env.close()
    
    # Print summary
    print("\n=== Summary ===")
    avg_steps = np.mean([r['steps'] for r in results])
    avg_reward = np.mean([r['reward'] for r in results])
    print(f"Average steps: {avg_steps:.1f}")
    print(f"Average reward: {avg_reward:.2f}")
    
    # Print gait distribution
    total_steps = sum([r['steps'] for r in results])
    total_gaits = np.sum([r['gaits'] for r in results], axis=0)
    print("\nOverall gait distribution:")
    for i, count in enumerate(total_gaits):
        if count > 0:
            percentage = (count / total_steps) * 100
            print(f"  {gait_names[i]}: {count} steps ({percentage:.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Advanced Policy Distillation with Gait Switching")
    
    # Expert models
    parser.add_argument("--walk_model", type=str, required=True,
                       help="Path to walk expert model")
    parser.add_argument("--trot_model", type=str, required=True,
                       help="Path to trot expert model")
    parser.add_argument("--gallop_model", type=str, required=True,
                       help="Path to gallop expert model")
    parser.add_argument("--multi_model", type=str, required=True,
                       help="Path to multi-terrain expert model")
    
    # Training parameters
    parser.add_argument("--ctrl_type", type=str, default="position",
                       choices=["position", "torque"],
                       help="Control type")
    parser.add_argument("--expert_episodes", type=int, default=20,
                       help="Number of episodes to collect from each expert")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size for BC")
    parser.add_argument("--bc_epochs", type=int, default=25,
                       help="Behavioral cloning epochs")
    parser.add_argument("--num_envs", type=int, default=4,
                       help="Number of parallel environments for RL fine-tuning")
    parser.add_argument("--rl_timesteps", type=int, default=500000,
                       help="RL fine-tuning timesteps (0 for BC only)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # Testing parameters
    parser.add_argument("--mode", type=str, default="train",
                       choices=["train", "test"],
                       help="Mode: train or test")
    parser.add_argument("--test_model", type=str, 
                       help="Path to distilled model for testing")
    parser.add_argument("--test_episodes", type=int, default=3,
                       help="Number of test episodes")
    parser.add_argument("--record", action="store_true",
                       help="Record test episodes")
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    if args.mode == "train":
        print("Starting policy distillation...")
        model, save_dir = train_distilled_policy(args)
        
        # Test immediately after training
        print("\nTesting distilled policy...")
        test_model_path = f"{save_dir}/distilled_policy.zip"
        test_args = argparse.Namespace(
            ctrl_type=args.ctrl_type,
            test_episodes=2,
            record=False,
            test_model=test_model_path
        )
        try:
            test_distilled_policy(test_args, test_model_path)
        except Exception as e:
            print(f"Test failed: {e}")
    
    elif args.mode == "test":
        if not args.test_model:
            # Find latest model
            model_dirs = sorted([d for d in os.listdir(MODEL_DIR) if d.startswith("distilled_")])
            if model_dirs:
                latest_dir = model_dirs[-1]
                args.test_model = f"{MODEL_DIR}/{latest_dir}/distilled_policy.zip"
                print(f"Using latest model: {args.test_model}")
            else:
                raise ValueError("No distilled model found. Train first or specify --test_model")
        
        print(f"Testing model: {args.test_model}")
        test_distilled_policy(args, args.test_model)