import argparse
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import gymnasium as gym
from stable_baselines3 import PPO

# Environments
from go1_mujoco_env import Go1MujocoEnv as WalkEnv
from go1_mujoco_env_trot1 import Go1MujocoEnv as TrotEnv
from go1_mujoco_env_trot3 import Go1MujocoEnv as GallopEnv

MODEL_DIR = "models"
LOG_DIR = "logs"

# Fixed: Changed from 48 to 50 to match Go1 observation size
COMMON_OBS_DIM = 50

# =========================
# 🔧 ENSEMBLE OBSERVATION PREPARATION
# =========================
def prepare_ensemble_observation(obs, gait_condition, velocity=None):
    """Observation preparation for ensemble model with velocity context"""
    obs = np.array(obs).flatten()
    
    # Standardize observation size
    if len(obs) < COMMON_OBS_DIM:
        padded = np.zeros(COMMON_OBS_DIM)
        padded[:len(obs)] = obs
        obs = padded
    elif len(obs) > COMMON_OBS_DIM:
        obs = obs[:COMMON_OBS_DIM]
    
    # Extract velocity if available (assuming velocity is first 3 values)
    if velocity is None and len(obs) >= 3:
        velocity = obs[:3]
    elif velocity is None:
        velocity = np.zeros(3)
    
    # Create gait context features
    gait_sinusoidal = np.array([
        np.sin(gait_condition * np.pi / 2),
        np.cos(gait_condition * np.pi / 2),
        gait_condition / 2.0
    ])
    
    # Combine features
    full_obs = np.concatenate([
        obs,
        velocity,
        gait_sinusoidal,
        np.array([gait_condition / 2.0])  # Normalized gait
    ])
    
    return full_obs.astype(np.float32)


# =========================
# 📦 ENSEMBLE DATASET
# =========================
class EnsembleDataset(Dataset):
    def __init__(self, expert_data_dict):
        self.observations = []
        self.actions = []
        self.gait_weights = []  # Weighting for each expert
        
        # Process data from each expert
        for gait_idx, data_list in expert_data_dict.items():
            for obs, action in data_list:
                self.observations.append(obs.astype(np.float32))
                self.actions.append(action.astype(np.float32))
                
                # Create gait weight vector (one-hot like with small noise)
                weight = np.zeros(3)
                weight[gait_idx] = 1.0
                # Add small weights to neighboring gaits for smoother transitions
                if gait_idx > 0:
                    weight[gait_idx - 1] = 0.1
                if gait_idx < 2:
                    weight[gait_idx + 1] = 0.1
                weight = weight / weight.sum()  # Normalize
                self.gait_weights.append(weight.astype(np.float32))
        
        print(f"[ENSEMBLE DATASET] Total samples: {len(self.observations)}")
        if len(self.observations) > 0:
            print(f"  Observation shape: {self.observations[0].shape}")
            print(f"  Action shape: {self.actions[0].shape}")
            print(f"  Gait weight shape: {self.gait_weights[0].shape}")
    
    def __len__(self):
        return len(self.observations)
    
    def __getitem__(self, idx):
        return self.observations[idx], self.actions[idx], self.gait_weights[idx]


# =========================
# 🎥 COLLECT ENSEMBLE DATA
# =========================
def collect_ensemble_data(expert_paths, episodes_per_gait=25, steps_per_episode=400):
    """Collect data for ensemble training"""
    expert_data = {0: [], 1: [], 2: []}  # gait_idx -> list of (obs, action)
    
    for gait_idx, expert_path in enumerate(expert_paths):
        print(f"\n{'='*60}")
        print(f"Collecting ensemble data for gait {gait_idx}")
        print(f"{'='*60}")
        
        if not os.path.exists(expert_path):
            print(f"❌ Expert not found: {expert_path}")
            continue
        
        try:
            expert = PPO.load(expert_path)
            print(f"✅ Expert loaded")
            
            # Get expert's expected observation dimension
            expert_obs_dim = expert.observation_space.shape[0]
            print(f"📏 Expert expects observation dimension: {expert_obs_dim}")
            
            if gait_idx == 0:
                env = WalkEnv(ctrl_type="position")
            elif gait_idx == 1:
                env = TrotEnv(ctrl_type="position")
            else:
                env = GallopEnv(ctrl_type="position")
            
            for episode in range(episodes_per_gait):
                obs, _ = env.reset()
                
                for step in range(steps_per_episode):
                    # FIX: Adapt observation to expert's expected dimension
                    expert_obs = obs
                    
                    if len(expert_obs) != expert_obs_dim:
                        if len(expert_obs) < expert_obs_dim:
                            # Pad with zeros
                            padded = np.zeros(expert_obs_dim)
                            padded[:len(expert_obs)] = expert_obs
                            expert_obs = padded
                        else:
                            # Truncate to expert dimension
                            expert_obs = expert_obs[:expert_obs_dim]
                    
                    try:
                        action, _ = expert.predict(expert_obs, deterministic=True)
                    except Exception as e:
                        print(f"❌ Error predicting action: {e}")
                        # Fallback: try with just first expert_obs_dim elements
                        action, _ = expert.predict(obs[:expert_obs_dim], deterministic=True)
                    
                    # Prepare observation for our distilled model (using full 50-dim observation)
                    conditioned_obs = prepare_ensemble_observation(obs, gait_idx)
                    
                    # Store data
                    expert_data[gait_idx].append((conditioned_obs, action))
                    
                    # Step environment
                    obs, reward, terminated, truncated, _ = env.step(action)
                    
                    if terminated or truncated:
                        break
                
                print(f"  Episode {episode+1}: {min(steps_per_episode, step+1)} steps")
                
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    print(f"\n{'='*60}")
    print(f"✅ Ensemble data collection complete!")
    total_samples = 0
    for gait_idx in [0, 1, 2]:
        samples = len(expert_data[gait_idx])
        total_samples += samples
        print(f"  Gait {gait_idx}: {samples} samples")
    print(f"  Total: {total_samples} samples")
    print(f"{'='*60}")
    
    return expert_data


# =========================
# 🧠 ENSEMBLE NEURAL NETWORK
# =========================
class EnsembleGaitPolicy(nn.Module):
    """Ensemble model with multiple expert heads and adaptive blending"""
    def __init__(self, input_dim, output_dim):
        super().__init__()
        
        # Shared feature extractor
        self.shared_net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh()
        )
        
        # Expert-specific heads
        self.walk_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, output_dim)
        )
        
        self.trot_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, output_dim)
        )
        
        self.gallop_head = nn.Sequential(
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, output_dim)
        )
        
        # Fixed: Changed from 128+3 to 128+4 to match gait_info dimension
        self.blender = nn.Sequential(
            nn.Linear(128 + 4, 64),  # +4 for gait condition (sinusoidal + normalized)
            nn.Tanh(),
            nn.Linear(64, 3),
            nn.Softmax(dim=1)  # Output weights for each expert
        )
    
    def forward(self, x, gait_weights=None):
        # Calculate expected input dimension
        expected_dim = COMMON_OBS_DIM + 3 + 3 + 1  # obs + velocity + gait_sinusoidal + normalized_gait
        
        # Ensure input has correct dimension
        if x.shape[1] != expected_dim:
            # Pad or truncate if necessary
            if x.shape[1] < expected_dim:
                pad_size = expected_dim - x.shape[1]
                padding = torch.zeros(x.shape[0], pad_size).to(x.device)
                x = torch.cat([x, padding], dim=1)
            else:
                x = x[:, :expected_dim]
        
        # Extract shared features
        shared_features = self.shared_net(x)
        
        # Get expert predictions
        walk_action = self.walk_head(shared_features)
        trot_action = self.trot_head(shared_features)
        gallop_action = self.gallop_head(shared_features)
        
        # Stack expert actions
        expert_actions = torch.stack([walk_action, trot_action, gallop_action], dim=1)
        
        # Extract gait condition from input (last 4 values: velocity + gait_sinusoidal + gait)
        gait_info = x[:, -4:]  # Last 4 features contain gait info
        
        # Adaptive blending
        blender_input = torch.cat([shared_features, gait_info], dim=1)
        blend_weights = self.blender(blender_input)
        
        # If gait weights are provided (during training), use them
        if gait_weights is not None:
            # Blend between provided weights and learned weights
            final_weights = 0.7 * gait_weights + 0.3 * blend_weights
        else:
            final_weights = blend_weights
        
        # Apply blending
        final_actions = torch.sum(expert_actions * final_weights.unsqueeze(2), dim=1)
        
        return final_actions, blend_weights, expert_actions


# =========================
# 🏋️ ENSEMBLE TRAINING
# =========================
def train_ensemble_distillation(expert_data, epochs=150, batch_size=128, lr=1e-3):
    """Train ensemble model with multiple experts"""
    print(f"\n{'='*60}")
    print("TRAINING ENSEMBLE MODEL")
    print(f"{'='*60}")
    
    # Create dataset
    dataset = EnsembleDataset(expert_data)
    
    if len(dataset) == 0:
        print("❌ No data in dataset!")
        return None
    
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Get model dimensions
    sample_obs, sample_action, sample_weights = dataset[0]
    input_dim = len(sample_obs)
    output_dim = len(sample_action)
    
    print(f"\n[INFO] Input dimension: {input_dim}")
    print(f"[INFO] Output dimension: {output_dim}")
    print(f"[INFO] Expected input dimension: {COMMON_OBS_DIM + 3 + 3 + 1}")
    
    # Create model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EnsembleGaitPolicy(input_dim, output_dim).to(device)
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
    
    best_loss = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_blend_loss = 0.0
        num_batches = 0
        
        for obs_batch, act_batch, weight_batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            obs_batch = obs_batch.to(device).float()
            act_batch = act_batch.to(device).float()
            weight_batch = weight_batch.to(device).float()
            
            # Forward pass
            pred_actions, blend_weights, expert_actions = model(obs_batch, weight_batch)
            
            # Action prediction loss
            action_loss = F.mse_loss(pred_actions, act_batch)
            
            # Blend consistency loss (encourage blending to match provided weights)
            blend_loss = F.mse_loss(blend_weights, weight_batch)
            
            # Expert specialization loss (encourage each expert to be good at its gait)
            expert_loss = 0.0
            for i in range(3):
                # Select samples where this gait is dominant
                mask = (weight_batch[:, i] > 0.7).float()
                if mask.sum() > 0:
                    expert_pred = expert_actions[:, i, :]
                    # Only compute loss on masked samples
                    expert_loss += F.mse_loss(expert_pred[mask.bool()], 
                                            act_batch[mask.bool()])
            
            # Total loss
            total_batch_loss = action_loss + 0.1 * blend_loss + 0.05 * expert_loss
            
            # Backward pass
            optimizer.zero_grad()
            total_batch_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += action_loss.item()
            total_blend_loss += blend_loss.item()
            num_batches += 1
        
        if num_batches > 0:
            avg_loss = total_loss / num_batches
            avg_blend_loss = total_blend_loss / num_batches
        else:
            avg_loss = 0.0
            avg_blend_loss = 0.0
        
        # Update scheduler
        scheduler.step(avg_loss)
        
        print(f"\n[Epoch {epoch+1}/{epochs}]")
        print(f"  Action Loss: {avg_loss:.6f}")
        print(f"  Blend Loss:  {avg_blend_loss:.6f}")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f"{MODEL_DIR}/best_ensemble_model.pth")
            print(f"  ✅ Saved new best model (loss: {best_loss:.6f})")
        
        # Test every 15 epochs
        if (epoch + 1) % 15 == 0:
            test_ensemble_model(model, device)
    
    print(f"\n{'='*60}")
    print(f"ENSEMBLE TRAINING COMPLETE!")
    print(f"Best loss: {best_loss:.6f}")
    print(f"{'='*60}")
    
    return model


def test_ensemble_model(model, device, num_tests=2):
    """Test ensemble model"""
    print(f"\n[TESTING ENSEMBLE MODEL]")
    
    for gait_idx in [0, 1, 2]:
        print(f"\n  Testing gait {gait_idx}:")
        
        if gait_idx == 0:
            env = WalkEnv(ctrl_type="position")
        elif gait_idx == 1:
            env = TrotEnv(ctrl_type="position")
        else:
            env = GallopEnv(ctrl_type="position")
        
        total_steps = 0
        
        for test_ep in range(num_tests):
            obs, _ = env.reset()
            steps = 0
            max_steps = 250
            
            for _ in range(max_steps):
                # Prepare observation
                conditioned_obs = prepare_ensemble_observation(obs, gait_idx)
                
                # Get action from model
                with torch.no_grad():
                    obs_tensor = torch.tensor(conditioned_obs).unsqueeze(0).to(device).float()
                    action, blend_weights, _ = model(obs_tensor)
                    action = action.cpu().numpy()[0]
                    weights = blend_weights.cpu().numpy()[0]
                
                # Step environment
                obs, reward, terminated, truncated, info = env.step(action)
                steps += 1
                
                if steps % 50 == 0:
                    print(f"    Step {steps}: Weights={weights}")
                
                if terminated or truncated:
                    break
            
            total_steps += steps
            print(f"    Episode {test_ep+1}: {steps} steps")
        
        if num_tests > 0:
            print(f"    Average: {total_steps/num_tests:.1f} steps")


# =========================
# 🎮 ENSEMBLE TEST WITH ADAPTIVE BLENDING
# =========================
def test_ensemble_with_adaptation(model_path, ctrl_type="position", num_episodes=3):
    """Test ensemble model with adaptive blending during transitions"""
    print(f"\n{'='*60}")
    print("ENSEMBLE ADAPTIVE BLENDING TEST")
    print(f"{'='*60}")
    print("\n🎮 CONTROLS:")
    print("  ',' (comma) -> WALK")
    print("  '.' (period) -> TROT")
    print("  '/' (slash) -> GALLOP")
    print("  'q' -> QUIT")
    print("\n💡 This version uses adaptive blending between experts")
    print(f"\nLoading model from: {model_path}")
    
    try:
        import keyboard
    except ImportError:
        print("❌ Please install: pip install keyboard")
        return
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        return
    
    # Model dimensions - fixed calculation
    input_dim = COMMON_OBS_DIM + 3 + 3 + 1  # obs + velocity + gait_sinusoidal + normalized_gait
    output_dim = 12
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EnsembleGaitPolicy(input_dim, output_dim).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
    except:
        # If loading fails, create new model with correct dimensions
        print("⚠️  Could not load model weights, creating new model")
        model = EnsembleGaitPolicy(input_dim, output_dim).to(device)
    
    model.eval()
    
    print(f"✅ Ensemble model loaded (Input: {input_dim}, Output: {output_dim})")
    
    for episode in range(num_episodes):
        print(f"\n[Episode {episode+1}/{num_episodes}]")
        print("Press any key to start...")
        keyboard.read_key()
        
        env = WalkEnv(ctrl_type=ctrl_type, render_mode="human")
        obs, _ = env.reset()
        
        current_gait = 0
        steps = 0
        max_steps = 1200
        
        # Transition state tracking
        transition_active = False
        transition_start_step = 0
        target_gait = current_gait
        
        print(f"Starting episode with WALK gait...")
        
        while steps < max_steps:
            # Check for gait change requests
            gait_changed = False
            new_gait = current_gait
            
            if keyboard.is_pressed(','):  # Walk
                new_gait = 0
                if new_gait != current_gait:
                    gait_changed = True
            elif keyboard.is_pressed('.'):  # Trot
                new_gait = 1
                if new_gait != current_gait:
                    gait_changed = True
            elif keyboard.is_pressed('/'):  # Gallop
                new_gait = 2
                if new_gait != current_gait:
                    gait_changed = True
            elif keyboard.is_pressed('q'):  # Quit
                print("\nQuitting...")
                env.close()
                return
            
            # Handle gait transitions
            if gait_changed:
                if not transition_active:
                    print(f"[TRANSITION START] {current_gait} -> {new_gait}")
                    transition_active = True
                    transition_start_step = steps
                    target_gait = new_gait
                    time.sleep(0.3)  # Debounce
            
            # Smooth transition over 50 steps
            if transition_active:
                transition_progress = (steps - transition_start_step) / 50.0
                transition_progress = np.clip(transition_progress, 0.0, 1.0)
                
                if transition_progress >= 1.0:
                    # Transition complete
                    current_gait = target_gait
                    transition_active = False
                    print(f"[TRANSITION COMPLETE] Now in gait {current_gait}")
            
            # Interpolate gait condition during transition
            if transition_active:
                # Linear interpolation between current and target gait
                interpolated_gait = current_gait + (target_gait - current_gait) * transition_progress
                effective_gait = interpolated_gait
            else:
                effective_gait = current_gait
            
            # Prepare observation
            conditioned_obs = prepare_ensemble_observation(obs, effective_gait)
            
            # Get action from model
            with torch.no_grad():
                obs_tensor = torch.tensor(conditioned_obs).unsqueeze(0).to(device).float()
                action, blend_weights, _ = model(obs_tensor)
                action = action.cpu().numpy()[0]
                weights = blend_weights.cpu().numpy()[0]
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            steps += 1
            
            # Print progress every 50 steps
            if steps % 50 == 0:
                if transition_active:
                    print(f"  Step {steps}: Transition {transition_progress:.2f}, Weights={weights}")
                else:
                    print(f"  Step {steps}: Gait={current_gait}, Weights={weights}")
            
            # Check termination
            if terminated or truncated:
                print(f"  Episode ended at step {steps}")
                break
        
        env.close()
        print(f"Episode {episode+1} complete ({steps} steps)")
    
    print(f"\n{'='*60}")
    print("ENSEMBLE TESTING COMPLETE")
    print(f"{'='*60}")


# =========================
# 🚀 MAIN FUNCTION WITH EXPERT DIAGNOSTICS
# =========================
def main():
    parser = argparse.ArgumentParser(description="Ensemble Gait Distillation")
    
    parser.add_argument("--mode", required=True, choices=["distill", "test"])
    
    # Expert paths
    parser.add_argument("--walk_path", type=str, 
                       default="MODEL/WALKING/best_model.zip",
                       help="Path to walk expert")
    
    parser.add_argument("--trot_path", type=str,
                       default="MODEL/TROT/best_model.zip",
                       help="Path to trot expert")
    
    parser.add_argument("--gallop_path", type=str,
                       default="MODEL/GALLOP/best_model.zip",
                       help="Path to gallop expert")
    
    # Training parameters
    parser.add_argument("--episodes", type=int, default=25,
                       help="Episodes per gait")
    
    parser.add_argument("--epochs", type=int, default=150,
                       help="Training epochs")
    
    parser.add_argument("--batch_size", type=int, default=128,
                       help="Batch size")
    
    parser.add_argument("--lr", type=float, default=1e-3,
                       help="Learning rate")
    
    # Testing parameters
    parser.add_argument("--model_path", type=str,
                       help="Path to distilled model (.pth file)")
    
    parser.add_argument("--test_episodes", type=int, default=3,
                       help="Number of test episodes")
    
    parser.add_argument("--ctrl_type", default="position",
                       choices=["position", "torque"])
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    
    # Run selected mode
    if args.mode == "distill":
        print(f"\n{'='*60}")
        print("ENSEMBLE GAIT DISTILLATION")
        print(f"{'='*60}")
        
        # Expert paths
        expert_paths = [
            args.walk_path,
            args.trot_path,
            args.gallop_path
        ]
        
        # Check expert models first
        print(f"\n[0/3] Checking expert models...")
        for i, path in enumerate(expert_paths):
            if os.path.exists(path):
                try:
                    expert = PPO.load(path)
                    obs_dim = expert.observation_space.shape[0]
                    act_dim = expert.action_space.shape[0]
                    print(f"✅ Expert {i}: obs_dim={obs_dim}, act_dim={act_dim}")
                except Exception as e:
                    print(f"❌ Failed to load expert {i}: {e}")
            else:
                print(f"❌ Expert {i} not found: {path}")
        
        # Check if experts exist
        for i, path in enumerate(expert_paths):
            if not os.path.exists(path):
                print(f"❌ Expert {i} not found: {path}")
                return
        
        # Collect data
        print(f"\n[1/3] Collecting ensemble data...")
        expert_data = collect_ensemble_data(
            expert_paths=expert_paths,
            episodes_per_gait=args.episodes,
            steps_per_episode=400
        )
        
        total_samples = sum(len(data) for data in expert_data.values())
        if total_samples == 0:
            print("❌ No data collected!")
            return
        
        # Train model
        print(f"\n[2/3] Training ensemble model...")
        config = {
            "episodes_per_gait": args.episodes,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr
        }
        
        model = train_ensemble_distillation(
            expert_data=expert_data,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr
        )
        
        if model is None:
            print("❌ Model training failed!")
            return
        
        # Save model
        print(f"\n[3/3] Saving ensemble model...")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        save_dir = f"{MODEL_DIR}/ensemble_distilled_{timestamp}"
        os.makedirs(save_dir, exist_ok=True)
        
        torch.save(model.state_dict(), f"{save_dir}/ensemble_model.pth")
        
        # Save configuration
        import json
        config_data = {
            "expert_paths": expert_paths,
            "training_config": config,
            "architecture": "EnsembleGaitPolicy",
            "input_dim": COMMON_OBS_DIM + 3 + 3 + 1,
            "output_dim": 12,
            "common_obs_dim": COMMON_OBS_DIM
        }
        
        with open(f"{save_dir}/config.json", 'w') as f:
            json.dump(config_data, f, indent=2)
        
        print(f"\n{'='*60}")
        print(f"✅ ENSEMBLE DISTILLATION COMPLETE!")
        print(f"Model saved in: {save_dir}")
        print(f"\nTo test with adaptive blending:")
        print(f'  python solution2_fixed.py --mode test --model_path "{save_dir}/ensemble_model.pth"')
        print(f"{'='*60}")
    
    elif args.mode == "test":
        if not args.model_path:
            print("❌ Please provide --model_path for testing")
            return
        
        test_ensemble_with_adaptation(
            model_path=args.model_path,
            ctrl_type=args.ctrl_type,
            num_episodes=args.test_episodes
        )


if __name__ == "__main__":
    main()