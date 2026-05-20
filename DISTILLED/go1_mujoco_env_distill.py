from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv
import mujoco
import numpy as np
from pathlib import Path
import sys

DEFAULT_CAMERA_CONFIG = {
    "azimuth": 90.0,
    "distance": 3.0,
    "elevation": -25.0,
    "lookat": np.array([0., 0., 0.]),
    "fixedcamid": 0,
    "trackbodyid": -1,
    "type": 2,
}


class Go1MujocoEnvDistill(MujocoEnv):
    """Unified Environment for distillation that can detect terrain transitions."""
    
    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
    }

    def __init__(self, ctrl_type="position", terrain_type="multi", **kwargs):
        # Get the current directory and parent directory
        current_dir = Path(__file__).parent
        parent_dir = current_dir.parent
        
        # Use the correct path to the scene XML
        model_path = parent_dir / f"unitree_go1_original copy/scene_{ctrl_type}.xml"
        
        MujocoEnv.__init__(
            self,
            model_path=model_path.absolute().as_posix(),
            frame_skip=10,
            observation_space=None,
            default_camera_config=DEFAULT_CAMERA_CONFIG,
            **kwargs,
        )

        self.metadata = {
            "render_modes": [
                "human",
                "rgb_array",
                "depth_array",
            ],
            "render_fps": 60,
        }
        self._last_render_time = -1.0
        self._max_episode_time_sec = 300.0  # 5 minutes for multi-terrain
        self._step = 0
        self._episode_count = 0
        
        # For terrain detection
        self.terrain_type = terrain_type
        self.current_terrain_index = 0  # Start on flat terrain
        self.terrain_transition_steps = 0
        
        # Terrain detection thresholds
        self.terrain_change_threshold = 0.15  # Body pitch/roll variance threshold
        self.smoothness_threshold = 0.1  # Foot contact variance
        
        # Performance tracking
        self._last_speed = 0.0
        self._speed_history = []
        self._reward_history = []
        
        # Terrain awareness
        self._terrain_signals = []
        self._body_height_history = []
        self._pitch_history = []
        self._roll_history = []
        self._foot_contact_variance = []
        
        # Reward weights (balanced for multi-terrain)
        self.reward_weights = {
            "forward_velocity": 1.0,
            "survival": 0.1,
            "energy_efficiency": 0.05,
            "body_stability": 0.3,
        }
        
        self.cost_weights = {
            "torque": 0.0001,
            "joint_limit": 0.5,
            "falling": 2.0,
        }

        self._gravity_vector = np.array(self.model.opt.gravity)
        self._default_joint_position = np.array(self.model.key_ctrl[0])
        
        # Start with moderate speed
        self._desired_velocity = np.array([0.5, 0.0, 0.0])
        
        # Observation scaling
        self._obs_scale = {
            "linear_velocity": 1.0,
            "angular_velocity": 0.5,
            "joints_position": 1.0,
            "joints_velocity": 0.1,
        }
        
        # Healthy ranges
        self._healthy_z_range = (0.18, 0.8)
        self._healthy_pitch_range = (-np.deg2rad(25), np.deg2rad(25))
        self._healthy_roll_range = (-np.deg2rad(25), np.deg2rad(25))
        
        # For terrain detection - INITIALIZE THESE FIRST!
        self._buffer_size = 20  # 0.4 seconds at 50Hz
        self._body_height_buffer = []
        self._pitch_buffer = []
        self._roll_buffer = []
        self._contact_variance_buffer = []
        
        self._feet_air_time = np.zeros(4)
        self._last_contacts = np.zeros(4)
        self._cfrc_ext_feet_indices = [4, 7, 10, 13]
        self._cfrc_ext_contact_indices = [2, 3, 5, 6, 8, 9, 11, 12]
        
        # Joint limits
        dof_position_limit_multiplier = 0.9
        ctrl_range_offset = (
            0.5
            * (1 - dof_position_limit_multiplier)
            * (
                self.model.actuator_ctrlrange[:, 1]
                - self.model.actuator_ctrlrange[:, 0]
            )
        )
        self._soft_joint_range = np.copy(self.model.actuator_ctrlrange)
        self._soft_joint_range[:, 0] += ctrl_range_offset
        self._soft_joint_range[:, 1] -= ctrl_range_offset

        self._reset_noise_scale = 0.05
        self._last_action = np.zeros(12)
        self._clip_obs_threshold = 100.0
        
        # Extended observation space with terrain signals
        obs_shape = self._get_obs().shape
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float64
        )

        self._main_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY.value, "trunk"
        )

    def detect_terrain_change(self):
        """Detect if we've transitioned to uneven terrain."""
        # Check if buffer is initialized and has enough data
        if not hasattr(self, '_body_height_buffer') or len(self._body_height_buffer) < self._buffer_size:
            return False
            
        # Calculate variance in body motion
        height_var = np.var(self._body_height_buffer)
        pitch_var = np.var(self._pitch_buffer)
        roll_var = np.var(self._roll_buffer)
        
        # Calculate foot contact regularity
        if len(self._contact_variance_buffer) > 0:
            contact_var = np.mean(self._contact_variance_buffer)
        else:
            contact_var = 0
            
        # Debug: print terrain signals occasionally
        if self._step % 100 == 0 and self._step > 0:
            print(f"Terrain signals - Height var: {height_var:.3f}, Pitch var: {pitch_var:.3f}, Roll var: {roll_var:.3f}, Contact var: {contact_var:.3f}")
        
        # Check if we're on uneven terrain
        is_uneven = (
            (height_var > self.terrain_change_threshold * 0.5) or
            (pitch_var > self.terrain_change_threshold) or
            (roll_var > self.terrain_change_threshold) or
            (contact_var > self.smoothness_threshold)
        )
        
        return is_uneven

    @property
    def is_healthy(self):
        state = self.state_vector()
        min_z, max_z = self._healthy_z_range
        is_healthy = np.isfinite(state).all() and min_z <= state[2] <= max_z

        min_roll, max_roll = self._healthy_roll_range
        is_healthy = is_healthy and min_roll <= state[4] <= max_roll

        min_pitch, max_pitch = self._healthy_pitch_range
        is_healthy = is_healthy and min_pitch <= state[5] <= max_pitch

        return is_healthy

    @property
    def forward_velocity_reward(self):
        current_forward = self.data.qvel[0]
        desired_forward = self._desired_velocity[0]
        
        velocity_reward = np.clip(current_forward / max(desired_forward, 0.1), -1.0, 2.0)
        speed_match = 1.0 - min(1.0, abs(current_forward - desired_forward) / max(abs(desired_forward), 0.1))
        
        return 0.7 * velocity_reward + 0.3 * speed_match

    @property
    def survival_reward(self):
        return 1.0 if self.is_healthy else 0.0

    @property
    def body_stability_reward(self):
        """Reward for maintaining stable body pose."""
        pitch = self.data.qpos[5]
        roll = self.data.qpos[4]
        height = self.data.qpos[2]
        
        # Target values
        target_height = 0.35
        target_pitch = 0.0
        target_roll = 0.0
        
        # Calculate errors
        height_error = np.exp(-abs(height - target_height) / 0.1)
        pitch_error = np.exp(-abs(pitch - target_pitch) / 0.05)
        roll_error = np.exp(-abs(roll - target_roll) / 0.05)
        
        return (height_error + pitch_error + roll_error) / 3.0

    @property
    def energy_efficiency_reward(self):
        """Reward for efficient movement."""
        torque_cost = np.mean(np.abs(self.data.qfrc_actuator[-12:])) / 100.0
        efficiency = np.exp(-torque_cost)
        return efficiency

    @property
    def torque_cost(self):
        return np.mean(np.abs(self.data.qfrc_actuator[-12:])) / 100.0

    @property
    def joint_limit_cost(self):
        position = self.data.qpos[7:]
        lower_limit = self._soft_joint_range[:, 0]
        upper_limit = self._soft_joint_range[:, 1]
        
        lower_violation = np.maximum(lower_limit - position, 0.0)
        upper_violation = np.maximum(position - upper_limit, 0.0)
        
        return np.sum(lower_violation**2 + upper_violation**2) / 10.0

    @property
    def falling_cost(self):
        return 0.0 if self.is_healthy else 5.0

    def step(self, action):
        self._step += 1
        
        # Apply action
        self.do_simulation(action, self.frame_skip)

        # Update terrain detection buffers
        self._body_height_buffer.append(self.data.qpos[2])
        self._pitch_buffer.append(self.data.qpos[5])
        self._roll_buffer.append(self.data.qpos[4])
        
        # Calculate foot contact variance
        contact_forces = self.data.cfrc_ext[self._cfrc_ext_feet_indices]
        contact_norms = np.linalg.norm(contact_forces, axis=1)
        contact_variance = np.var(contact_norms)
        self._contact_variance_buffer.append(contact_variance)
        
        # Keep buffers at fixed size
        if len(self._body_height_buffer) > self._buffer_size:
            self._body_height_buffer.pop(0)
            self._pitch_buffer.pop(0)
            self._roll_buffer.pop(0)
            self._contact_variance_buffer.pop(0)

        observation = self._get_obs()
        reward, reward_info = self._calc_reward(action)
        
        # Only terminate if robot falls
        terminated = not self.is_healthy
        truncated = self._step >= (self._max_episode_time_sec / self.dt)
        
        # Add terrain detection to info
        info = {
            "x_position": self.data.qpos[0],
            "current_speed": np.linalg.norm(self.data.qvel[:2]),
            "body_height": self.data.qpos[2],
            "body_pitch": self.data.qpos[5],
            "body_roll": self.data.qpos[4],
            "terrain_uneven": self.detect_terrain_change(),
            **reward_info,
        }

        if self.render_mode == "human" and (self.data.time - self._last_render_time) > (
            1.0 / self.metadata["render_fps"]
        ):
            self.render()
            self._last_render_time = self.data.time

        self._last_action = action

        return observation, reward, terminated, truncated, info

    def _calc_reward(self, action):
        # POSITIVE REWARDS
        forward_reward = (
            self.forward_velocity_reward
            * self.reward_weights["forward_velocity"]
        )
        survival_reward = (
            self.survival_reward
            * self.reward_weights["survival"]
        )
        stability_reward = (
            self.body_stability_reward
            * self.reward_weights["body_stability"]
        )
        efficiency_reward = (
            self.energy_efficiency_reward
            * self.reward_weights["energy_efficiency"]
        )
        
        total_reward = (
            forward_reward
            + survival_reward
            + stability_reward
            + efficiency_reward
        )
        
        # NEGATIVE COSTS
        torque_penalty = self.torque_cost * self.cost_weights["torque"]
        joint_limit_penalty = self.joint_limit_cost * self.cost_weights["joint_limit"]
        falling_penalty = self.falling_cost * self.cost_weights["falling"]
        
        total_cost = (
            torque_penalty
            + joint_limit_penalty
            + falling_penalty
        )
        
        # Final reward
        reward = max(0.01, total_reward - total_cost)
        
        # Debug info
        reward_info = {
            "forward_reward": forward_reward,
            "stability_reward": stability_reward,
            "survival_reward": survival_reward,
            "torque_cost": -torque_penalty,
            "total_reward": reward,
        }

        return reward, reward_info

    def _get_obs(self):
        # Basic observation
        joint_pos = self.data.qpos[7:].flatten()
        joint_vel = self.data.qvel[6:]
        body_lin_vel = self.data.qvel[:3]
        body_ang_vel = self.data.qvel[3:6]
        
        # Body state
        body_height = self.data.qpos[2]
        body_pitch = self.data.qpos[5]
        body_roll = self.data.qpos[4]
        
        # Terrain signals
        terrain_uneven = 1.0 if self.detect_terrain_change() else 0.0
        
        # Enhanced observation with terrain awareness
        obs = np.concatenate([
            joint_pos * self._obs_scale["joints_position"],
            joint_vel * self._obs_scale["joints_velocity"],
            body_lin_vel * self._obs_scale["linear_velocity"],
            body_ang_vel * self._obs_scale["angular_velocity"],
            [body_height, body_pitch, body_roll],  # Body state
            self._desired_velocity,
            [terrain_uneven],  # Terrain detection signal
            self._last_action * 0.1,
        ])
        
        return np.clip(obs, -self._clip_obs_threshold, self._clip_obs_threshold)

    def reset_model(self):
        self.data.qpos[:] = self.model.key_qpos[0] + self.np_random.uniform(
            low=-self._reset_noise_scale,
            high=self._reset_noise_scale,
            size=self.model.nq,
        )
        self.data.ctrl[:] = self.model.key_ctrl[
            0
        ] + self._reset_noise_scale * self.np_random.standard_normal(
            *self.data.ctrl.shape
        )

        # Reset variables
        self._desired_velocity = np.array([0.5, 0.0, 0.0])
        self._step = 0
        self._last_action = np.zeros(12)
        self._last_render_time = -1.0
        
        # Reset terrain detection
        self._body_height_buffer = []
        self._pitch_buffer = []
        self._roll_buffer = []
        self._contact_variance_buffer = []
        
        # Update episode count
        self._episode_count += 1

        observation = self._get_obs()
        return observation

    @staticmethod
    def euler_from_quaternion(w, x, y, z):
        t0 = +2.0 * (w * x + y * z)
        t1 = +1.0 - 2.0 * (x * x + y * y)
        roll_x = np.arctan2(t0, t1)

        t2 = +2.0 * (w * y - z * x)
        t2 = +1.0 if t2 > +1.0 else t2
        t2 = -1.0 if t2 < -1.0 else t2
        pitch_y = np.arcsin(t2)

        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw_z = np.arctan2(t3, t4)

        return roll_x, pitch_y, yaw_z