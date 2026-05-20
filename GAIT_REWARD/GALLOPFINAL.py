from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

import mujoco

import numpy as np
from pathlib import Path


DEFAULT_CAMERA_CONFIG = {
    "azimuth": 90.0,
    "distance": 3.0,
    "elevation": -25.0,
    "lookat": np.array([0., 0., 0.]),
    "fixedcamid": 0,
    "trackbodyid": -1,
    "type": 2,
}


class Go1MujocoEnv(MujocoEnv):
    """Custom Environment that follows gym interface."""

    metadata = {
        "render_modes": [
            "human",
            "rgb_array",
            "depth_array",
        ],
    }

    def __init__(self, ctrl_type="torque", use_trot_gait=False, trot_frequency=2.5, 
                 gait_amplitude=0.5, **kwargs):
        model_path = Path(f"./unitree_go1/scene_{ctrl_type}.xml")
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
        self._max_episode_time_sec = 15.0
        self._step = 0
        self._episode_count = 0
        
        # Simplified trot gait parameters
        self.use_trot_gait = use_trot_gait
        self.trot_frequency = trot_frequency
        self.gait_amplitude = gait_amplitude
        self.trot_phase = 0.0
        
        # Leg pairs for trot
        self.diagonal_pairs = [
            [0, 3],  # FR + RL
            [1, 2]   # FL + RR
        ]
        
        # Joint indices
        self.leg_joint_indices = {
            0: [0, 1, 2],   # FR
            1: [3, 4, 5],   # FL
            2: [6, 7, 8],   # RR
            3: [9, 10, 11]  # RL
        }
        
        # MODIFIED DEFAULT POSE: Higher rear legs for better body alignment
        self.default_joint_angles = np.array([
            0.0, 0.65, -1.3,     # FR: Slightly more crouched front
            0.0, 0.65, -1.3,     # FL: Slightly more crouched front
            0.0, 0.75, -1.5,     # RR: More extended rear (higher stance)
            0.0, 0.75, -1.5      # RL: More extended rear (higher stance)
        ])
        
        # Performance tracking
        self._last_speed = 0.0
        self._speed_history = []
        self._reward_history = []

        # SIMPLIFIED REWARD STRUCTURE with POSTURE REWARD
        self.reward_weights = {
            "forward_velocity": 1.0,
            "survival": 0.05,
            "gait_symmetry": 0.1,
            "stance_consistency": 0.05,
            "body_posture": 0.3,  # NEW: Reward for good body alignment
        }
        
        # Minimal costs
        self.cost_weights = {
            "torque": 0.0001,
            "joint_limit": 0.5,
            "falling": 2.0,
            "posture_deviation": 0.2,  # NEW: Penalize poor posture
        }

        self._gravity_vector = np.array(self.model.opt.gravity)
        self._default_joint_position = np.array(self.model.key_ctrl[0])

        # Start with slow speed, increase gradually
        # ONLY CHANGE: Set lateral velocity to zero
        self._desired_velocity_min = np.array([0.3, 0.0, 0.0])  # Zero lateral, zero turning
        self._desired_velocity_max = np.array([0.3, 0.0, 0.0])  # Zero lateral, zero turning
        self._desired_velocity = self._sample_desired_vel()
        
        # Observation scaling
        self._obs_scale = {
            "linear_velocity": 1.0,
            "angular_velocity": 0.5,
            "joints_position": 1.0,
            "joints_velocity": 0.1,
        }
        self._tracking_velocity_sigma = 0.5

        # More permissive healthy ranges
        self._healthy_z_range = (0.18, 0.8)
        self._healthy_pitch_range = (-np.deg2rad(20), np.deg2rad(20))  # Tighter pitch
        self._healthy_roll_range = (-np.deg2rad(20), np.deg2rad(20))
        
        # Target body parameters for posture
        self._target_body_height = 0.35  # Target body height from ground
        self._target_pitch = 0.0  # Target pitch angle (radians)
        self._target_roll = 0.0   # Target roll angle (radians)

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
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=self._get_obs().shape, dtype=np.float64
        )

        feet_site = ["FR", "FL", "RR", "RL"]
        self._feet_site_name_to_id = {
            f: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE.value, f)
            for f in feet_site
        }

        self._main_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY.value, "trunk"
        )

    def _generate_improved_trot_action(self, base_action=None):
        """
        Improved trot generator with better body alignment
        """
        if not self.use_trot_gait:
            return base_action if base_action is not None else np.zeros(12)
        
        dt = self.dt
        self.trot_phase += 2 * np.pi * self.trot_frequency * dt
        self.trot_phase %= 2 * np.pi
        
        trot_action = np.zeros(12)
        
        # Determine which diagonal is in swing
        diagonal_1_swing = (self.trot_phase < np.pi)
        
        # MODIFIED: Different amplitudes for front vs rear legs
        front_swing_amp = self.gait_amplitude * 0.7
        front_stance_amp = self.gait_amplitude * 0.3
        rear_swing_amp = self.gait_amplitude * 0.6  # Rear legs move less
        rear_stance_amp = self.gait_amplitude * 0.5  # Rear legs provide more support
        
        for pair_idx, (leg1, leg2) in enumerate(self.diagonal_pairs):
            this_pair_swing = diagonal_1_swing if pair_idx == 0 else (not diagonal_1_swing)
            
            for leg_idx in [leg1, leg2]:
                joint_indices = self.leg_joint_indices[leg_idx]
                is_front = leg_idx in [0, 1]
                
                if this_pair_swing:
                    # Swing phase
                    if is_front:
                        trot_action[joint_indices[1]] = front_swing_amp * 0.8
                        trot_action[joint_indices[2]] = -front_swing_amp * 0.5
                    else:
                        # Rear legs: shorter, more controlled swing
                        trot_action[joint_indices[1]] = rear_swing_amp * 0.6
                        trot_action[joint_indices[2]] = -rear_swing_amp * 0.4
                else:
                    # Stance phase - MODIFIED for better support
                    if is_front:
                        trot_action[joint_indices[1]] = -front_stance_amp * 0.3
                        trot_action[joint_indices[2]] = front_stance_amp * 0.4
                    else:
                        # Rear legs: provide more vertical support
                        trot_action[joint_indices[1]] = -rear_stance_amp * 0.2
                        trot_action[joint_indices[2]] = rear_stance_amp * 0.6  # More support
        
        # Add modified default pose
        trot_action += self.default_joint_angles
        
        # ADDED: Active posture correction
        current_pitch = self.data.qpos[5]
        current_roll = self.data.qpos[4]
        
        # Pitch correction: lift rear legs if body is pitched down
        if current_pitch < -0.05:  # Body pitched down (rear low)
            for leg_idx in [2, 3]:  # Rear legs
                joint_indices = self.leg_joint_indices[leg_idx]
                trot_action[joint_indices[2]] += 0.2  # Lift rear legs
        
        # Roll correction
        roll_gain = 8.0
        for leg_idx in range(4):
            joint_indices = self.leg_joint_indices[leg_idx]
            if leg_idx in [0, 2]:  # Right legs
                trot_action[joint_indices[0]] -= current_roll * roll_gain
            else:  # Left legs
                trot_action[joint_indices[0]] += current_roll * roll_gain
        
        # Blend with RL action
        if base_action is not None:
            trot_ratio = max(0.3, 0.9 - min(1.0, self._episode_count / 10000.0))
            action = trot_ratio * trot_action + (1 - trot_ratio) * base_action
        else:
            action = trot_action
        
        return action

    @property
    def feet_contact_forces(self):
        feet_contact_forces = self.data.cfrc_ext[self._cfrc_ext_feet_indices]
        return np.linalg.norm(feet_contact_forces, axis=1)

    # REWARD FUNCTIONS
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
    def gait_symmetry_reward(self):
        if not self.use_trot_gait:
            return 0.0
            
        contact_forces = self.feet_contact_forces
        contacts = contact_forces > 1.0
        
        diagonal_1 = contacts[0] == contacts[3]
        diagonal_2 = contacts[1] == contacts[2]
        
        symmetry = 1.0 if (diagonal_1 and diagonal_2 and (contacts[0] != contacts[1])) else 0.0
        
        return symmetry

    @property
    def stance_consistency_reward(self):
        if not self.use_trot_gait:
            return 0.0
            
        contact_forces = self.feet_contact_forces
        feet_on_ground = np.sum(contact_forces > 1.0)
        
        if feet_on_ground == 2:
            return 1.0
        elif feet_on_ground in [1, 3]:
            return 0.3
        else:
            return 0.0

    # NEW: Body posture rewards
    @property
    def body_posture_reward(self):
        """Reward for good body alignment"""
        # 1. Body height reward
        body_height = self.data.qpos[2]
        height_error = abs(body_height - self._target_body_height)
        height_reward = np.exp(-height_error / 0.1)  # Within 10cm is good
        
        # 2. Pitch alignment reward
        pitch = self.data.qpos[5]
        pitch_error = abs(pitch - self._target_pitch)
        pitch_reward = np.exp(-pitch_error / 0.05)  # Within ~3 degrees
        
        # 3. Roll alignment reward
        roll = self.data.qpos[4]
        roll_error = abs(roll - self._target_roll)
        roll_reward = np.exp(-roll_error / 0.05)  # Within ~3 degrees
        
        # 4. Body levelness (combined pitch and roll)
        levelness = 1.0 - min(1.0, (abs(pitch) + abs(roll)) / 0.3)
        
        return 0.25 * height_reward + 0.25 * pitch_reward + 0.25 * roll_reward + 0.25 * levelness

    @property
    def posture_deviation_cost(self):
        """Cost for poor posture"""
        # Only penalize when posture is really bad
        pitch = abs(self.data.qpos[5])
        roll = abs(self.data.qpos[4])
        
        # Only penalize beyond reasonable bounds
        pitch_cost = max(0, pitch - 0.15)  # Only penalize > ~8.5 degrees
        roll_cost = max(0, roll - 0.15)    # Only penalize > ~8.5 degrees
        
        return (pitch_cost + roll_cost) * 0.5

    # COST FUNCTIONS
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
    def projected_gravity(self):
        w, x, y, z = self.data.qpos[3:7]
        euler_orientation = np.array(self.euler_from_quaternion(w, x, y, z))
        projected_gravity_not_normalized = (
            np.dot(self._gravity_vector, euler_orientation) * euler_orientation
        )
        if np.linalg.norm(projected_gravity_not_normalized) == 0:
            return projected_gravity_not_normalized
        else:
            return projected_gravity_not_normalized / np.linalg.norm(
                projected_gravity_not_normalized
            )

    def step(self, action):
        self._step += 1
        
        # Use improved trot generator
        if self.use_trot_gait:
            action = self._generate_improved_trot_action(action)
        
        self.do_simulation(action, self.frame_skip)

        observation = self._get_obs()
        reward, reward_info = self._calc_reward(action)
        terminated = not self.is_healthy
        truncated = self._step >= (self._max_episode_time_sec / self.dt)
        
        current_speed = np.linalg.norm(self.data.qvel[:2])
        self._last_speed = current_speed
        self._speed_history.append(current_speed)
        self._reward_history.append(reward)
        
        info = {
            "x_position": self.data.qpos[0],
            "y_position": self.data.qpos[1],
            "distance_from_origin": np.linalg.norm(self.data.qpos[0:2], ord=2),
            "current_speed": current_speed,
            "desired_speed": np.linalg.norm(self._desired_velocity[:2]),
            "body_height": self.data.qpos[2],
            "body_pitch": self.data.qpos[5],
            "body_roll": self.data.qpos[4],
            "trot_phase": self.trot_phase,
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
        symmetry_reward = (
            self.gait_symmetry_reward
            * self.reward_weights["gait_symmetry"]
        )
        stance_reward = (
            self.stance_consistency_reward
            * self.reward_weights["stance_consistency"]
        )
        posture_reward = (
            self.body_posture_reward
            * self.reward_weights["body_posture"]
        )
        
        total_reward = (
            forward_reward
            + survival_reward
            + symmetry_reward
            + stance_reward
            + posture_reward
        )
        
        # NEGATIVE COSTS
        torque_penalty = self.torque_cost * self.cost_weights["torque"]
        joint_limit_penalty = self.joint_limit_cost * self.cost_weights["joint_limit"]
        falling_penalty = self.falling_cost * self.cost_weights["falling"]
        posture_penalty = self.posture_deviation_cost * self.cost_weights["posture_deviation"]
        
        total_cost = (
            torque_penalty
            + joint_limit_penalty
            + falling_penalty
            + posture_penalty
        )
        
        # Final reward
        reward = max(0.01, total_reward - total_cost)
        
        # Debug info
        reward_info = {
            "forward_reward": forward_reward,
            "posture_reward": posture_reward,
            "survival_reward": survival_reward,
            "torque_cost": -torque_penalty,
            "posture_cost": -posture_penalty,
            "total_reward": reward,
        }

        return reward, reward_info

    def _get_obs(self):
        # Enhanced observation with posture info
        joint_pos = self.data.qpos[7:].flatten()
        joint_vel = self.data.qvel[6:]
        body_lin_vel = self.data.qvel[:3]
        body_ang_vel = self.data.qvel[3:6]
        
        # Body state
        body_height = self.data.qpos[2]
        body_pitch = self.data.qpos[5]
        body_roll = self.data.qpos[4]
        
        # Posture error
        height_error = body_height - self._target_body_height
        pitch_error = body_pitch - self._target_pitch
        roll_error = body_roll - self._target_roll
        
        # Include trot phase
        phase_info = [np.sin(self.trot_phase), np.cos(self.trot_phase)] if self.use_trot_gait else [0, 0]
        
        # Enhanced observation with posture tracking
        obs = np.concatenate([
            joint_pos * self._obs_scale["joints_position"],
            joint_vel * self._obs_scale["joints_velocity"],
            body_lin_vel * self._obs_scale["linear_velocity"],
            body_ang_vel * self._obs_scale["angular_velocity"],
            [height_error, pitch_error, roll_error],  # Posture error signals
            self._desired_velocity,
            phase_info,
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

        # Gradually increase desired speed
        speed_factor = min(1.0, self._episode_count / 5000.0)
        base_speed = 0.3 + 0.7 * speed_factor
        
        # ONLY CHANGE: Zero lateral velocity for straight walking
        self._desired_velocity = np.array([base_speed, 0.0, 0.0])
        
        self._step = 0
        self._last_action = np.zeros(12)
        self._feet_air_time = np.zeros(4)
        self._last_contacts = np.zeros(4)
        self._last_render_time = -1.0
        
        # Reset trot phase
        self.trot_phase = 0.0
        
        # Update episode count
        self._episode_count += 1

        observation = self._get_obs()

        return observation

    def _sample_desired_vel(self):
        # ONLY CHANGE: Zero lateral velocity
        speed_factor = min(1.0, self._episode_count / 5000.0)
        base_speed = 0.3 + 0.7 * speed_factor
        return np.array([base_speed, 0.0, 0.0])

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