Training Quadruped Locomotion using Reinforcement Learning in MuJoCo
A custom gymnasium environment for training quadruped locomotion using reinforcement learning in the MuJoCo simulator. This project implements both standard RL training and policy distillation for merging multiple expert policies into a single conditioned student policy. The environment is set up for the Unitree Go1 robot, but can be easily extended to other robots.

Features
Two Control Modes:

Direct torque control for end-to-end training

Position control with a proportional controller

Policy Distillation: Merge multiple expert policies (normal, fast, trot gaits) into a single conditioned student policy

Conditioned Environment: Student policy can be conditioned on gait parameters during inference

Real-time Gait Switching: Switch between different gaits during testing using keyboard controls

Demo Videos
Trained Model with Motor Torque Actions
https://github.com/nimazareian/quadruped-rl-locomotion/assets/28585597/262b7812-0b8f-4758-aedd-a429f743fb69

Trained Model with Position Actions and a Proportional Controller
https://github.com/nimazareian/quadruped-rl-locomotion/assets/28585597/f0eddef1-7bc4-4d7a-adc5-35e630ced5d4

Installation
bash
python -m pip install -r requirements.txt
Usage
Training a New Model
bash
python train.py --run train
Testing a Trained Model
bash
python train.py --run test --model_path <path_to_model_zip>
Example (torque control with desired velocity x=1, y=0):

bash
python train.py --run test --model_path .\models\2024-04-16_10-11-57-x=1_torque_ctrl_fixed_joint_range_5mill_iter_working_well\final_model.zip
Policy Distillation
Distill three expert policies (normal, fast, trot) into a single conditioned policy:

bash
python train.py --run distill --expert_paths normal_step.zip normal_fast.zip trot_pace.zip
Testing a Distilled Policy
Test a distilled policy with real-time gait switching:

bash
python train.py --run test --model_path <path_to_distilled_model> --is_distilled
During testing with a distilled model, use these keyboard controls to switch gaits:

, (comma): Normal gait

. (period): Fast gait

/ (forward slash): Trot gait

Command Line Arguments
text
usage: train.py [-h] --run {train,test,distill} [--run_name RUN_NAME] [--num_parallel_envs NUM_PARALLEL_ENVS]
                [--num_test_episodes NUM_TEST_EPISODES] [--record_test_episodes] [--total_timesteps TOTAL_TIMESTEPS]
                [--eval_frequency EVAL_FREQUENCY] [--model_path MODEL_PATH] [--seed SEED]
                [--ctrl_type {torque,position}] [--expert_paths EXPERT_PATHS EXPERT_PATHS EXPERT_PATHS]
                [--distill_episodes DISTILL_EPISODES] [--distill_epochs DISTILL_EPOCHS] [--is_distilled]

optional arguments:
  -h, --help            show this help message and exit
  --run {train,test,distill}
  --run_name RUN_NAME   Custom name of the run. Note that all runs are saved in the 'models' directory and have the training time prefixed.
  --num_parallel_envs NUM_PARALLEL_ENVS
                        Number of parallel environments while training
  --num_test_episodes NUM_TEST_EPISODES
                        Number of episodes to test the model
  --record_test_episodes
                        Whether to record the test episodes or not. If false, the episodes are rendered in the window.
  --total_timesteps TOTAL_TIMESTEPS
                        Number of timesteps to train the model for
  --eval_frequency EVAL_FREQUENCY
                        The frequency of evaluating the models while training
  --model_path MODEL_PATH
                        Path to the model (.zip). If passed for training, the model is used as the starting point for training. If passed for testing, the model is used for inference.
  --seed SEED
  --ctrl_type {torque,position}
                        Whether the model should control the robot using torque or position control.
  --expert_paths EXPERT_PATHS EXPERT_PATHS EXPERT_PATHS
                        Paths to the three expert models (normal_step.zip normal_fast.zip trot_pace.zip) for distillation.
  --distill_episodes DISTILL_EPISODES
                        Number of episodes to collect per expert for distillation.
  --distill_epochs DISTILL_EPOCHS
                        Number of training epochs for behavioral cloning in distillation.
  --is_distilled        Flag to indicate if the model being tested is a distilled/conditioned model.
Note
[!NOTE]
Some of the trained models in the models/ directory were trained on older version of the environment (different observation space), as a result, they may not work on the latest code on main. For the above example to work as expected, you could try running it from the following commit: 4756dee0ffe7b4e5e78a60195c47d5427998b2a6

This repository serves for education purposes and is by no mean finalized!

References
DiscoRL: Continual RL via Policy Distillation: https://hal.science/hal-02381494v1

LocoMuJoCo for imitation learning in quadrupeds: https://github.com/robfiras/loco-mujoco

General policy distillation concepts from the thesis proposal