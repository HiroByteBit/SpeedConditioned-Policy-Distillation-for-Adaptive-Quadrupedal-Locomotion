#!/bin/bash
# Distillation training script

python advanced_distill.py \
  --mode train \
  --ctrl_type position \
  --walk_model "C:/Users/hirob/Downloads/quadruped-rl-locomotion-main (1)/quadruped-rl-locomotion-main/MODEL/WALKING/best_model.zip" \
  --trot_model "C:/Users/hirob/Downloads/quadruped-rl-locomotion-main (1)/quadruped-rl-locomotion-main/MODEL/TROT/best_model.zip" \
  --gallop_model "C:/Users/hirob/Downloads/quadruped-rl-locomotion-main (1)/quadruped-rl-locomotion-main/MODEL/GALLOP/best_model.zip" \
  --multi_model "C:/Users/hirob/Downloads/quadruped-rl-locomotion-main (1)/quadruped-rl-locomotion-main/models/2026-01-08_21-14-45/best_model.zip" \
  --expert_episodes 30 \
  --bc_epochs 30 \
  --rl_timesteps 1000000 \
  --num_envs 8