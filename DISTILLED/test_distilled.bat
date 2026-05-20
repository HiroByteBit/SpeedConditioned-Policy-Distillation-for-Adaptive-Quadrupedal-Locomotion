#!/bin/bash
# Test distilled policy

python advanced_distill.py \
  --mode test \
  --ctrl_type position \
  --test_episodes 5 \
  --record