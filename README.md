# Deep Reinforcement Learning Across Atari and MuJoCo Environments

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.7.0-24476B) ![Gymnasium](https://img.shields.io/badge/Gymnasium-RL-287C91) ![MuJoCo](https://img.shields.io/badge/MuJoCo-Continuous_Control-52677D) ![Atari](https://img.shields.io/badge/Atari-Visual_Control-52677D)

An experimental study of deep reinforcement learning across discrete visual-control and continuous locomotion environments, examining algorithm selection, reward structure, training stability, and evaluation pipeline consistency.

**5 environments · 3 algorithms · 10M+ training timesteps · ~14 hours of training**

## Overview

This project explores how reinforcement learning algorithms behave under different observation spaces, action spaces, and reward structures. I implemented and evaluated Deep Q-Networks (DQN), Proximal Policy Optimization (PPO), and Advantage Actor-Critic (A2C) using Stable-Baselines3.

The experiments cover three Atari games and two MuJoCo locomotion tasks. Beyond achieving task-specific performance targets, the project investigates training instability in Riverraid and a preprocessing mismatch that initially prevented successful Breakout evaluation.

## Agent Demonstrations

Representative screenshots from the reinforcement learning experiments across Atari and MuJoCo environments.

| Freeway — DQN | Riverraid — PPO |
|:---:|:---:|
| <img src="assets/freeway.png" width="300"> | <img src="assets/riverraid.png" width="300"> |
| **Reported score: 22.0** | **Reported score: 4,780** |
| Traffic navigation and lane crossing | Navigation, obstacle avoidance, and resource management |

| Breakout — PPO | Walker2d — PPO |
|:---:|:---:|
| <img src="assets/breakout.png" width="300"> | <img src="assets/walker2d.png" width="300"> |
| **Reported score: ~45.0** | **Reported score: 3,594.46** |
| Visual control and delayed rewards | Bipedal locomotion and balance |

*Scores are reported experimental results from the project report.*

### Trained Agent Video Demonstrations

The following recordings demonstrate trained PPO agents
in two distinct reinforcement learning environments.

#### Breakout — Discrete Visual Control

PPO agent demonstrating paddle control and brick clearing.

https://github.com/user-attachments/assets/6fa2fb2f-4806-43c8-bdbe-4a3f11f4c319

#### Walker2d — Continuous Locomotion

PPO agent demonstrating bipedal locomotion, balance,
and forward movement.

https://github.com/user-attachments/assets/9ced4c1b-934f-4a27-a44e-1f1eed86fc7f

## Experimental results

| Environment | Domain | Algorithm | Reported score | Project target |
|:--|:--|:--|--:|:--|
| Freeway | Atari | DQN | 22.0 | 5 points |
| Riverraid | Atari | PPO | 4,780 | 2,500 points |
| Breakout | Atari | PPO | ~45.0 | 10 points |
| HalfCheetah | MuJoCo | PPO | 1,695 | Forward motion |
| Walker2d | MuJoCo | PPO | 3,594.46 | Forward motion |

All five final agents met their respective project targets. Scores are reported validation results from the project report; they are not standardized multi-seed benchmark averages. Scores across different environments are not directly comparable.

### Riverraid: algorithm comparison

| Algorithm | Learning approach | Reported score | Observed outcome |
|:--|:--|--:|:--|
| DQN | Off-policy, value-based | 2,400 | Unstable learning and loss of previously acquired performance |
| A2C | On-policy, actor-critic | 440 | High variance |
| PPO | On-policy, actor-critic | **4,780** | More stable training in the reported experiments |

PPO was the only tested algorithm to exceed the 2,500-point project target, achieving approximately 1.91 times that target. This comparison describes the reported experimental runs, rather than establishing a general ranking of RL algorithms.

## Methodology

### Discrete visual control: Atari

The Atari experiments use convolutional policies to process image observations. Freeway establishes a DQN baseline, Riverraid examines algorithm stability in a frequent-reward setting, and Breakout investigates learning under delayed and relatively sparse rewards.

### Continuous control: MuJoCo

HalfCheetah and Walker2d use PPO with multilayer perceptron policies to process state vectors and produce continuous actions. The PPO setup uses on-policy rollouts, generalized advantage estimation (GAE), and clipped policy updates. The HalfCheetah configuration was also applied to Walker2d, which introduces additional balance requirements.

### Reported training configurations

| Parameter | Freeway | HalfCheetah | Walker2d |
|:--|:--|:--|:--|
| Algorithm | DQN | PPO | PPO |
| Policy | `CnnPolicy` | `MlpPolicy` | `MlpPolicy` |
| Learning rate | 0.0001 | 0.0003 | 0.0003 |
| Replay buffer / rollout length | 100,000 | 2,048 | 2,048 |
| Training timesteps | 500,000 | 1,000,000 | 1,000,000 |

Breakout additionally uses vectorized environments, four-frame stacking, and entropy regularization. Full hyperparameter configurations for Riverraid and Breakout are not specified in the report.

## Technical challenges and findings

### 1. Training instability in Riverraid

The initial DQN runs showed non-monotonic learning behavior and loss of previously acquired performance, which the project report interpreted as catastrophic forgetting. A2C also exhibited high variance. Switching to PPO yielded a more stable reward trajectory and a reported score of 4,780.

### 2. Diagnosing a preprocessing mismatch in Breakout

The initial validation runs produced zero points despite successful training. Investigation revealed that the training pipeline used `VecFrameStack` with four frames, whereas the validation pipeline omitted the corresponding preprocessing.

Aligning the training and validation wrappers resolved the mismatch. The corrected agent achieved approximately 45 points and demonstrated a tunneling strategy, directing the ball behind the brick wall.

The experience highlights the importance of maintaining consistent observation preprocessing between training and evaluation.

### 3. Reusing PPO configurations across locomotion tasks

The PPO configuration used for HalfCheetah was also applied to Walker2d. The latter agent achieved a reported validation score of 3,594.46 and maintained upright forward motion in the recorded validation run. This demonstrates reuse of training settings across these tasks, not transfer of learned model weights.

## Technical stack

| Component | Technology |
|:--|:--|
| Language | Python |
| RL framework | Stable-Baselines3 v2.7.0 |
| Environments | Gymnasium, Atari, MuJoCo |
| Algorithms | DQN, PPO, A2C |
| Policy architectures | CNN, MLP |
| Computing platform | Google Colab |
| Hardware | NVIDIA T4 / A100 GPUs |
| Total training | More than 10 million timesteps; approximately 14 hours |

## Scope and limitations

This was a graduate course project focused on implementation, experimentation, and debugging. The results are specific to the reported training and validation configurations. The report does not provide multi-seed uncertainty estimates, a controlled equal-budget comparison of all algorithms, or complete reproducibility settings for every experiment. No state-of-the-art or universal algorithm superiority claim is made.

## Project Report

The full technical report includes experimental methodology, training reward curves, validation results, hyperparameter configurations, and technical analysis across all five environments.

[**View Full Technical Report (PDF)**](Deep_Reinforcement_Learning_Report.pdf)

## Author

**Md Sajjad Hossain**  
M.S. in Computer Science, Prairie View A&M University  
Graduate course project: ELEG 6360 — Modern Artificial Intelligence  
Completed: November 30, 2025

[Portfolio](https://sajjhossain.github.io/) · [GitHub](https://github.com/sajjhossain)
