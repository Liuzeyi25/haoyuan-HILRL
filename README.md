# Preference-Calibrated Human-in-the-Loop Reinforcement Learning for Robotic Manipulation

This repository contains the codebase for our CoRL 2026 paper submission:

Preference-Calibrated Human-in-the-Loop Reinforcement Learning for Robotic Manipulation

The project focuses on human-in-the-loop reinforcement learning for robotic manipulation, including training code, robot infrastructure, experiment scripts, and analysis utilities.

## Repository Overview

- [examples](examples): training scripts, data collection utilities, and experiment entry points
- [serl_launcher](serl_launcher): learning algorithms, agent implementations, and training infrastructure
- [serl_robot_infra](serl_robot_infra): robot-side infrastructure and environment interfaces
- [octo](octo): local Octo code dependency used in this workspace
- [scripts](scripts): standalone utilities for evaluation and data processing
- [Gello](Gello): teleoperation and hardware-related components

## Getting Started

For environment setup and experiment details, see the following files:

- [environment.yml](environment.yml)
- [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md)
- [HIL_SERL_IMPLEMENTATION_GUIDE.md](HIL_SERL_IMPLEMENTATION_GUIDE.md)
- [HGDAGGER_GUIDE.md](HGDAGGER_GUIDE.md)
- [TROUBLESHOOTING_A1X.md](TROUBLESHOOTING_A1X.md)

## Status

This repository is an active research codebase prepared for the CoRL 2026 submission. Some components are experimental and may depend on specific hardware, local datasets, or internal runtime settings.

## License

This project is released under the Apache 2.0 License. See [LICENSE](LICENSE) for details.

