# Preference-Calibrated Human-in-the-Loop Reinforcement Learning for Robotic Manipulation

This anonymized repository contains the codebase for a double-blind paper submission:

Preference-Calibrated Human-in-the-Loop Reinforcement Learning for Robotic Manipulation

The project focuses on human-in-the-loop reinforcement learning for robotic manipulation, including training code, robot infrastructure, experiment scripts, and analysis utilities.

## Repository Overview

- [examples](examples): training scripts, data collection utilities, and experiment entry points
- [serl_launcher](serl_launcher): learning algorithms, agent implementations, and training infrastructure
- [serl_robot_infra](serl_robot_infra): robot-side infrastructure and environment interfaces
- [octo](octo): local Octo code dependency used in this workspace
- [Gello](Gello): teleoperation and hardware-related components

## Getting Started

For environment setup, see:

- [environment.yml](environment.yml)

Hardware-specific values are intentionally not committed. Set the relevant
variables before launching an experiment:

- `A1X_URDF_PATH`, `GELLO_PORT`, and `ROS_WORKSPACE_SETUP`
- `WRIST_CAMERA_SERIAL`, `SIDE_CAMERA_SERIAL`, and `CLASSIFIER_CAMERA_SERIAL`
- `FRANKA_ROBOT_IP` and `FRANKA_GRIPPER_IP`

Task-specific launchers and run identifiers are also kept local. The generic
review-safe entry point is `examples/run_pact.sh`; configure it with `TASK`,
`ROLE`, and the optional checkpoint/demo/progress-model path variables defined
at the top of that script.

Weights & Biases is disabled by default. Keep `WANDB_MODE=disabled` during
double-blind review. If remote logging is explicitly enabled, use only a
review-safe account/entity and review the outgoing configuration first.

Run `python tools/audit_anonymity.py --show-git-metadata` before creating a
release. The source scan is automatic; Git remotes and commit authors printed
by the command require manual review.

## Status

This repository is prepared for anonymous review. Local experiment notes,
machine-specific paths, run outputs, and tracking-service identities are
intentionally excluded. Hardware identifiers and local paths must be provided
through environment variables at runtime.

## License

This project is released under the Apache 2.0 License. See [LICENSE](LICENSE) for details.
