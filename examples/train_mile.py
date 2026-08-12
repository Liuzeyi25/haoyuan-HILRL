#!/usr/bin/env python3
"""Round-based real-robot MILE runner for A1X.

This is intentionally a *single process* program.  In MILE, a rollout round
must be collected with a frozen policy, then the accumulated mixed-control
dataset is trained for a fixed number of epochs.  The asynchronous actor /
learner topology used by RLPD would otherwise mix policy versions inside one
MILE collection round.

Lifecycle
---------
1. Validate exactly 20 demonstration trajectories and BC-pretrain pi_theta^0.
2. Copy pi_theta^0 parameters to the independent pi_hat_xi^0; reset Adam.
3. Repeat six rounds: collect three human-intervention rollouts, append every
   step (nu=0 and nu=1), then train the full aggregated online dataset for 500
   epochs.

The runner writes a checkpoint and raw rollout pickle after every completed
round.  Restarting the same --checkpoint_path resumes at a round boundary and
reconstructs the online MILE buffer from those raw rollouts.
"""

from __future__ import annotations

import copy
import glob
import hashlib
import json
import math
import os
import pickle as pkl
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import jax
import numpy as np
from absl import app, flags
from flax import config as flax_config
from flax.training import checkpoints
from gymnasium.wrappers import RecordEpisodeStatistics

flax_config.update("flax_use_orbax_checkpointing", False)

from experiments.mappings import CONFIG_MAPPING
from serl_launcher.agents.continuous.mile import MILEAgent
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from serl_launcher.utils.launcher import make_wandb_logger


FLAGS = flags.FLAGS

# Basic run control
flags.DEFINE_string("exp_name", None, "Experiment key in CONFIG_MAPPING.")
flags.DEFINE_enum("mode", "train", ["train", "eval"], "Run train or eval.")
flags.DEFINE_integer("seed", 42, "JAX / rollout random seed.")
flags.DEFINE_string("checkpoint_path", None, "Directory for MILE state and logs.")
flags.DEFINE_string("run_tag", "", "Suffix used in the W&B run name.")
flags.DEFINE_boolean("debug", False, "Disable W&B upload while retaining local logs.")
flags.DEFINE_boolean("save_video", False, "Enable the task environment's video writer.")
flags.DEFINE_boolean("resume", True, "Resume a valid existing MILE run directory.")
flags.DEFINE_boolean(
    "allow_unsafe_gello",
    False,
    "Allow Gello mixed control. Disabled by default because its no-intervention "
    "path is not MILE-safe in this A1X stack; use SpaceMouse for MILE.",
)

# Exactly-20 demo intake
flags.DEFINE_string(
    "demo_manifest",
    None,
    "Text file with one trajectory .pkl path per line. Recommended: exactly 20 lines.",
)
flags.DEFINE_multi_string(
    "demo_path",
    None,
    "Compatibility input: one merged .pkl or individual trajectory .pkl files.",
)
flags.DEFINE_integer("num_demos", 20, "Required number of complete initial demos.")
flags.DEFINE_integer(
    "history_length", 4, "Observation history; MILE paper's real-robot setting is 4."
)
flags.DEFINE_integer(
    "pretrain_steps",
    5000,
    "BC updates on the 20 initial demos before copying pi_theta to pi_hat_xi.",
)
flags.DEFINE_float(
    "bc_learning_rate",
    1e-4,
    "BC-only learning rate. MILE paper does not report this pretraining value.",
)

# MILE paper real-robot configuration
flags.DEFINE_integer("rounds", 6, "MILE real-robot paper default: 6.")
flags.DEFINE_integer("rollouts_per_round", 3, "MILE real-robot paper default: 3.")
flags.DEFINE_integer("epochs_per_round", 500, "MILE real-robot paper default: 500.")
flags.DEFINE_integer("batch_size", 256, "MILE minibatch size for online epochs.")
flags.DEFINE_float("learning_rate", 1e-5, "MILE online real-robot paper default.")
flags.DEFINE_integer("mc_samples", 1000, "MILE public-code Monte Carlo samples.")
flags.DEFINE_float("intervention_cost", 70.0, "MILE real-robot CDF threshold c.")
flags.DEFINE_float("intervention_scale", 100.0, "MILE real-robot CDF sigma.")
flags.DEFINE_float("lambda_cont", 0.5, "Human-action NLL weight (paper lambda=0.5).")
flags.DEFINE_float("lambda_disc", 0.5, "Intervention BCE weight (paper lambda=0.5).")
flags.DEFINE_integer(
    "replay_capacity", 100000, "Maximum aggregated online MILE transition count."
)
flags.DEFINE_integer(
    "terminal_log_every", 10, "Print and W&B-log every N training epochs."
)

# Eval
flags.DEFINE_integer("eval_episodes", 10, "Number of deterministic evaluation episodes.")
flags.DEFINE_integer(
    "eval_round",
    -1,
    "Checkpoint after this zero-indexed round; -1 selects latest completed round.",
)


def _green(message: str) -> None:
    print(f"\033[92m[MILE] {message}\033[00m", flush=True)


def _yellow(message: str) -> None:
    print(f"\033[93m[MILE] {message}\033[00m", flush=True)


def _as_python(value: Any) -> Any:
    """Convert JAX / NumPy scalars recursively for W&B, JSONL and terminal logs."""
    if isinstance(value, dict):
        return {str(k): _as_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_python(v) for v in value]
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    array = np.asarray(jax.device_get(value))
    if array.ndim == 0:
        return array.item()
    return array.tolist()


def _atomic_pickle_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as file:
        pkl.dump(value, file, protocol=pkl.HIGHEST_PROTOCOL)
    os.replace(temporary_path, path)


def _atomic_json_dump(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(_as_python(value), file, indent=2, sort_keys=True)
    os.replace(temporary_path, path)


def _append_jsonl(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(_as_python(value), sort_keys=True) + "\n")


def _finish_wandb(wandb_logger) -> None:
    """Flush a normal or disabled W&B run without coupling training to W&B internals."""
    run = getattr(wandb_logger, "run", None)
    if run is not None:
        run.finish()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_manifest(manifest_path: Path) -> list[Path]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Demo manifest does not exist: {manifest_path}")
    result = []
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        path = Path(os.path.expanduser(line))
        if not path.is_absolute():
            path = manifest_path.parent / path
        result.append(path.resolve())
    return result


def _resolve_demo_sources() -> list[Path]:
    if FLAGS.demo_manifest and FLAGS.demo_path:
        raise ValueError("Provide exactly one of --demo_manifest or --demo_path.")
    if FLAGS.demo_manifest:
        paths = _read_manifest(Path(FLAGS.demo_manifest).expanduser().resolve())
    elif FLAGS.demo_path:
        paths = [Path(os.path.expanduser(path)).resolve() for path in FLAGS.demo_path]
    else:
        raise ValueError(
            "MILE requires --demo_manifest (recommended) or --demo_path for exactly "
            f"{FLAGS.num_demos} initial demonstrations."
        )
    if not paths:
        raise ValueError("The demonstration source list is empty.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing demonstration file(s): {missing}")
    return paths


def _read_transition_list(path: Path) -> list[dict]:
    with path.open("rb") as file:
        data = pkl.load(file)
    if isinstance(data, dict) and "transitions" in data:
        data = data["transitions"]
    if not isinstance(data, (list, tuple)) or not data:
        raise ValueError(f"{path} must contain a non-empty list of transition dicts.")
    if not all(isinstance(item, dict) for item in data):
        raise ValueError(f"{path} contains a non-dictionary transition.")
    return list(data)


def _episode_done(transition: dict) -> bool:
    return bool(
        transition.get("dones", False)
        or transition.get("terminated", False)
        or transition.get("truncated", False)
    )


def _split_episodes(transitions: Sequence[dict], source: Path) -> tuple[list[list[dict]], int]:
    """Split a serialized transition list while making a final boundary explicit."""
    episodes: list[list[dict]] = []
    current: list[dict] = []
    forced_terminal_count = 0
    for transition in transitions:
        current.append(copy.deepcopy(transition))
        if _episode_done(transition):
            episodes.append(current)
            current = []
    if current:
        # Individual A1X recorder files occasionally omit the final done due to
        # manual stop.  Treat this *one* tail as a trajectory boundary rather
        # than joining it to a following source; record that provenance.
        current[-1]["dones"] = True
        current[-1]["masks"] = 0.0
        episodes.append(current)
        forced_terminal_count += 1
        _yellow(f"{source.name}: final done missing; inserted one terminal boundary.")
    return episodes, forced_terminal_count


def _validate_demo_episodes(paths: Sequence[Path]) -> tuple[list[list[dict]], dict]:
    episodes: list[list[dict]] = []
    forced_terminals = 0
    for path in paths:
        source_episodes, forced = _split_episodes(_read_transition_list(path), path)
        episodes.extend(source_episodes)
        forced_terminals += forced

    if len(episodes) != FLAGS.num_demos:
        raise ValueError(
            f"Expected exactly {FLAGS.num_demos} complete demonstrations, found "
            f"{len(episodes)} across {len(paths)} source file(s). Refuse to silently "
            "subsample a merged dataset; make an explicit 20-demo manifest."
        )
    for episode_id, episode in enumerate(episodes):
        if not episode:
            raise ValueError(f"Demo episode {episode_id} is empty.")
        for step_id, transition in enumerate(episode):
            required = {"observations", "next_observations", "actions"}
            missing = required.difference(transition)
            if missing:
                raise ValueError(
                    f"Demo episode {episode_id}, step {step_id} is missing {missing}."
                )

    metadata = {
        "source_files": [str(path) for path in paths],
        "source_sha256": {str(path): _sha256(path) for path in paths},
        "num_episodes": len(episodes),
        "num_transitions": int(sum(len(episode) for episode in episodes)),
        "forced_terminal_boundaries": forced_terminals,
    }
    return episodes, metadata


def _match_history(array: Any, history_length: int, *, key: str) -> np.ndarray:
    """Left-pad old demo histories, preserving the newest frame(s)."""
    value = np.asarray(array)
    if value.ndim < 1:
        raise ValueError(f"Observation key {key} is scalar; MILE needs a stacked history.")
    old_history = value.shape[0]
    if old_history == history_length:
        return value.copy()
    if old_history > history_length:
        return value[-history_length:].copy()
    if old_history <= 0:
        raise ValueError(f"Observation key {key} has an empty history.")
    padding = np.repeat(value[:1], history_length - old_history, axis=0)
    return np.concatenate([padding, value], axis=0)


def _normalize_observation_history(observation: dict) -> dict:
    if not isinstance(observation, dict):
        raise TypeError("Expected a dict observation from the A1X SERL wrappers.")
    return {
        key: _match_history(value, FLAGS.history_length, key=key)
        for key, value in observation.items()
    }


def _action_bounds(env) -> tuple[np.ndarray, np.ndarray]:
    space = env.action_space
    if not hasattr(space, "low") or not hasattr(space, "high"):
        raise TypeError("MILE requires a continuous Box action space.")
    return np.asarray(space.low, dtype=np.float32), np.asarray(space.high, dtype=np.float32)


def _project_action(
    action: Any,
    *,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_mask: np.ndarray,
) -> tuple[np.ndarray, bool]:
    """Clip to the real action space and force controller-disabled dims to zero."""
    projected = np.asarray(action, dtype=np.float32).reshape(-1)
    if projected.shape != action_low.shape:
        raise ValueError(
            f"Action shape mismatch: got {projected.shape}, expected {action_low.shape}."
        )
    if not np.all(np.isfinite(projected)):
        raise FloatingPointError(
            "Refusing to send/store a non-finite A1X action. Inspect the most recent "
            "MILE loss, gradient norm, and checkpoint before continuing."
        )
    out_of_range = bool(np.any(projected < action_low) or np.any(projected > action_high))
    projected = np.clip(projected, action_low, action_high)
    projected[action_mask == 0] = 0.0
    return projected.astype(np.float32), out_of_range


def _to_buffer_transition(
    raw_transition: dict,
    *,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_mask: np.ndarray,
) -> dict:
    action, _ = _project_action(
        raw_transition["executed_action"],
        action_low=action_low,
        action_high=action_high,
        action_mask=action_mask,
    )
    done = bool(raw_transition["dones"])
    return {
        "observations": _normalize_observation_history(raw_transition["observations"]),
        "actions": action,
        "next_observations": _normalize_observation_history(
            raw_transition["next_observations"]
        ),
        "rewards": np.float32(raw_transition.get("rewards", 0.0)),
        "masks": np.float32(raw_transition.get("masks", 1.0 - float(done))),
        "dones": done,
        "labels": np.int32(raw_transition["intervention"]),
    }


def _demo_to_buffer_transition(
    transition: dict,
    *,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_mask: np.ndarray,
) -> dict:
    action, out_of_range = _project_action(
        transition["actions"],
        action_low=action_low,
        action_high=action_high,
        action_mask=action_mask,
    )
    if out_of_range:
        _yellow("A demo action was outside the current A1X Box bounds and was clipped.")
    done = _episode_done(transition)
    return {
        "observations": _normalize_observation_history(transition["observations"]),
        "actions": action,
        "next_observations": _normalize_observation_history(
            transition["next_observations"]
        ),
        "rewards": np.float32(transition.get("rewards", 0.0)),
        "masks": np.float32(transition.get("masks", 1.0 - float(done))),
        "dones": done,
    }


def _make_buffer(env, *, include_label: bool, capacity: int):
    return MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        env.action_space,
        capacity=capacity,
        image_keys=tuple(config.image_keys),
        include_label=include_label,
    )


def _make_environment(*, eval_mode: bool):
    if eval_mode:
        # Evaluation should not unexpectedly hand control to a connected device.
        config.teleoperation_device = None
    elif (
        getattr(config, "teleoperation_device", None) != "spacemouse"
        and not FLAGS.allow_unsafe_gello
    ):
        raise ValueError(
            "MILE mixed rollout requires config.teleoperation_device='spacemouse'. "
            "The current Gello path does not safely execute the policy during "
            "non-intervention steps. Pass --allow_unsafe_gello only after fixing it."
        )
    environment = config.get_environment(
        fake_env=False,
        save_video=FLAGS.save_video,
        classifier=False,
        stack_obs_num=FLAGS.history_length,
        eval_mode=eval_mode,
    )
    return RecordEpisodeStatistics(environment)


def _get_action_mask(env) -> np.ndarray:
    action_low, _ = _action_bounds(env)
    action_scale = np.asarray(
        getattr(env.unwrapped, "action_scale", np.ones_like(action_low)), dtype=np.float32
    ).reshape(-1)
    if action_scale.shape != action_low.shape:
        raise ValueError(
            f"Action scale shape {action_scale.shape} differs from action space {action_low.shape}."
        )
    return (np.abs(action_scale) > 0.0).astype(np.float32)


def _agent_step(agent: MILEAgent) -> int:
    return int(np.asarray(jax.device_get(agent.state.step)))


def _validate_run_flags() -> None:
    """Fail before hardware setup when a schedule would be ill-defined."""
    positive_integers = {
        "num_demos": FLAGS.num_demos,
        "history_length": FLAGS.history_length,
        "rounds": FLAGS.rounds,
        "rollouts_per_round": FLAGS.rollouts_per_round,
        "epochs_per_round": FLAGS.epochs_per_round,
        "batch_size": FLAGS.batch_size,
        "mc_samples": FLAGS.mc_samples,
        "replay_capacity": FLAGS.replay_capacity,
        "terminal_log_every": FLAGS.terminal_log_every,
    }
    invalid = {name: value for name, value in positive_integers.items() if value <= 0}
    if invalid:
        raise ValueError(f"MILE requires positive schedule values; got {invalid}.")
    if FLAGS.pretrain_steps < 0:
        raise ValueError("--pretrain_steps must be non-negative.")
    positive_floats = {
        "bc_learning_rate": FLAGS.bc_learning_rate,
        "learning_rate": FLAGS.learning_rate,
        "intervention_scale": FLAGS.intervention_scale,
    }
    invalid = {name: value for name, value in positive_floats.items() if value <= 0.0}
    if invalid:
        raise ValueError(f"MILE requires positive optimizer/CDF values; got {invalid}.")
    if FLAGS.lambda_cont < 0.0 or FLAGS.lambda_disc < 0.0:
        raise ValueError("MILE loss weights must be non-negative.")


def _load_raw_rollouts(rollout_dir: Path) -> list[list[dict]]:
    episodes = []
    for path_str in sorted(glob.glob(str(rollout_dir / "round_*_episode_*.pkl"))):
        path = Path(path_str)
        records = _read_transition_list(path)
        if "intervention" not in records[0] or "executed_action" not in records[0]:
            raise ValueError(f"{path} is not an A1X MILE raw rollout file.")
        episodes.append(records)
    return episodes


def _buffer_statistics(raw_episodes: Sequence[Sequence[dict]]) -> dict:
    records = [record for episode in raw_episodes for record in episode]
    interventions = int(sum(int(record["intervention"]) for record in records))
    return {
        "transitions": len(records),
        "episodes": len(raw_episodes),
        "intervention_steps": interventions,
        "intervention_rate": interventions / max(len(records), 1),
    }


def _record_rollout(
    *,
    agent: MILEAgent,
    env,
    sampling_rng,
    round_index: int,
    episode_index: int,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_mask: np.ndarray,
) -> tuple[list[dict], dict, Any]:
    """Run one frozen-policy MILE rollout and retain policy/human actions."""
    observation, _ = env.reset()
    done = False
    records: list[dict] = []
    rollout_return = 0.0
    intervention_steps = 0
    intervention_segments = 0
    was_intervened = False
    policy_action_norms = []
    human_policy_l2 = []
    clipped_actions = 0
    start_time = time.time()

    while not done:
        sampling_rng, key = jax.random.split(sampling_rng)
        policy_action = agent.sample_actions(
            jax.device_put(observation), seed=key, argmax=True
        )
        policy_action = np.asarray(jax.device_get(policy_action), dtype=np.float32)
        policy_action, policy_was_clipped = _project_action(
            policy_action,
            action_low=action_low,
            action_high=action_high,
            action_mask=action_mask,
        )
        clipped_actions += int(policy_was_clipped)

        next_observation, reward, terminated, truncated, info = env.step(policy_action)
        done = bool(terminated or truncated)
        intervened = "intervene_action_eef" in info
        raw_human_action = info.get("intervene_action_eef") if intervened else None
        if intervened:
            executed_action, human_was_clipped = _project_action(
                raw_human_action,
                action_low=action_low,
                action_high=action_high,
                action_mask=action_mask,
            )
            clipped_actions += int(human_was_clipped)
            intervention_steps += 1
            if not was_intervened:
                intervention_segments += 1
            human_policy_l2.append(
                float(
                    np.linalg.norm(
                        (executed_action - policy_action)[action_mask.astype(bool)]
                    )
                )
            )
        else:
            executed_action = policy_action

        records.append(
            {
                "observations": copy.deepcopy(observation),
                "policy_action": policy_action.copy(),
                "human_action": (
                    None if raw_human_action is None else np.asarray(raw_human_action).copy()
                ),
                "executed_action": executed_action.copy(),
                "intervention": np.int32(intervened),
                "next_observations": copy.deepcopy(next_observation),
                "rewards": np.float32(reward),
                "masks": np.float32(1.0 - float(done)),
                "dones": done,
                "round_index": round_index,
                "episode_index": episode_index,
                "timestamp": time.time(),
            }
        )
        rollout_return += float(reward)
        policy_action_norms.append(
            float(np.linalg.norm(policy_action[action_mask.astype(bool)]))
        )
        was_intervened = intervened
        observation = next_observation

    success = bool(info.get("succeed", info.get("success", reward > 0)))
    summary = {
        "round/index": round_index,
        "rollout/index": episode_index,
        "rollout/return": rollout_return,
        "rollout/success": float(success),
        "rollout/length": len(records),
        "rollout/duration_sec": time.time() - start_time,
        "rollout/intervention_steps": intervention_steps,
        "rollout/intervention_segments": intervention_segments,
        "rollout/intervention_rate": intervention_steps / max(len(records), 1),
        "rollout/policy_action_norm": float(np.mean(policy_action_norms)),
        "rollout/human_policy_l2": float(np.mean(human_policy_l2))
        if human_policy_l2
        else 0.0,
        "rollout/clipped_action_count": clipped_actions,
    }
    return records, summary, sampling_rng


def _collect_round(
    *,
    agent: MILEAgent,
    env,
    sampling_rng,
    round_index: int,
    rollout_dir: Path,
    action_low: np.ndarray,
    action_high: np.ndarray,
    action_mask: np.ndarray,
    wandb_logger,
    metrics_path: Path,
) -> tuple[list[list[dict]], Any]:
    round_episodes: list[list[dict]] = []
    for episode_index in range(FLAGS.rollouts_per_round):
        rollout_path = rollout_dir / f"round_{round_index:02d}_episode_{episode_index:02d}.pkl"
        if rollout_path.exists():
            records = _read_transition_list(rollout_path)
            _yellow(
                f"Reusing saved round {round_index + 1} rollout {episode_index + 1}/"
                f"{FLAGS.rollouts_per_round}: {rollout_path.name}"
            )
            round_episodes.append(records)
            continue

        _green(
            f"Round {round_index + 1}/{FLAGS.rounds}: collecting rollout "
            f"{episode_index + 1}/{FLAGS.rollouts_per_round} (deterministic pi_theta)."
        )
        records, summary, sampling_rng = _record_rollout(
            agent=agent,
            env=env,
            sampling_rng=sampling_rng,
            round_index=round_index,
            episode_index=episode_index,
            action_low=action_low,
            action_high=action_high,
            action_mask=action_mask,
        )
        _atomic_pickle_dump(records, rollout_path)
        step = _agent_step(agent)
        wandb_logger.log(summary, step=step)
        _append_jsonl({"step": step, **summary}, metrics_path)
        _green(
            "rollout complete | "
            f"success={int(summary['rollout/success'])} "
            f"return={summary['rollout/return']:.3f} "
            f"len={summary['rollout/length']} "
            f"intervene={summary['rollout/intervention_steps']}/"
            f"{summary['rollout/length']} "
            f"({summary['rollout/intervention_rate']:.1%}) "
            f"duration={summary['rollout/duration_sec']:.1f}s"
        )
        round_episodes.append(records)
    return round_episodes, sampling_rng


def _mean_metric(metric_rows: Sequence[dict]) -> dict:
    if not metric_rows:
        return {}
    keys = metric_rows[0].keys()
    return {
        key: float(np.mean([float(row[key]) for row in metric_rows]))
        for key in keys
    }


def _train_round(
    *,
    agent: MILEAgent,
    online_buffer,
    round_index: int,
    wandb_logger,
    metrics_path: Path,
) -> MILEAgent:
    valid_indices = online_buffer.get_valid_indices()
    if len(valid_indices) < 1:
        raise RuntimeError("MILE online buffer is empty after collection.")
    # Official mile-code uses a shuffled PyTorch DataLoader, i.e. each
    # aggregated rollout transition is consumed once per epoch.  RLPD's normal
    # replay iterator samples with replacement, so use explicit valid indices
    # to retain the MILE epoch semantics and four-frame reconstruction.
    batches_per_epoch = math.ceil(len(valid_indices) / FLAGS.batch_size)
    epoch_rng = np.random.default_rng(FLAGS.seed + 100_003 * round_index)
    _green(
        f"Round {round_index + 1}/{FLAGS.rounds}: train {FLAGS.epochs_per_round} "
        f"epochs × {batches_per_epoch} batches on {len(valid_indices)} aggregated steps."
    )

    started_at = time.time()
    for epoch in range(1, FLAGS.epochs_per_round + 1):
        epoch_started_at = time.time()
        epoch_rows = []
        epoch_indices = epoch_rng.permutation(valid_indices)
        for start in range(0, len(epoch_indices), FLAGS.batch_size):
            indices = epoch_indices[start : start + FLAGS.batch_size]
            batch = online_buffer.sample(
                batch_size=len(indices), indx=indices, pack_obs=False
            )
            batch = jax.device_put(batch)
            agent, info = agent.update(batch)
            epoch_rows.append(_as_python(info))
        should_log = (
            epoch == 1
            or epoch == FLAGS.epochs_per_round
            or epoch % FLAGS.terminal_log_every == 0
        )
        if should_log:
            mean_info = _mean_metric(epoch_rows)
            step = _agent_step(agent)
            metrics = {
                "round/index": round_index,
                "round/epoch": epoch,
                "round/epochs_total": FLAGS.epochs_per_round,
                "dataset/online_transitions": len(valid_indices),
                "train/epoch_duration_sec": time.time() - epoch_started_at,
                **{f"train/{key}": value for key, value in mean_info.items()},
            }
            wandb_logger.log(metrics, step=step)
            _append_jsonl({"step": step, **metrics}, metrics_path)
            _green(
                f"round={round_index + 1} epoch={epoch:03d}/{FLAGS.epochs_per_round} "
                f"loss={mean_info['total_loss']:.5f} "
                f"bce={mean_info['intervention_bce']:.5f} "
                f"nll={mean_info['continuous_nll']:.5f} "
                f"p_int={mean_info['p_intervention_mean']:.4f} "
                f"acc={mean_info['intervention_accuracy']:.3f} "
                f"grad={mean_info['grad_norm']:.3f}"
            )

    elapsed = time.time() - started_at
    _green(
        f"Round {round_index + 1} training complete in {elapsed / 60.0:.1f} min "
        f"(global updates={_agent_step(agent)})."
    )
    return agent


def _load_or_create_agent(env, action_mask: np.ndarray) -> MILEAgent:
    observation_sample = env.observation_space.sample()
    action_sample = env.action_space.sample()
    return MILEAgent.create(
        jax.random.PRNGKey(FLAGS.seed),
        observation_sample,
        action_sample,
        encoder_type=config.encoder_type,
        image_keys=tuple(config.image_keys),
        hidden_dims=(256, 256),  # MILE real-robot paper network width/depth.
        learning_rate=FLAGS.bc_learning_rate,
        mc_samples=FLAGS.mc_samples,
        intervention_cost=FLAGS.intervention_cost,
        intervention_scale=FLAGS.intervention_scale,
        lambda_cont=FLAGS.lambda_cont,
        lambda_disc=FLAGS.lambda_disc,
        action_mask=action_mask,
    )


def _latest_state_or_error(agent: MILEAgent, checkpoint_dir: Path) -> MILEAgent:
    latest = checkpoints.latest_checkpoint(str(checkpoint_dir))
    if latest is None:
        raise FileNotFoundError(f"Run state exists but no checkpoint was found in {checkpoint_dir}.")
    state = checkpoints.restore_checkpoint(str(checkpoint_dir), agent.state)
    return agent.replace(state=state)


def _latest_checkpoint_round(checkpoint_dir: Path) -> int:
    """Read the completed-round index encoded in Flax checkpoint_N."""
    latest = checkpoints.latest_checkpoint(str(checkpoint_dir))
    if latest is None:
        return -1
    try:
        return int(Path(latest).name.rsplit("_", maxsplit=1)[-1])
    except ValueError as error:
        raise ValueError(f"Unexpected MILE checkpoint name: {latest}") from error


def _checkpoint(agent: MILEAgent, checkpoint_dir: Path, completed_rounds: int) -> None:
    checkpoints.save_checkpoint(
        str(checkpoint_dir),
        agent.state,
        step=completed_rounds,
        keep=max(FLAGS.rounds + 2, 10),
        overwrite=True,
    )


def _train() -> None:
    _validate_run_flags()
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise KeyError(f"Unknown --exp_name={FLAGS.exp_name}; options={list(CONFIG_MAPPING)}")
    if not FLAGS.checkpoint_path:
        raise ValueError("--checkpoint_path is required.")
    if FLAGS.history_length != 4:
        _yellow(
            f"history_length={FLAGS.history_length}; the MILE paper's real-robot "
            "configuration uses 4."
        )

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = _make_environment(eval_mode=False)
    action_low, action_high = _action_bounds(env)
    action_mask = _get_action_mask(env)
    _green(
        "A1X action adaptation | "
        f"active_mask={action_mask.astype(int).tolist()} "
        f"scale={np.asarray(env.unwrapped.action_scale).tolist()}"
    )

    run_dir = Path(FLAGS.checkpoint_path).expanduser().resolve()
    checkpoint_dir = run_dir / "checkpoints"
    rollout_dir = run_dir / "rollouts"
    metrics_path = run_dir / "metrics.jsonl"
    state_path = run_dir / "run_state.json"
    manifest_path = run_dir / "mile_manifest.json"

    demo_sources = _resolve_demo_sources()
    demo_episodes, demo_metadata = _validate_demo_episodes(demo_sources)

    run_state = None
    if state_path.exists():
        if not FLAGS.resume:
            raise FileExistsError(
                f"{run_dir} already contains a MILE run. Use --resume or a new --checkpoint_path."
            )
        run_state = json.loads(state_path.read_text(encoding="utf-8"))
        prior_demo_hashes = run_state.get("demo_sha256", {})
        if prior_demo_hashes and prior_demo_hashes != demo_metadata["source_sha256"]:
            raise ValueError(
                "The demo files differ from the run manifest. Refusing to resume with "
                "a different 20-demo baseline."
            )
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(
            f"{run_dir} is non-empty but has no run_state.json; choose a clean run directory."
        )
    else:
        run_dir.mkdir(parents=True, exist_ok=True)

    wandb_description = (
        f"{FLAGS.exp_name}__mile__{FLAGS.run_tag}"
        if FLAGS.run_tag
        else f"{FLAGS.exp_name}__mile"
    )
    wandb_logger = make_wandb_logger(
        project="mile-a1x", description=wandb_description, debug=FLAGS.debug
    )

    agent = _load_or_create_agent(env, action_mask)
    sampling_rng = jax.random.PRNGKey(FLAGS.seed + 1)

    if run_state is None:
        manifest = {
            "algorithm": "MILE public-code-faithful continuous objective",
            "initialization": "BC pi_theta^0, then exact parameter copy pi_theta^0 -> pi_hat_xi^0; Adam reset",
            "a1x_adaptations": {
                "encoder": "A1X frozen ResNet-10 instead of paper R3M ResNet-50",
                "history": FLAGS.history_length,
                "continuous_action_dim": int(action_low.size),
                "active_action_mask": action_mask.astype(int).tolist(),
                "inactive_action_dimensions": np.flatnonzero(action_mask == 0).tolist(),
                "intervention_device": getattr(config, "teleoperation_device", None),
            },
            "mile_real_robot_config": {
                "rounds": FLAGS.rounds,
                "rollouts_per_round": FLAGS.rollouts_per_round,
                "epochs_per_round": FLAGS.epochs_per_round,
                "learning_rate": FLAGS.learning_rate,
                "mc_samples": FLAGS.mc_samples,
                "c": FLAGS.intervention_cost,
                "sigma": FLAGS.intervention_scale,
                "lambda_cont": FLAGS.lambda_cont,
                "lambda_disc": FLAGS.lambda_disc,
            },
            "bc_config": {
                "steps": FLAGS.pretrain_steps,
                "learning_rate": FLAGS.bc_learning_rate,
            },
            "initial_demos": demo_metadata,
        }
        _atomic_json_dump(manifest, manifest_path)

        demo_buffer = _make_buffer(
            env, include_label=False, capacity=max(demo_metadata["num_transitions"] * 2, 1000)
        )
        for episode in demo_episodes:
            for transition in episode:
                demo_buffer.insert(
                    _demo_to_buffer_transition(
                        transition,
                        action_low=action_low,
                        action_high=action_high,
                        action_mask=action_mask,
                    )
                )
        _green(
            f"Validated exactly {demo_metadata['num_episodes']} initial demos / "
            f"{len(demo_buffer)} transitions. Starting BC for {FLAGS.pretrain_steps} steps."
        )
        wandb_logger.log(
            {
                "demo/trajectories": demo_metadata["num_episodes"],
                "demo/transitions": len(demo_buffer),
                "demo/forced_terminal_boundaries": demo_metadata["forced_terminal_boundaries"],
                "config/history_length": FLAGS.history_length,
                "config/active_action_dims": int(action_mask.sum()),
            },
            step=_agent_step(agent),
        )

        demo_iterator = demo_buffer.get_iterator(
            sample_args={"batch_size": FLAGS.batch_size, "pack_obs": False}
        )
        bc_started = time.time()
        for update_index in range(1, FLAGS.pretrain_steps + 1):
            agent, info = agent.pretrain_update(next(demo_iterator))
            if (
                update_index == 1
                or update_index == FLAGS.pretrain_steps
                or update_index % max(1, FLAGS.terminal_log_every * 10) == 0
            ):
                metric = _as_python(info)
                step = _agent_step(agent)
                values = {f"pretrain/{key}": value for key, value in metric.items()}
                values["pretrain/update"] = update_index
                wandb_logger.log(values, step=step)
                _append_jsonl({"step": step, **values}, metrics_path)
                _green(
                    f"BC {update_index}/{FLAGS.pretrain_steps} "
                    f"loss={metric['bc_loss']:.5f} l2={metric['bc_action_l2']:.4f} "
                    f"grad={metric['grad_norm']:.3f}"
                )
        _green(f"BC complete in {(time.time() - bc_started) / 60.0:.1f} min.")

        # User-requested economy: no separate xi pretraining.  Copy all pi
        # parameters after BC and reset optimizer moments before online MILE.
        agent = agent.initialize_mental_model_from_actor()
        agent = agent.set_learning_rate(FLAGS.learning_rate, reset_optimizer=True)
        _checkpoint(agent, checkpoint_dir, completed_rounds=0)
        run_state = {
            "bc_done": True,
            "completed_rounds": 0,
            "demo_sha256": demo_metadata["source_sha256"],
            "updated_at": time.time(),
        }
        _atomic_json_dump(run_state, state_path)
        _green(
            "Copied pi_theta^0 -> pi_hat_xi^0 exactly and reset Adam; "
            f"online lr={FLAGS.learning_rate:g}."
        )
    else:
        agent = _latest_state_or_error(agent, checkpoint_dir)
        # The optimizer transform is static in Flax checkpoints.  Restore the
        # online LR transform while retaining its serialized Adam moments.
        agent = agent.set_learning_rate(FLAGS.learning_rate, reset_optimizer=False)
        checkpoint_round = _latest_checkpoint_round(checkpoint_dir)
        if checkpoint_round > int(run_state.get("completed_rounds", 0)):
            # A process can be interrupted after durable checkpoint write but
            # before run_state.json replacement.  The checkpoint is the later
            # atomic fact, so do not train that completed round a second time.
            _yellow(
                "Checkpoint is newer than run_state.json; recovering its completed "
                f"round count ({checkpoint_round})."
            )
            run_state["completed_rounds"] = checkpoint_round
            run_state["updated_at"] = time.time()
            _atomic_json_dump(run_state, state_path)
        _green(
            f"Resumed after {run_state.get('completed_rounds', 0)} completed round(s); "
            f"checkpoint updates={_agent_step(agent)}."
        )

    all_raw_episodes = _load_raw_rollouts(rollout_dir)
    online_buffer = _make_buffer(env, include_label=True, capacity=FLAGS.replay_capacity)
    for episode in all_raw_episodes:
        for raw_transition in episode:
            online_buffer.insert(
                _to_buffer_transition(
                    raw_transition,
                    action_low=action_low,
                    action_high=action_high,
                    action_mask=action_mask,
                )
            )
    completed_rounds = int(run_state.get("completed_rounds", 0))
    if len(all_raw_episodes) < completed_rounds * FLAGS.rollouts_per_round:
        raise RuntimeError(
            "run_state says completed rounds exist but raw rollout files are missing; "
            "cannot reproduce the aggregated MILE dataset safely."
        )

    for round_index in range(completed_rounds, FLAGS.rounds):
        new_episodes, sampling_rng = _collect_round(
            agent=agent,
            env=env,
            sampling_rng=sampling_rng,
            round_index=round_index,
            rollout_dir=rollout_dir,
            action_low=action_low,
            action_high=action_high,
            action_mask=action_mask,
            wandb_logger=wandb_logger,
            metrics_path=metrics_path,
        )

        # Raw rollout files are authoritative.  Reloading them after every
        # collection phase avoids duplicating a rollout that was saved just
        # before an interruption and then reused after --resume.
        del new_episodes
        all_raw_episodes = _load_raw_rollouts(rollout_dir)
        online_buffer = _make_buffer(env, include_label=True, capacity=FLAGS.replay_capacity)
        for episode in all_raw_episodes:
            for raw_transition in episode:
                online_buffer.insert(
                    _to_buffer_transition(
                        raw_transition,
                        action_low=action_low,
                        action_high=action_high,
                        action_mask=action_mask,
                    )
                )

        data_summary = _buffer_statistics(all_raw_episodes)
        step = _agent_step(agent)
        dataset_metrics = {
            "round/index": round_index,
            "dataset/online_transitions": data_summary["transitions"],
            "dataset/online_episodes": data_summary["episodes"],
            "dataset/intervention_steps": data_summary["intervention_steps"],
            "dataset/intervention_rate": data_summary["intervention_rate"],
        }
        wandb_logger.log(dataset_metrics, step=step)
        _append_jsonl({"step": step, **dataset_metrics}, metrics_path)
        _green(
            f"aggregated online dataset | episodes={data_summary['episodes']} "
            f"steps={data_summary['transitions']} interventions="
            f"{data_summary['intervention_steps']} ({data_summary['intervention_rate']:.1%})"
        )

        agent = _train_round(
            agent=agent,
            online_buffer=online_buffer,
            round_index=round_index,
            wandb_logger=wandb_logger,
            metrics_path=metrics_path,
        )
        completed_rounds = round_index + 1
        _checkpoint(agent, checkpoint_dir, completed_rounds=completed_rounds)
        run_state.update(
            {
                "bc_done": True,
                "completed_rounds": completed_rounds,
                "demo_sha256": demo_metadata["source_sha256"],
                "updated_at": time.time(),
            }
        )
        _atomic_json_dump(run_state, state_path)
        _green(
            f"Saved MILE checkpoint after round {completed_rounds}/{FLAGS.rounds}: "
            f"{checkpoint_dir}"
        )

    _green("All requested MILE rounds completed.")
    _finish_wandb(wandb_logger)


def _eval() -> None:
    _validate_run_flags()
    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise KeyError(f"Unknown --exp_name={FLAGS.exp_name}; options={list(CONFIG_MAPPING)}")
    if not FLAGS.checkpoint_path:
        raise ValueError("--checkpoint_path is required for evaluation.")

    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    env = _make_environment(eval_mode=True)
    action_low, action_high = _action_bounds(env)
    action_mask = _get_action_mask(env)
    run_dir = Path(FLAGS.checkpoint_path).expanduser().resolve()
    checkpoint_dir = run_dir / "checkpoints"
    agent = _load_or_create_agent(env, action_mask)
    step = None if FLAGS.eval_round < 0 else FLAGS.eval_round + 1
    if step is None:
        agent = _latest_state_or_error(agent, checkpoint_dir)
    else:
        state = checkpoints.restore_checkpoint(str(checkpoint_dir), agent.state, step=step)
        if int(np.asarray(state.step)) == int(np.asarray(agent.state.step)):
            raise FileNotFoundError(f"No MILE checkpoint after round {FLAGS.eval_round}.")
        agent = agent.replace(state=state)
    agent = agent.set_learning_rate(FLAGS.learning_rate, reset_optimizer=False)

    _green(
        f"Evaluation: deterministic pi_theta, no teleoperation, episodes={FLAGS.eval_episodes}."
    )
    successes, returns, lengths, durations = [], [], [], []
    sampling_rng = jax.random.PRNGKey(FLAGS.seed + 123)
    for episode_index in range(FLAGS.eval_episodes):
        observation, _ = env.reset()
        done = False
        episode_return = 0.0
        episode_length = 0
        started_at = time.time()
        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            action = agent.sample_actions(jax.device_put(observation), seed=key, argmax=True)
            action, _ = _project_action(
                np.asarray(jax.device_get(action)),
                action_low=action_low,
                action_high=action_high,
                action_mask=action_mask,
            )
            observation, reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)
            episode_return += float(reward)
            episode_length += 1
        success = bool(info.get("succeed", info.get("success", reward > 0)))
        successes.append(float(success))
        returns.append(episode_return)
        lengths.append(episode_length)
        durations.append(time.time() - started_at)
        _green(
            f"eval {episode_index + 1}/{FLAGS.eval_episodes} | success={int(success)} "
            f"return={episode_return:.3f} len={episode_length} "
            f"duration={durations[-1]:.1f}s"
        )
    _green(
        f"eval summary | success={np.mean(successes):.1%} return={np.mean(returns):.3f} "
        f"length={np.mean(lengths):.1f} duration={np.mean(durations):.1f}s"
    )


def main(_):
    if FLAGS.mode == "train":
        _train()
    else:
        _eval()


if __name__ == "__main__":
    app.run(main)
