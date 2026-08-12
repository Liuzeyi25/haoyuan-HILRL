#!/usr/bin/env python3
"""PACT training entry point built on the distributed RLPD-HIL architecture.

The implementation follows three modules: progress-guided localization,
counterfactual critic correction, and bounded-mean preference learning.
"""

import glob
import os
import pickle
import time
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax import config as flax_config
from flax.training import checkpoints
from gymnasium.wrappers import RecordEpisodeStatistics

from agentlace.data.data_store import QueuedDataStore
from agentlace.trainer import TrainerClient, TrainerServer
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.data.data_store import (
    MemoryEfficientReplayBufferDataStore,
    PreferenceBufferDataStore,
)
from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

flax_config.update("flax_use_orbax_checkpointing", False)

FLAGS = flags.FLAGS

flags.DEFINE_string("exp_name", None, "Experiment key from experiments/mappings.py.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Run the learner process.")
flags.DEFINE_boolean("actor", False, "Run the actor process.")
flags.DEFINE_string("ip", "localhost", "Learner IP address.")
flags.DEFINE_multi_string("demo_path", None, "Demonstration data path.")
flags.DEFINE_string("checkpoint_path", None, "Checkpoint directory.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Checkpoint step to evaluate.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of evaluation trajectories.")
flags.DEFINE_boolean("save_video", False, "Save evaluation videos.")
flags.DEFINE_boolean("debug", False, "Disable external experiment logging.")
flags.DEFINE_string("run_tag", "", "Optional experiment tag.")

# PACT hyperparameters from the paper.
flags.DEFINE_float(
    "correction_decay_rate",
    3.0,
    "Position decay beta in exp(-beta * (t_r - t) / (t_r - t_a)).",
)
flags.DEFINE_boolean(
    "flat_alpha_correction",
    False,
    "Use unit correction weights inside every localized interval.",
)
flags.DEFINE_float(
    "epsilon",
    1.0,
    "Denominator guard in the preference repulsion term.",
)
flags.DEFINE_float(
    "preference_loss_weight",
    0.2,
    "Weight lambda_pref applied to the complete preference loss.",
)
flags.DEFINE_integer("preference_batch_size", 16, "Preference minibatch size.")
flags.DEFINE_integer(
    "fallback_window",
    5,
    "Lookback used only when progress localization is unavailable or fails.",
)
flags.DEFINE_integer(
    "regression_window",
    4,
    "Maximum lookahead W used by the progress regression test.",
)
flags.DEFINE_float(
    "delta_reg",
    0.045,
    "Minimum progress drop required to identify a regression anchor.",
)
flags.DEFINE_integer(
    "recovery_k",
    3,
    "Number of consecutive positive progress increments required for recovery.",
)
flags.DEFINE_string("progress_model_path", None, "Progress model checkpoint.")
flags.DEFINE_string("state_stats_path", None, "Progress state statistics checkpoint.")
flags.DEFINE_string("progress_side_key", "side_policy_256", "Side camera key.")
flags.DEFINE_string("progress_wrist_key", "wrist_1", "Wrist camera key.")
flags.DEFINE_integer("progress_hidden_dim", 128, "Progress head hidden dimension.")
flags.DEFINE_string("progress_device", "cpu", "Progress inference device.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(message):
    print(f"\033[92m {message}\033[00m")


def print_banner(title: str, lines: List[str]) -> None:
    width = max(len(title), max((len(line) for line in lines), default=0)) + 4
    border = "=" * width
    print(f"\n{border}\n  {title}\n{border}")
    for line in lines:
        print(f"  {line}")
    print(f"{border}\n")


def _fallback_interval(intervention_step: int, fallback_window: int):
    """Return the paper's fallback interval immediately before intervention."""
    end = intervention_step - 1
    if end < 0:
        return None
    return max(0, intervention_step - fallback_window), end


def localize_intervention_segments(
    episode_buffer: List[Dict],
    intervention_markers: List[Dict],
    *,
    progress_runner=None,
    regression_window: int = 4,
    delta_reg: float = 0.045,
    recovery_k: int = 3,
    fallback_window: int = 5,
) -> List[Tuple[int, int, int]]:
    """Localize ``(segment_id, t_a, t_r)`` using PACT equations (5)-(6).

    A regression anchor is the earliest pre-intervention state whose progress
    drops by more than ``delta_reg`` within at most ``regression_window`` steps.
    Recovery is the earliest point followed by ``recovery_k`` strictly positive
    progress increments. The fixed lookback is used only as a fallback.
    """
    predictions = None
    if progress_runner is not None and episode_buffer:
        predictions, _ = progress_runner.infer_episode(episode_buffer)
        predictions = np.asarray(predictions, dtype=np.float32)

    segments = []
    for marker in intervention_markers:
        intervention_step = int(marker["step_idx"])
        fallback = _fallback_interval(intervention_step, fallback_window)
        interval = None

        if predictions is not None and len(predictions) > intervention_step:
            anchor = None
            for t in range(intervention_step):
                max_lookahead = min(regression_window, intervention_step - t)
                if any(
                    predictions[t + offset] < predictions[t] - delta_reg
                    for offset in range(1, max_lookahead + 1)
                ):
                    anchor = t
                    break

            if anchor is not None:
                recovery = None
                for t in range(anchor + 1, intervention_step):
                    if t + recovery_k > intervention_step:
                        break
                    increments = np.diff(predictions[t : t + recovery_k + 1])
                    if np.all(increments > 0.0):
                        recovery = t
                        break
                interval = (
                    anchor,
                    recovery if recovery is not None else intervention_step - 1,
                )

        if interval is None:
            interval = fallback
        if interval is not None and interval[0] <= interval[1]:
            segments.append((int(marker["segment_id"]), *interval))
    return segments


def compute_position_weights(
    episode_len: int,
    segments: List[Tuple[int, int, int]],
    decay_rate: float,
    flat: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute paper equation (8) and the matching preference segment IDs."""
    weights = np.zeros(episode_len, dtype=np.float32)
    segment_ids = np.full(episode_len, -1, dtype=np.int32)
    for segment_id, start, end in segments:
        denominator = end - start
        for t in range(start, min(end + 1, episode_len)):
            weight = 1.0 if flat or denominator == 0 else float(
                np.exp(-decay_rate * (end - t) / denominator)
            )
            if weight >= weights[t]:
                weights[t] = weight
                segment_ids[t] = segment_id
    return weights, segment_ids


def _actor_start_step() -> int:
    if not FLAGS.checkpoint_path or not os.path.exists(FLAGS.checkpoint_path):
        return 0
    paths = sorted(
        glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer", "*.pkl")),
        key=lambda path: int(os.path.basename(path)[12:-4]),
    )
    if not paths:
        return 0
    return int(os.path.basename(paths[-1])[12:-4]) + 1


def actor(
    agent,
    data_store,
    intvn_data_store,
    preference_data_store,
    env,
    sampling_rng,
    include_grasp_penalty: bool = False,
):
    """Collect episodes and attach PACT localization metadata."""
    if FLAGS.eval_checkpoint_step:
        successes = 0
        durations = []
        state = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=state)
        for _ in range(FLAGS.eval_n_trajs):
            observation, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                action = agent.sample_actions(
                    observations=jax.device_put(observation), seed=key, argmax=True
                )
                action = np.asarray(jax.device_get(action))
                observation, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                if done:
                    successes += int(info.get("succeed", reward > 0))
                    durations.append(time.time() - start_time)
        print(f"success rate: {successes / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(durations)}")
        return

    data_stores = {
        "actor_env": data_store,
        "actor_env_intvn": intvn_data_store,
        "actor_env_pref": preference_data_store,
    }
    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=data_stores,
        wait_for_server=True,
        timeout_ms=3000,
    )

    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    progress_runner = None
    if FLAGS.progress_model_path and FLAGS.state_stats_path:
        from progress_model_inference import ProgressModelRunner

        progress_runner = ProgressModelRunner(
            model_path=FLAGS.progress_model_path,
            stats_path=FLAGS.state_stats_path,
            side_key=FLAGS.progress_side_key,
            wrist_key=FLAGS.progress_wrist_key,
            hidden_dim=FLAGS.progress_hidden_dim,
            device=FLAGS.progress_device,
        )
        print_green(f"Progress model loaded: {FLAGS.progress_model_path}")
    else:
        print_green(
            "Progress model unavailable; localization will use the fallback "
            f"window of {FLAGS.fallback_window} steps."
        )

    saved_transitions: List[Dict] = []
    saved_interventions: List[Dict] = []
    episode_buffer: List[Dict] = []
    intervention_markers: List[Dict] = []
    next_segment_id = 0

    observation, _ = env.reset()
    already_intervened = False
    running_return = 0.0
    intervention_count = 0
    intervention_steps = 0
    timer = Timer()

    progress = tqdm.tqdm(
        range(_actor_start_step(), config.max_steps), dynamic_ncols=True
    )
    for step in progress:
        timer.tick("total")
        with timer.context("sample_actions"):
            if step < config.random_steps:
                action = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                action = agent.sample_actions(
                    observations=jax.device_put(observation),
                    seed=key,
                    argmax=False,
                )
                action = np.asarray(jax.device_get(action))

        with timer.context("step_env"):
            policy_action = action.copy()
            next_observation, reward, terminated, truncated, info = env.step(action)
            info.pop("left", None)
            info.pop("right", None)

            if "intervene_action_eef" in info:
                human_action = info.pop("intervene_action_eef")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                    intervention_step = len(episode_buffer)
                    intervention_markers.append(
                        {
                            "step_idx": intervention_step,
                            "segment_id": next_segment_id,
                        }
                    )
                    preference_data_store.insert(
                        {
                            "observations": observation,
                            "human_actions": human_action,
                            "policy_actions": policy_action,
                            "segment_ids": np.int32(next_segment_id),
                        }
                    )
                    next_segment_id += 1
                already_intervened = True
                action = human_action
            else:
                already_intervened = False
                scale = (
                    np.asarray(config.action_scale)
                    if hasattr(config, "action_scale")
                    else None
                )
                if scale is not None and scale.ndim > 0:
                    zero_mask = scale == 0
                    if zero_mask.any():
                        action = action.copy()
                        action[: len(zero_mask)][zero_mask[: len(action)]] = 0.0

            running_return += reward
            transition = {
                "observations": observation,
                "actions": action,
                "next_observations": next_observation,
                "rewards": reward,
                "masks": 1.0 - terminated,
                "dones": terminated,
                "label": 2 if already_intervened else 1,
                "alpha_weight": 0.0,
                "segment_ids": -1,
                "_was_intervened": already_intervened,
            }
            if include_grasp_penalty and "grasp_penalty" in info:
                transition["grasp_penalty"] = info["grasp_penalty"]
            episode_buffer.append(transition)

            if already_intervened:
                intervention_transition = {
                    key: value
                    for key, value in transition.items()
                    if not key.startswith("_")
                }
                intvn_data_store.insert(intervention_transition)
                saved_interventions.append(intervention_transition)

            observation = next_observation
            if terminated or truncated:
                segments = localize_intervention_segments(
                    episode_buffer,
                    intervention_markers,
                    progress_runner=progress_runner,
                    regression_window=FLAGS.regression_window,
                    delta_reg=FLAGS.delta_reg,
                    recovery_k=FLAGS.recovery_k,
                    fallback_window=FLAGS.fallback_window,
                )
                position_weights, segment_ids = compute_position_weights(
                    len(episode_buffer),
                    segments,
                    FLAGS.correction_decay_rate,
                    flat=FLAGS.flat_alpha_correction,
                )

                for index, item in enumerate(episode_buffer):
                    replay_item = {
                        key: value
                        for key, value in item.items()
                        if not key.startswith("_")
                    }
                    replay_item["alpha_weight"] = float(position_weights[index])
                    replay_item["segment_ids"] = int(segment_ids[index])
                    data_store.insert(replay_item)
                    saved_transitions.append(replay_item)

                episode_length = len(episode_buffer)
                nonzero_weights = position_weights[position_weights > 0]
                episode_stats = {
                    "episode/return": running_return,
                    "episode/length": episode_length,
                    "episode/success": float(info.get("succeed", reward > 0)),
                    "episode/intervention_rate": intervention_steps
                    / max(episode_length, 1),
                    "episode/intervention_count": intervention_count,
                    "episode/localized_segment_count": len(segments),
                    "episode/localized_ratio": float(
                        np.sum(position_weights > 0) / max(episode_length, 1)
                    ),
                    "episode/mean_position_weight": float(nonzero_weights.mean())
                    if len(nonzero_weights)
                    else 0.0,
                    "episode/average_intervention_length": intervention_steps
                    / max(intervention_count, 1),
                }
                info.setdefault("episode", {}).update(episode_stats)
                client.request("send-stats", {"environment": info})

                progress.set_description(f"last return: {running_return:.2f}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                already_intervened = False
                episode_buffer = []
                intervention_markers = []
                client.update()

                if config.buffer_period > 0 and FLAGS.checkpoint_path:
                    buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
                    intervention_path = os.path.join(
                        FLAGS.checkpoint_path, "demo_buffer"
                    )
                    os.makedirs(buffer_path, exist_ok=True)
                    os.makedirs(intervention_path, exist_ok=True)
                    if saved_transitions:
                        with open(
                            os.path.join(buffer_path, f"transitions_{step}.pkl"),
                            "wb",
                        ) as file:
                            pickle.dump(saved_transitions, file)
                        saved_transitions = []
                    if saved_interventions:
                        with open(
                            os.path.join(
                                intervention_path, f"transitions_{step}.pkl"
                            ),
                            "wb",
                        ) as file:
                            pickle.dump(saved_interventions, file)
                        saved_interventions = []
                observation, _ = env.reset()

        timer.tock("total")
        if step % config.log_period == 0:
            client.request("send-stats", {"timer": timer.get_average_times()})


def _learner_start_step() -> int:
    if not FLAGS.checkpoint_path or not os.path.exists(FLAGS.checkpoint_path):
        return 0
    latest = checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
    return int(os.path.basename(latest)[11:]) + 1 if latest else 0


def learner(
    agent,
    replay_buffer: MemoryEfficientReplayBufferDataStore,
    intervention_buffer: MemoryEfficientReplayBufferDataStore,
    preference_buffer: PreferenceBufferDataStore,
    wandb_logger=None,
):
    """Run counterfactual critic correction and preference policy updates."""
    start_step = _learner_start_step()
    current_step = start_step

    def stats_callback(request_type: str, payload: dict) -> dict:
        assert request_type == "send-stats", f"Invalid request type: {request_type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=current_step)
        return {}

    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.register_data_store("actor_env_intvn", intervention_buffer)
    server.register_data_store("actor_env_pref", preference_buffer)
    server.start(threaded=True)

    progress = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling replay buffer",
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        progress.update(len(replay_buffer) - progress.n)
        time.sleep(1)
    progress.update(len(replay_buffer) - progress.n)
    progress.close()

    server.publish_network(agent.state.params)
    print_green("Sent initial network to actor.")

    replay_iterator = replay_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True},
        device=sharding.replicate(),
    )
    intervention_iterator = intervention_buffer.get_iterator(
        sample_args={"batch_size": config.batch_size // 2, "pack_obs": True},
        device=sharding.replicate(),
    )
    timer = Timer()

    if isinstance(agent, SACAgentHybridSingleArm):
        critic_networks = frozenset({"critic", "grasp_critic"})
        all_networks = frozenset(
            {"critic", "grasp_critic", "actor", "temperature"}
        )
    else:
        critic_networks = frozenset({"critic"})
        all_networks = frozenset({"critic", "actor", "temperature"})

    def sample_rlpd_batch():
        online_batch = next(replay_iterator)
        intervention_batch = next(intervention_iterator)
        return concat_batches(online_batch, intervention_batch, axis=0)

    for current_step in tqdm.tqdm(
        range(start_step, config.max_steps),
        dynamic_ncols=True,
        desc="learner_pact",
    ):
        preference_ready = len(preference_buffer) > 0

        for _ in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = sample_rlpd_batch()
            with timer.context("train_critics"):
                if preference_ready:
                    matched = preference_buffer.get_by_segment_ids(
                        np.asarray(batch["segment_ids"])
                    )
                    agent, _ = agent.update_with_preference(
                        batch,
                        matched,
                        preference_batch=None,
                        networks_to_update=critic_networks,
                    )
                else:
                    agent, _ = agent.update(
                        batch, networks_to_update=critic_networks
                    )

        with timer.context("train"):
            batch = sample_rlpd_batch()
            if preference_ready:
                matched = preference_buffer.get_by_segment_ids(
                    np.asarray(batch["segment_ids"])
                )
                preference_batch = preference_buffer.sample(
                    FLAGS.preference_batch_size
                )
                agent, update_info = agent.update_with_preference(
                    batch,
                    matched,
                    preference_batch=preference_batch,
                    networks_to_update=all_networks,
                )
            else:
                agent, update_info = agent.update(
                    batch, networks_to_update=all_networks
                )

        update_info["preference_update_enabled"] = float(preference_ready)
        if current_step > 0 and current_step % config.steps_per_update == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if current_step % config.log_period == 0 and wandb_logger:
            critic_keys = (
                "corrected_critic",
                "critic_loss",
                "predicted_qs",
                "target_qs",
                "uncorrected",
                "correction_",
                "A_cf",
                "mean_alpha",
                "alpha_nonzero",
                "rewards",
            )
            counterfactual_keys = (
                "q_human",
                "q_policy",
                "q_gap",
                "A_cf_raw",
                "A_cf_batch",
                "pref_match",
            )
            policy_keys = (
                "actor_loss",
                "rlpd_actor",
                "preference_",
                "entropy",
                "temperature",
            )
            critic_info = {
                f"critic/{key}": value
                for key, value in update_info.items()
                if key.startswith(critic_keys)
            }
            counterfactual_info = {
                f"counterfactual/{key}": value
                for key, value in update_info.items()
                if key.startswith(counterfactual_keys)
            }
            policy_info = {
                f"policy/{key}": value
                for key, value in update_info.items()
                if key.startswith(policy_keys)
            }
            known_keys = critic_keys + counterfactual_keys + policy_keys
            other_info = {
                key: value
                for key, value in update_info.items()
                if not key.startswith(known_keys)
            }
            wandb_logger.log(
                {
                    **critic_info,
                    **counterfactual_info,
                    **policy_info,
                    **other_info,
                    "train/preference_buffer_size": len(preference_buffer),
                },
                step=current_step,
            )
            wandb_logger.log(
                {"timer": timer.get_average_times()}, step=current_step
            )

        if (
            current_step > 0
            and config.checkpoint_period
            and current_step % config.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path),
                agent.state,
                step=current_step,
                keep=100,
            )


def _load_transition_file(path, destination, include_grasp_penalty):
    with open(path, "rb") as file:
        transitions = pickle.load(file)
    for transition in transitions:
        if "infos" in transition and "grasp_penalty" in transition["infos"]:
            transition["grasp_penalty"] = transition["infos"]["grasp_penalty"]
        transition.setdefault("alpha_weight", 0.0)
        transition.setdefault("segment_ids", -1)
        if include_grasp_penalty:
            transition.setdefault("grasp_penalty", 0.0)
        destination.insert(transition)


def main(_):
    global config
    from experiments.mappings import CONFIG_MAPPING

    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError(f"Unknown experiment: {FLAGS.exp_name}")
    if FLAGS.learner == FLAGS.actor:
        raise ValueError("Select exactly one of --learner or --actor.")

    config = CONFIG_MAPPING[FLAGS.exp_name]()
    if config.batch_size % num_devices != 0:
        raise ValueError("Batch size must be divisible by the JAX device count.")

    random_key = jax.random.PRNGKey(FLAGS.seed)
    random_key, sampling_key = jax.random.split(random_key)
    use_classifier = bool(getattr(config, "classifier_keys", []))
    if not use_classifier:
        print_green("Reward classifier disabled because no classifier keys are set.")

    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=use_classifier,
        stack_obs_num=2,
    )
    env = RecordEpisodeStatistics(env)

    if config.setup_mode in ("single-arm-fixed-gripper", "dual-arm-fixed-gripper"):
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == "single-arm-learned-gripper":
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unsupported setup mode: {config.setup_mode}")

    agent_config = dict(agent.config)
    agent_config["epsilon"] = FLAGS.epsilon
    agent_config["preference_loss_weight"] = FLAGS.preference_loss_weight
    agent_config["flat_alpha_correction"] = FLAGS.flat_alpha_correction
    agent = agent.replace(config=agent_config)
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )

    latest_checkpoint = None
    if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path):
        latest_checkpoint = checkpoints.latest_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path)
        )
    if latest_checkpoint:
        input("Checkpoint found. Press Enter to resume training.")
        state = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path), agent.state
        )
        agent = agent.replace(state=state)
        print_green(f"Loaded checkpoint {os.path.basename(latest_checkpoint)}.")

    if FLAGS.learner:
        sampling_key = jax.device_put(
            sampling_key, device=sharding.replicate()
        )
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_alpha_correction=True,
            include_segment_ids=True,
            include_grasp_penalty=include_grasp_penalty,
        )
        run_description = (
            f"{FLAGS.exp_name}_pact_{FLAGS.run_tag}"
            if FLAGS.run_tag
            else f"{FLAGS.exp_name}_pact"
        )
        wandb_logger = make_wandb_logger(
            project="pact", description=run_description, debug=FLAGS.debug
        )
        intervention_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_alpha_correction=True,
            include_segment_ids=True,
            include_grasp_penalty=include_grasp_penalty,
        )
        preference_buffer = PreferenceBufferDataStore(capacity=10000)

        if not FLAGS.demo_path:
            raise ValueError("At least one --demo_path is required for the learner.")
        for path in FLAGS.demo_path:
            _load_transition_file(path, intervention_buffer, include_grasp_penalty)

        if FLAGS.checkpoint_path:
            for path in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "buffer", "*.pkl")
            ):
                _load_transition_file(path, replay_buffer, include_grasp_penalty)
            for path in glob.glob(
                os.path.join(FLAGS.checkpoint_path, "demo_buffer", "*.pkl")
            ):
                _load_transition_file(path, intervention_buffer, include_grasp_penalty)

        print_banner(
            "PACT",
            [
                f"correction_decay_rate = {FLAGS.correction_decay_rate}",
                f"epsilon = {FLAGS.epsilon}",
                f"preference_loss_weight = {FLAGS.preference_loss_weight}",
                f"preference_batch_size = {FLAGS.preference_batch_size}",
                f"regression_window = {FLAGS.regression_window}",
                f"delta_reg = {FLAGS.delta_reg}",
                f"recovery_k = {FLAGS.recovery_k}",
                f"fallback_window = {FLAGS.fallback_window}",
                f"progress_model = {FLAGS.progress_model_path or 'fallback'}",
                "module_3 = bounded_mean_preference_learning",
            ],
        )
        learner(
            agent,
            replay_buffer,
            intervention_buffer,
            preference_buffer,
            wandb_logger,
        )
    else:
        sampling_key = jax.device_put(sampling_key, sharding.replicate())
        actor(
            agent,
            QueuedDataStore(20000),
            QueuedDataStore(20000),
            QueuedDataStore(10000),
            env,
            sampling_key,
            include_grasp_penalty=include_grasp_penalty,
        )


if __name__ == "__main__":
    app.run(main)
