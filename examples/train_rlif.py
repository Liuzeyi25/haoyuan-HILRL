#!/usr/bin/env python3
"""
train_rlif.py
=============
HIL-SERL + Intervention Penalty (HIL-SERL+IP) 训练脚本。

基于 RLIF (Luo et al.) 的核心思想——通过惩罚导致干预的行为来引导 RL 学习。
仅保留一个 replay buffer，训练时从中全量采样。

算法机制：
  1. 人类通过 spacemouse/gello 实时干预，覆盖策略动作
  2. 所有 transition 写入唯一 replay buffer，reward = 0
  3. 干预首次触发 → 回溯上一条 transition：reward 改为 -1，重新插入 buffer
  4. Learner 端仅从 replay buffer 采样（batch_size 全量），不做 50/50 拆分
  5. 任务成功 reward = 0（不依赖环境奖励）

与 train_rlpd.py 的区别：
  - 无 demo buffer / intvn_data_store
  - 奖励二值化：0（正常步）/ -1（触发干预的步）
  - 训练采样：仅 replay buffer，不做 50/50 concat
  - 新增 --intervention_penalty flag（默认 -1.0）
"""

import glob
import time
import jax

import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from flax import config as flax_config
flax_config.update('flax_use_orbax_checkpointing', False)
import os
import copy
import pickle as pkl
from gymnasium.wrappers import RecordEpisodeStatistics
from natsort import natsorted

from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.agents.continuous.sac_hybrid_single import SACAgentHybridSingleArm
from serl_launcher.agents.continuous.sac_hybrid_dual import SACAgentHybridDualArm
from serl_launcher.utils.timer_utils import Timer
from serl_launcher.utils.train_utils import concat_batches

from agentlace.trainer import TrainerServer, TrainerClient
from agentlace.data.data_store import QueuedDataStore

from serl_launcher.utils.launcher import (
    make_sac_pixel_agent,
    make_sac_pixel_agent_hybrid_single_arm,
    make_sac_pixel_agent_hybrid_dual_arm,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS

# ── 基础 flags（与 train_rlpd.py 对齐）────────────────────────────────────
flags.DEFINE_string("exp_name", None, "Name of experiment corresponding to folder.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_boolean("learner", False, "Whether this is a learner.")
flags.DEFINE_boolean("actor", False, "Whether this is an actor.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_multi_string("demo_path", None, "Path to the demo data.（RLIF 模式下仅用于预加载已有 buffer，不单独维护 demo buffer）")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")
flags.DEFINE_integer("eval_checkpoint_step", 0, "Step to evaluate the checkpoint.")
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_boolean("save_video", False, "Save video.")
flags.DEFINE_boolean("eval", False, "Whether to run in eval mode.")
flags.DEFINE_integer("eval_steps", 0, "Step of checkpoint to load for eval mode.")
flags.DEFINE_integer("eval_episodes", 10, "Number of episodes to evaluate in eval mode.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

# ---- Run tag: sampling + cov + timestamp (set by launch script) ----
flags.DEFINE_string(
    "run_tag", "",
    "Optional tag appended to wandb run name, e.g. 'none__nocov__0302_143000'.",
)

# ── HIL-SERL+IP 特有 flag ─────────────────────────────────────────────────
flags.DEFINE_float(
    "intervention_penalty", -1.0,
    "干预回溯惩罚值。干预首次触发时，上一步 transition 的 reward 被替换为此值并重新写入 buffer。"
    "默认 -1.0（RLIF 风格）。设为 0 即退化为标准 HIL-SERL。",
)


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


def actor(agent, data_store, env, sampling_rng):
    """
    Actor 循环（--actor 模式）。

    RLIF 风格：
      - 所有 transition reward = 0（任务成功亦是 0）
      - 干预首次触发 → 回溯上一步 reward = -1 重新插入 buffer
      - 仅维护一个 replay buffer，无 demo buffer / intvn_data_store 分离
    """
    if FLAGS.eval_checkpoint_step:
        success_counter = 0
        time_list = []

        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
            step=FLAGS.eval_checkpoint_step,
        )
        agent = agent.replace(state=ckpt)

        for episode in range(FLAGS.eval_n_trajs):
            obs, _ = env.reset()
            done = False
            start_time = time.time()
            while not done:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    argmax=False,
                    seed=key
                )
                actions = np.asarray(jax.device_get(actions))

                next_obs, reward, done, truncated, info = env.step(actions)
                obs = next_obs

                if done:
                    if reward:
                        dt = time.time() - start_time
                        time_list.append(dt)
                        print(dt)

                    success_counter += reward
                    print(reward)
                    print(f"{success_counter}/{episode + 1}")

        print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
        print(f"average time: {np.mean(time_list)}")
        return  # after done eval, return and exit

    start_step = (
        int(os.path.basename(natsorted(glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")))[-1])[12:-4]) + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )

    # RLIF: 仅注册一个 data store（replay buffer），无 intvn_data_store
    datastore_dict = {
        "actor_env": data_store,
    }

    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(),
        data_stores=datastore_dict,
        wait_for_server=True,
        timeout_ms=10000,
    )

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    transitions = []

    obs, _ = env.reset()
    done = False

    # training loop
    timer = Timer()
    running_return = 0.0
    already_intervened = False
    intervention_count = 0
    intervention_steps = 0
    episode_steps = 0

    pbar = tqdm.tqdm(range(start_step, config.max_steps), dynamic_ncols=True)
    for step in pbar:
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < config.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    argmax=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):

            next_obs, reward, done, truncated, info = env.step(actions)
            if "left" in info:
                info.pop("left")
            if "right" in info:
                info.pop("right")

            # RLIF: override the action with the intervention action
            if "intervene_action_eef" in info:
                actions = info.pop("intervene_action_eef")
                intervention_steps += 1
                if not already_intervened:
                    intervention_count += 1
                    # ═══════════════════════════════════════════════════════════
                    # [RLIF 回溯惩罚] 干预首次触发 → 上一步 reward = -1
                    # ═══════════════════════════════════════════════════════════
                    if len(transitions) > 0:
                        prev_tr = transitions[-1].copy()
                        prev_tr["rewards"] = FLAGS.intervention_penalty
                        data_store.insert(prev_tr)
                already_intervened = True
            else:
                already_intervened = False
                # 策略动作存入 buffer 前，将 action_scale==0 的维度置 0
                _scale = np.asarray(config.action_scale) if hasattr(config, 'action_scale') else None
                if _scale is not None and _scale.ndim > 0:
                    _zero_mask = (_scale == 0)
                    if _zero_mask.any():
                        actions = actions.copy()
                        actions[:len(_zero_mask)][_zero_mask[:len(actions)]] = 0.0

            running_return += reward
            episode_steps += 1

            # RLIF: 所有 transition reward = 0（丢弃环境 reward）
            transition = dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=0.0,                       # ← RLIF: reward 恒为 0
                masks=1.0 - done,
                dones=done,
            )
            if 'grasp_penalty' in info:
                transition['grasp_penalty'] = info['grasp_penalty']
            data_store.insert(transition)
            transitions.append(transition)

            obs = next_obs
            if done or truncated:
                trajectory_length = episode_steps
                human_intervention_ratio = intervention_steps / max(trajectory_length, 1)
                info["episode"]["intervention_count"] = intervention_count
                info["episode"]["intervention_steps"] = intervention_steps
                info["episode"]["intervention_rate"] = human_intervention_ratio
                info["episode"]["human_intervention_step_ratio"] = human_intervention_ratio
                info["episode"]["trajectory_length"] = trajectory_length
                stats = {"environment": info}  # send stats to the learner to log
                client.request("send-stats", stats)
                pbar.set_description(f"last return: {running_return}")
                running_return = 0.0
                intervention_count = 0
                intervention_steps = 0
                episode_steps = 0
                already_intervened = False
                client.update()

                # Flush transitions to disk per episode to prevent memory growth
                if config.buffer_period > 0 and FLAGS.checkpoint_path:
                    buffer_path = os.path.join(FLAGS.checkpoint_path, "buffer")
                    os.makedirs(buffer_path, exist_ok=True)
                    if transitions:
                        with open(os.path.join(buffer_path, f"transitions_{step}.pkl"), "wb") as f:
                            pkl.dump(transitions, f)
                        transitions = []

                obs, _ = env.reset()

        timer.tock("total")

        if step % config.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)


##############################################################################


def eval_policy(agent, env, sampling_rng):
    """
    Eval loop: load a checkpoint and run FLAGS.eval_episodes episodes.
    - 按 's' 键：wrapper 触发 done=True + succeed=True，计为成功
    - 按 'f' 键：wrapper 触发 done=True + succeed=False，提前 reset
    Prints per-episode reward and final success rate.
    """
    assert FLAGS.checkpoint_path, "Must provide --checkpoint_path for eval mode."
    assert FLAGS.eval_steps > 0, "Must provide --eval_steps for eval mode."

    ckpt = checkpoints.restore_checkpoint(
        os.path.abspath(FLAGS.checkpoint_path),
        agent.state,
        step=FLAGS.eval_steps,
    )
    agent = agent.replace(state=ckpt)
    print_green(f"Loaded checkpoint at step {FLAGS.eval_steps} for eval.")
    print_green("按 's' 标记成功, 按 'f' 提前 reset（失败）")

    success_counter = 0
    episode_returns = []
    episode_lengths = []
    time_list = []

    for episode in range(FLAGS.eval_episodes):
        obs, _ = env.reset()
        done = False
        ep_return = 0.0
        ep_length = 0
        start_time = time.time()
        succeeded = False

        while not done:
            sampling_rng, key = jax.random.split(sampling_rng)
            actions = agent.sample_actions(
                observations=jax.device_put(obs),
                argmax=True,   # eval 时使用确定性动作
                seed=key,
            )
            actions = np.asarray(jax.device_get(actions))
            obs, reward, done, truncated, info = env.step(actions)
            ep_return += reward
            ep_length += 1

            # wrapper 的 's'/'f' 键会把 done 置为 True
            # 用 info['succeed'] 判断是成功还是失败触发的 done
            if done or truncated:
                succeeded = bool(info.get('succeed', reward > 0))
            done = done or truncated

        elapsed = time.time() - start_time
        time_list.append(elapsed)
        episode_returns.append(ep_return)
        episode_lengths.append(ep_length)
        if succeeded:
            success_counter += 1

        status = "✅ 成功" if succeeded else "❌ 失败/reset"
        print_green(
            f"Episode {episode + 1}/{FLAGS.eval_episodes} {status} | "
            f"return={ep_return:.2f} | length={ep_length} | "
            f"time={elapsed:.1f}s"
        )

    print_green(
        f"===== Eval done | success={success_counter}/{FLAGS.eval_episodes} "
        f"({100*success_counter/FLAGS.eval_episodes:.1f}%) | "
        f"avg_return={np.mean(episode_returns):.2f} | "
        f"avg_length={np.mean(episode_lengths):.1f} | "
        f"avg_time={np.mean(time_list):.1f}s ====="
    )


##############################################################################


def learner(rng, agent, replay_buffer, wandb_logger=None):
    """
    Learner 循环（--learner 模式）。

    RLIF 风格：仅从 replay buffer 全量采样（batch_size），不做 50/50 拆分。
    无 demo buffer。
    """
    start_step = (
        int(os.path.basename(checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path)))[11:])
        + 1
        if FLAGS.checkpoint_path and os.path.exists(FLAGS.checkpoint_path)
        else 0
    )
    step = start_step

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None:
            wandb_logger.log(payload, step=step)
        return {}  # not expecting a response

    # RLIF: 仅注册一个 data store
    server = TrainerServer(make_trainer_config(), request_callback=stats_callback)
    server.register_data_store("actor_env", replay_buffer)
    server.start(threaded=True)

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=config.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < config.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)
    pbar.close()

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # RLIF: 仅从 replay buffer 全量采样（无 demo buffer）
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,   # ← 全量采样，不加 demo
            "pack_obs": True,
        },
        device=sharding.replicate(),
    )

    timer = Timer()
    sampling_rng = jax.random.PRNGKey(42)

    if isinstance(agent, SACAgent):
        train_critic_networks_to_update = frozenset({"critic"})
        train_networks_to_update = frozenset({"critic", "actor", "temperature"})
    else:
        train_critic_networks_to_update = frozenset({"critic", "grasp_critic"})
        train_networks_to_update = frozenset({"critic", "grasp_critic", "actor", "temperature"})

    for step in tqdm.tqdm(
        range(start_step, config.max_steps), dynamic_ncols=True, desc="learner"
    ):
        for critic_step in range(config.cta_ratio - 1):
            with timer.context("sample_replay_buffer"):
                batch = next(replay_iterator)

            with timer.context("train_critics"):
                agent, critics_info = agent.update(
                    batch,
                    networks_to_update=train_critic_networks_to_update,
                )

        with timer.context("train"):
            batch = next(replay_iterator)
            agent, update_info = agent.update(
                batch,
                networks_to_update=train_networks_to_update,
            )
        # publish the updated network
        if step > 0 and step % (config.steps_per_update) == 0:
            agent = jax.block_until_ready(agent)
            server.publish_network(agent.state.params)

        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=step)
            wandb_logger.log({"timer": timer.get_average_times()}, step=step)

        if (
            step > 0
            and config.checkpoint_period
            and step % config.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.checkpoint_path), agent.state, step=step, keep=100
            )


##############################################################################


def main(_):
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()

    assert config.batch_size % num_devices == 0
    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)
    rng, sampling_rng = jax.random.split(rng)

    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    env = config.get_environment(
        fake_env=FLAGS.learner,
        save_video=FLAGS.save_video,
        classifier=False,
        stack_obs_num=2,
    )
    env = RecordEpisodeStatistics(env)

    rng, sampling_rng = jax.random.split(rng)

    if config.setup_mode == 'single-arm-fixed-gripper' or config.setup_mode == 'dual-arm-fixed-gripper':
        agent: SACAgent = make_sac_pixel_agent(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = False
    elif config.setup_mode == 'single-arm-learned-gripper':
        agent: SACAgentHybridSingleArm = make_sac_pixel_agent_hybrid_single_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    elif config.setup_mode == 'dual-arm-learned-gripper':
        agent: SACAgentHybridDualArm = make_sac_pixel_agent_hybrid_dual_arm(
            seed=FLAGS.seed,
            sample_obs=env.observation_space.sample(),
            sample_action=env.action_space.sample(),
            image_keys=config.image_keys,
            encoder_type=config.encoder_type,
            discount=config.discount,
        )
        include_grasp_penalty = True
    else:
        raise NotImplementedError(f"Unknown setup mode: {config.setup_mode}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent = jax.device_put(
        jax.tree_util.tree_map(jnp.array, agent), sharding.replicate()
    )

    if FLAGS.checkpoint_path is not None and os.path.exists(FLAGS.checkpoint_path):
        input("Checkpoint path already exists. Press Enter to resume training.")
        ckpt = checkpoints.restore_checkpoint(
            os.path.abspath(FLAGS.checkpoint_path),
            agent.state,
        )
        agent = agent.replace(state=ckpt)
        ckpt_number = os.path.basename(
            checkpoints.latest_checkpoint(os.path.abspath(FLAGS.checkpoint_path))
        )[11:]
        print_green(f"Loaded previous checkpoint at step {ckpt_number}.")

    def create_replay_buffer_and_wandb_logger():
        replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
            include_grasp_penalty=include_grasp_penalty,
        )
        # set up wandb and logging
        _wandb_desc = (
            f"{FLAGS.exp_name}__{FLAGS.run_tag}" if FLAGS.run_tag else FLAGS.exp_name
        )
        wandb_logger = make_wandb_logger(
            project="hil-serl",
            description=_wandb_desc,
            debug=FLAGS.debug,
        )
        return replay_buffer, wandb_logger

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer, wandb_logger = create_replay_buffer_and_wandb_logger()

        # RLIF: 如果有 demo 数据，直接预加载进 replay buffer（不维护独立 demo buffer）
        if FLAGS.demo_path is not None:
            for path in FLAGS.demo_path:
                with open(path, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        if 'infos' in transition and 'grasp_penalty' in transition['infos']:
                            transition['grasp_penalty'] = transition['infos']['grasp_penalty']
                        replay_buffer.insert(transition)
            print_green(f"demo data loaded into replay buffer. buffer size: {len(replay_buffer)}")

        if FLAGS.checkpoint_path is not None and os.path.exists(
            os.path.join(FLAGS.checkpoint_path, "buffer")
        ):
            for file in glob.glob(os.path.join(FLAGS.checkpoint_path, "buffer/*.pkl")):
                with open(file, "rb") as f:
                    transitions = pkl.load(f)
                    for transition in transitions:
                        replay_buffer.insert(transition)
            print_green(
                f"Loaded previous buffer data. Replay buffer size: {len(replay_buffer)}"
            )

        # learher loop
        print_green("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            wandb_logger=wandb_logger,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(20000)

        # actor loop
        print_green("starting actor loop")
        actor(
            agent,
            data_store,
            env,
            sampling_rng,
        )

    elif FLAGS.eval:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        # eval mode: load checkpoint and run deterministic rollouts
        print_green("starting eval loop")
        eval_policy(agent, env, sampling_rng)

    else:
        raise NotImplementedError("Must be either a learner, actor, or eval")


if __name__ == "__main__":
    app.run(main)
