"""JAX implementation of Model-based Intervention Learning (MILE).

This agent is deliberately separate from the SAC / HIL-SERL agents.  MILE is
an imitation-learning algorithm: it learns a robot policy ``pi_theta`` and a
separate human mental model ``pi_hat_xi`` from the same mixed-control rollout
dataset.  The public MILE implementation jointly optimises both networks with
the intervention BCE and the intervention-action NLL; this file preserves that
behaviour.

The A1X port uses a continuous seven-dimensional action distribution.  Action
dimensions whose controller scale is zero are excluded with ``action_mask``;
this keeps fixed orientation dimensions out of the MILE likelihood while still
allowing the continuous gripper action to be modelled.
"""

from copy import deepcopy
from functools import partial
from typing import Iterable, Optional

import flax
import flax.linen as nn
from flax.core import FrozenDict, frozen_dict
import jax
import jax.numpy as jnp
import jax.scipy as jsp
import optax

from serl_launcher.common.common import JaxRLTrainState, ModuleDict, nonpytree_field
from serl_launcher.common.typing import Batch, PRNGKey
from serl_launcher.networks.actor_critic_nets import Policy
from serl_launcher.networks.mlp import MLP


_LOG_2PI = float(jnp.log(2.0 * jnp.pi))
_LOG_STD_MIN = -20.0
_LOG_STD_MAX = 2.0


def _masked_diag_log_prob(
    actions: jnp.ndarray,
    means: jnp.ndarray,
    log_stds: jnp.ndarray,
    action_mask: jnp.ndarray,
) -> jnp.ndarray:
    """Log density of an independent Normal restricted to active action dims."""
    normalized = (actions - means) * jnp.exp(-log_stds)
    per_dim_log_prob = -0.5 * (
        normalized**2 + 2.0 * log_stds + _LOG_2PI
    )
    return jnp.sum(per_dim_log_prob * action_mask, axis=-1)


class MILEHistoryEncodingWrapper(nn.Module):
    """Encode every frame in a stacked A1X observation.

    The standard SERL ``EncodingWrapper`` intentionally keeps only the latest
    RGB frame.  MILE's real-robot configuration instead concatenates the
    current observation with the previous three observations, so this wrapper
    flattens a ``(B, T, H, W, C)`` image stack only *after* encoding all T
    frames.  It is private to MILE and does not change existing baselines.
    """

    encoder: dict
    use_proprio: bool
    encoder_is_pretrained: bool = True
    proprio_latent_dim: int = 64
    image_keys: Iterable[str] = ("image",)

    @nn.compact
    def __call__(
        self,
        observations,
        train: bool = False,
        stop_gradient: bool = False,
    ) -> jnp.ndarray:
        encoded_images = []
        for image_key in self.image_keys:
            image = observations[image_key]

            def encode_frames(frames):
                # PreTrainedResNetEncoder has an ``encode`` switch because it
                # wraps a frozen backbone.  The from-scratch ResNetEncoder does
                # not expose that argument.
                if self.encoder_is_pretrained:
                    return self.encoder[image_key](frames, train=train, encode=True)
                return self.encoder[image_key](frames, train=train)

            # Learner batch: (B, T, H, W, C).  Evaluate the frozen visual
            # encoder on B*T frames, then retain the full ordered history.
            if image.ndim == 5:
                batch_size, history, height, width, channels = image.shape
                flat_image = image.reshape(batch_size * history, height, width, channels)
                features = encode_frames(flat_image)
                features = features.reshape(batch_size, history, -1).reshape(
                    batch_size, -1
                )
            # Live environment observation: (T, H, W, C).
            elif image.ndim == 4:
                features = encode_frames(image)
                features = features.reshape(-1)
            else:
                raise ValueError(
                    f"{image_key} must be a stacked image with 4 or 5 dims; "
                    f"got shape {image.shape}."
                )

            if stop_gradient:
                features = jax.lax.stop_gradient(features)
            encoded_images.append(features)

        encoded = jnp.concatenate(encoded_images, axis=-1)

        if self.use_proprio:
            state = observations["state"]
            if state.ndim == 3:  # (B, T, D)
                state = state.reshape(state.shape[0], -1)
            elif state.ndim == 2:  # (T, D)
                state = state.reshape(-1)
            else:
                raise ValueError(
                    "MILE expects stacked proprioception with shape (T, D) or "
                    f"(B, T, D); got {state.shape}."
                )
            state = nn.Dense(
                self.proprio_latent_dim,
                kernel_init=nn.initializers.xavier_uniform(),
            )(state)
            state = nn.LayerNorm()(state)
            state = nn.tanh(state)
            encoded = jnp.concatenate([encoded, state], axis=-1)

        return encoded


def _make_history_encoder(
    encoder_type: str,
    image_keys: Iterable[str],
    use_proprio: bool,
) -> MILEHistoryEncodingWrapper:
    """Build one independent visual/history encoder for one MILE network."""
    from serl_launcher.vision.resnet_v1 import (
        PreTrainedResNetEncoder,
        resnetv1_configs,
    )

    if encoder_type == "resnet-pretrained":
        pretrained_encoder = resnetv1_configs["resnetv1-10-frozen"](
            pre_pooling=True,
            name="pretrained_encoder",
        )
        encoders = {
            image_key: PreTrainedResNetEncoder(
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
                pretrained_encoder=pretrained_encoder,
                name=f"encoder_{image_key}",
            )
            for image_key in image_keys
        }
    elif encoder_type == "resnet":
        encoders = {
            image_key: resnetv1_configs["resnetv1-10"](
                pooling_method="spatial_learned_embeddings",
                num_spatial_blocks=8,
                bottleneck_dim=256,
                pre_pooling=False,
                name=f"encoder_{image_key}",
            )
            for image_key in image_keys
        }
    else:
        raise NotImplementedError(f"Unknown MILE encoder_type: {encoder_type}")

    return MILEHistoryEncodingWrapper(
        encoder=encoders,
        use_proprio=use_proprio,
        encoder_is_pretrained=(encoder_type == "resnet-pretrained"),
        image_keys=tuple(image_keys),
    )


def _make_policy(
    *,
    encoder_type: str,
    image_keys: Iterable[str],
    action_dim: int,
    hidden_dims: Iterable[int],
    use_proprio: bool,
) -> Policy:
    """Create one policy; callers must invoke this separately for theta/xi."""
    return Policy(
        encoder=_make_history_encoder(
            encoder_type=encoder_type,
            image_keys=image_keys,
            use_proprio=use_proprio,
        ),
        network=MLP(
            hidden_dims=tuple(hidden_dims),
            activations=nn.tanh,
            activate_final=True,
            use_layer_norm=False,
            dropout_rate=None,
        ),
        action_dim=action_dim,
        tanh_squash_distribution=False,
        std_parameterization="exp",
        std_min=1e-5,
        std_max=5.0,
    )


class MILEAgent(flax.struct.PyTreeNode):
    """A single TrainState containing independent policy and mental model."""

    state: JaxRLTrainState
    config: dict = nonpytree_field()

    def _normal_params(
        self,
        params,
        observations,
        *,
        name: str,
        rng,
        train: bool,
    ):
        distribution = self.state.apply_fn(
            {"params": params},
            observations,
            temperature=1.0,
            train=train,
            non_squash_distribution=True,
            rngs={"dropout": rng},
            name=name,
        )
        means = distribution.mean()
        log_stds = jnp.log(jnp.maximum(distribution.stddev(), 1e-8))
        return means, log_stds

    def _mile_terms(self, params, observations, rng, *, train: bool):
        """Port of ``mile/computational_model.py`` for continuous actions."""
        rng, pi_forward_key, mental_forward_key, pi_sample_key, mental_sample_key = (
            jax.random.split(rng, 5)
        )
        pi_mean, pi_log_std = self._normal_params(
            params,
            observations,
            name="actor",
            rng=pi_forward_key,
            train=train,
        )
        mental_mean, mental_log_std = self._normal_params(
            params,
            observations,
            name="mental_model",
            rng=mental_forward_key,
            train=train,
        )

        num_samples = self.config["mc_samples"]
        action_mask = jnp.asarray(self.config["action_mask"], dtype=pi_mean.dtype)

        # ``rsample`` equivalents: do not stop gradients through either
        # network.  The public MILE code has one Adam optimizer over both.
        mental_eps = jax.random.normal(
            mental_sample_key, (num_samples,) + mental_mean.shape
        )
        mental_samples = mental_mean[None] + jnp.exp(mental_log_std)[None] * mental_eps
        mental_expectation = jnp.mean(
            _masked_diag_log_prob(
                mental_samples,
                pi_mean[None],
                pi_log_std[None],
                action_mask,
            ),
            axis=0,
        )

        pi_eps = jax.random.normal(pi_sample_key, (num_samples,) + pi_mean.shape)
        pi_samples = pi_mean[None] + jnp.exp(pi_log_std)[None] * pi_eps
        pi_log_probs = _masked_diag_log_prob(
            pi_samples,
            pi_mean[None],
            pi_log_std[None],
            action_mask,
        )

        standardized_score = (
            pi_log_probs
            - mental_expectation[None]
            - self.config["intervention_cost"]
        ) / self.config["intervention_scale"]
        intervention_prob = jnp.mean(jsp.special.ndtr(standardized_score), axis=0)
        safe_intervention_prob = jnp.clip(intervention_prob, 1e-7, 1.0 - 1e-7)

        # Exact continuous-objective transformation in mile-code.
        final_mean = intervention_prob[:, None] * pi_mean
        final_log_std = jnp.clip(
            jnp.log(safe_intervention_prob)[:, None] + pi_log_std,
            _LOG_STD_MIN,
            _LOG_STD_MAX,
        )
        return (
            pi_mean,
            pi_log_std,
            intervention_prob,
            safe_intervention_prob,
            final_mean,
            final_log_std,
        )

    @partial(jax.jit, static_argnames=("pmap_axis",))
    def pretrain_update(self, batch: Batch, pmap_axis: str = None):
        """BC update for pi_theta only; pi_hat_xi stays unused and unchanged."""
        del pmap_axis  # This single-process MILE runner intentionally does not pmap.

        def loss_fn(params, rng):
            rng, key = jax.random.split(rng)
            mean, log_std = self._normal_params(
                params, batch["observations"], name="actor", rng=key, train=True
            )
            action_mask = jnp.asarray(self.config["action_mask"], dtype=mean.dtype)
            action_log_prob = _masked_diag_log_prob(
                batch["actions"], mean, log_std, action_mask
            )
            loss = -jnp.mean(action_log_prob)
            masked_l2 = jnp.sqrt(
                jnp.sum(
                    ((jnp.clip(mean, -1.0, 1.0) - batch["actions"]) ** 2)
                    * action_mask,
                    axis=-1,
                )
            )
            return loss, {
                "bc_loss": loss,
                "bc_log_prob": jnp.mean(action_log_prob),
                "bc_action_l2": jnp.mean(masked_l2),
                "policy_std_mean": jnp.mean(jnp.exp(log_std)),
            }

        next_rng, loss_rng = jax.random.split(self.state.rng)
        (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            self.state.params, loss_rng
        )
        new_state = self.state.replace(rng=next_rng).apply_gradients(grads=grads)
        info = {
            **info,
            "grad_norm": optax.global_norm(grads),
            "finite_loss": jnp.isfinite(loss).astype(jnp.float32),
        }
        return self.replace(state=new_state), info

    @partial(jax.jit, static_argnames=("pmap_axis",))
    def update(self, batch: Batch, pmap_axis: str = None):
        """Joint code-faithful MILE update on labelled mixed-control data."""
        del pmap_axis  # This single-process MILE runner intentionally does not pmap.

        def loss_fn(params, rng):
            (
                pi_mean,
                _pi_log_std,
                intervention_prob,
                safe_intervention_prob,
                final_mean,
                final_log_std,
            ) = self._mile_terms(params, batch["observations"], rng, train=True)

            labels = batch["labels"].astype(jnp.int32)
            intervention_mask = (labels == 1).astype(final_mean.dtype)
            no_intervention_mask = 1.0 - intervention_mask

            # BCE over all steps, including no-intervention policy rollouts.
            discrete_loss = -jnp.mean(
                intervention_mask * jnp.log(safe_intervention_prob)
                + no_intervention_mask * jnp.log1p(-safe_intervention_prob)
            )

            # Human/executed action likelihood is used only on nu=1 steps.
            action_mask = jnp.asarray(self.config["action_mask"], dtype=final_mean.dtype)
            action_log_prob = _masked_diag_log_prob(
                batch["actions"], final_mean, final_log_std, action_mask
            )
            num_interventions = jnp.maximum(jnp.sum(intervention_mask), 1.0)
            continuous_loss = -jnp.sum(action_log_prob * intervention_mask) / num_interventions

            total_loss = (
                self.config["lambda_cont"] * continuous_loss
                + self.config["lambda_disc"] * discrete_loss
            )

            num_non_interventions = jnp.maximum(
                jnp.sum(no_intervention_mask), 1.0
            )
            prediction = (intervention_prob >= 0.5).astype(final_mean.dtype)
            pi_human_l2 = jnp.sqrt(
                jnp.sum(
                    ((jnp.clip(pi_mean, -1.0, 1.0) - batch["actions"]) ** 2)
                    * action_mask,
                    axis=-1,
                )
            )
            return total_loss, {
                "total_loss": total_loss,
                "continuous_nll": continuous_loss,
                "intervention_bce": discrete_loss,
                "p_intervention_mean": jnp.mean(intervention_prob),
                "p_intervention_positive": jnp.sum(
                    intervention_prob * intervention_mask
                )
                / num_interventions,
                "p_intervention_negative": jnp.sum(
                    intervention_prob * no_intervention_mask
                )
                / num_non_interventions,
                "intervention_accuracy": jnp.mean(
                    (prediction == intervention_mask).astype(final_mean.dtype)
                ),
                "batch_intervention_rate": jnp.mean(intervention_mask),
                "num_intervention_samples": jnp.sum(intervention_mask),
                "human_policy_l2": jnp.sum(pi_human_l2 * intervention_mask)
                / num_interventions,
                "policy_std_mean": jnp.mean(jnp.exp(_pi_log_std)),
            }

        next_rng, loss_rng = jax.random.split(self.state.rng)
        (loss, info), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            self.state.params, loss_rng
        )
        new_state = self.state.replace(rng=next_rng).apply_gradients(grads=grads)
        info = {
            **info,
            "grad_norm": optax.global_norm(grads),
            "finite_loss": jnp.isfinite(loss).astype(jnp.float32),
        }
        return self.replace(state=new_state), info

    def forward_policy(self, observations, *, name: str = "actor"):
        """Return the raw Gaussian policy or mental-model distribution."""
        return self.state.apply_fn(
            {"params": self.state.params},
            observations,
            temperature=1.0,
            train=False,
            non_squash_distribution=True,
            name=name,
        )

    @partial(jax.jit, static_argnames=("argmax",))
    def sample_actions(
        self,
        observations,
        *,
        seed: Optional[PRNGKey] = None,
        argmax: bool = True,
    ) -> jnp.ndarray:
        distribution = self.state.apply_fn(
            {"params": self.state.params},
            observations,
            temperature=1.0,
            train=False,
            non_squash_distribution=True,
            name="actor",
        )
        if argmax:
            return distribution.mode()
        return distribution.sample(seed=seed)

    def initialize_mental_model_from_actor(self):
        """Copy pi_theta^0 to an *independent* pi_hat_xi^0 and reset Adam."""
        params = frozen_dict.unfreeze(self.state.params)
        if "modules_actor" not in params or "modules_mental_model" not in params:
            raise KeyError(
                "Unexpected MILE parameter tree; expected modules_actor and "
                "modules_mental_model."
            )
        params["modules_mental_model"] = deepcopy(params["modules_actor"])
        params = frozen_dict.freeze(params)

        optimizer_state = self.state.txs.init(params)
        new_state = self.state.replace(
            params=params,
            target_params=params,
            opt_states=optimizer_state,
        )
        return self.replace(state=new_state)

    def set_learning_rate(self, learning_rate: float, *, reset_optimizer: bool):
        """Switch BC/online LR while preserving or resetting Adam deliberately."""
        optimizer = optax.adam(learning_rate)
        optimizer_state = (
            optimizer.init(self.state.params)
            if reset_optimizer
            else self.state.opt_states
        )
        config = dict(self.config)
        config["learning_rate"] = float(learning_rate)
        return self.replace(
            state=self.state.replace(txs=optimizer, opt_states=optimizer_state),
            config=config,
        )

    @classmethod
    def create(
        cls,
        rng: PRNGKey,
        observations: FrozenDict,
        actions: jnp.ndarray,
        *,
        encoder_type: str = "resnet-pretrained",
        image_keys: Iterable[str] = ("image",),
        hidden_dims: Iterable[int] = (256, 256),
        learning_rate: float = 1e-5,
        mc_samples: int = 1000,
        intervention_cost: float = 70.0,
        intervention_scale: float = 100.0,
        lambda_cont: float = 0.5,
        lambda_disc: float = 0.5,
        action_mask=None,
    ):
        action_dim = actions.shape[-1]
        image_keys = tuple(image_keys)
        # The two calls deliberately create separate modules/parameters.
        networks = {
            "actor": _make_policy(
                encoder_type=encoder_type,
                image_keys=image_keys,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                use_proprio=True,
            ),
            "mental_model": _make_policy(
                encoder_type=encoder_type,
                image_keys=image_keys,
                action_dim=action_dim,
                hidden_dims=hidden_dims,
                use_proprio=True,
            ),
        }
        model_def = ModuleDict(networks)

        rng, init_rng = jax.random.split(rng)
        params = model_def.init(
            init_rng,
            actor=[observations],
            mental_model=[observations],
        )["params"]
        expected_roots = {"modules_actor", "modules_mental_model"}
        if not expected_roots.issubset(params.keys()):
            raise KeyError(
                f"MILE parameter roots changed: expected {expected_roots}, got "
                f"{set(params.keys())}."
            )

        rng, state_rng = jax.random.split(rng)
        optimizer = optax.adam(learning_rate)
        state = JaxRLTrainState.create(
            apply_fn=model_def.apply,
            params=params,
            txs=optimizer,
            target_params=params,
            rng=state_rng,
        )
        agent = cls(
            state=state,
            config=dict(
                image_keys=image_keys,
                hidden_dims=tuple(hidden_dims),
                learning_rate=float(learning_rate),
                mc_samples=int(mc_samples),
                intervention_cost=float(intervention_cost),
                intervention_scale=float(intervention_scale),
                lambda_cont=float(lambda_cont),
                lambda_disc=float(lambda_disc),
                action_mask=tuple(
                    float(x)
                    for x in (
                        [1.0] * action_dim if action_mask is None else action_mask
                    )
                ),
            ),
        )

        if encoder_type == "resnet-pretrained":
            # Existing loader targets modules_actor.  The mental model is
            # intentionally copied from that trained actor after BC.
            from serl_launcher.utils.train_utils import load_resnet10_params

            agent = load_resnet10_params(agent, image_keys)
        return agent
