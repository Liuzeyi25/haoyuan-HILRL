#!/usr/bin/env bash
# Generic PACT launcher. Keep task-specific paths and run identifiers in the
# environment so they are not committed to the repository.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"

TASK="${TASK:?Set TASK to a key from examples/experiments/mappings.py}"
ROLE="${ROLE:-learner}"
RUN_TAG="${RUN_TAG:-pact}"
LEARNER_IP="${LEARNER_IP:-localhost}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/checkpoints/${TASK}/${RUN_TAG}}"

EPSILON="${EPSILON:-1}"
PREFERENCE_LOSS_WEIGHT="${PREFERENCE_LOSS_WEIGHT:-0.2}"
PREFERENCE_BATCH_SIZE="${PREFERENCE_BATCH_SIZE:-16}"
CORRECTION_DECAY_RATE="${CORRECTION_DECAY_RATE:-3.0}"
REGRESSION_WINDOW="${REGRESSION_WINDOW:-4}"
DELTA_REG="${DELTA_REG:-0.045}"
RECOVERY_K="${RECOVERY_K:-3}"
FALLBACK_WINDOW="${FALLBACK_WINDOW:-5}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLE_GIT=true
export WANDB_DISABLE_CODE=true
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

args=(
    "--exp_name=${TASK}"
    "--checkpoint_path=${CHECKPOINT_PATH}"
    "--run_tag=${RUN_TAG}"
    "--ip=${LEARNER_IP}"
    "--epsilon=${EPSILON}"
    "--preference_loss_weight=${PREFERENCE_LOSS_WEIGHT}"
    "--preference_batch_size=${PREFERENCE_BATCH_SIZE}"
    "--correction_decay_rate=${CORRECTION_DECAY_RATE}"
    "--regression_window=${REGRESSION_WINDOW}"
    "--delta_reg=${DELTA_REG}"
    "--recovery_k=${RECOVERY_K}"
    "--fallback_window=${FALLBACK_WINDOW}"
)

case "${ROLE}" in
    learner)
        : "${DEMO_PATH:?Set DEMO_PATH for the learner process}"
        args+=("--learner" "--demo_path=${DEMO_PATH}")
        ;;
    actor)
        args+=("--actor")
        ;;
    *)
        echo "ROLE must be 'learner' or 'actor'" >&2
        exit 2
        ;;
esac

if [[ -n "${PROGRESS_MODEL_PATH:-}" || -n "${STATE_STATS_PATH:-}" ]]; then
    : "${PROGRESS_MODEL_PATH:?Set both progress-model variables or neither}"
    : "${STATE_STATS_PATH:?Set both progress-model variables or neither}"
    args+=(
        "--progress_model_path=${PROGRESS_MODEL_PATH}"
        "--state_stats_path=${STATE_STATS_PATH}"
    )
fi

exec python "${SCRIPT_DIR}/train_pact.py" "${args[@]}" "$@"
