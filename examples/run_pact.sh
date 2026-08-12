#!/usr/bin/env bash
# Generic, review-safe PACT launcher. Keep task-specific paths in environment
# variables rather than committing local run identifiers or data locations.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "${SCRIPT_DIR}/.." && pwd)}"

TASK="${TASK:?Set TASK to a key from examples/experiments/mappings.py}"
ROLE="${ROLE:-learner}"
RUN_TAG="${RUN_TAG:-pact}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${REPO_ROOT}/examples/experiments/${TASK}/checkpoints_hil/${RUN_TAG}}"
DEMO_PATH="${DEMO_PATH:-${REPO_ROOT}/examples/experiments/${TASK}/demo_data/traj_20.pkl}"
PROGRESS_MODEL_PATH="${PROGRESS_MODEL_PATH:-${REPO_ROOT}/examples/experiments/${TASK}/progress_model/progress_model_best.pt}"
STATE_STATS_PATH="${STATE_STATS_PATH:-${REPO_ROOT}/examples/experiments/${TASK}/progress_model/state_stats.pt}"
EPSILON="${EPSILON:-1}"
CONTRASTIVE_COEF="${CONTRASTIVE_COEF:-0.2}"
ALPHA_LAMBDA="${ALPHA_LAMBDA:-0.2}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export WANDB_DISABLE_GIT=true
export WANDB_DISABLE_CODE=true
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

case "${ROLE}" in
    learner) ROLE_FLAG="--learner" ;;
    actor) ROLE_FLAG="--actor" ;;
    *) echo "ROLE must be 'learner' or 'actor'" >&2; exit 2 ;;
esac

exec python "${SCRIPT_DIR}/train_rlpd_hil_bc.py" \
    --exp_name="${TASK}" \
    --checkpoint_path="${CHECKPOINT_PATH}" \
    --demo_path="${DEMO_PATH}" \
    --run_tag="${RUN_TAG}" \
    --epsilon="${EPSILON}" \
    --contrastive_coef="${CONTRASTIVE_COEF}" \
    --alpha_lambda="${ALPHA_LAMBDA}" \
    --progress_model_path="${PROGRESS_MODEL_PATH}" \
    --state_stats_path="${STATE_STATS_PATH}" \
    "${ROLE_FLAG}" \
    "$@"
