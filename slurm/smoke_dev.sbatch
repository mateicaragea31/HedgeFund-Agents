#!/bin/bash
# Phase 0.5: start a model (default: `dev`, Llama-3.1-8B) in the lab's vLLM image, then run the
# smoke tests in slurm/checks/ against it. Everything stops at the end.
#
# Submit from FEP (MODEL = any configs/models/*.yaml; ask for its TP x PP GPUs):
#   cd $AIHF_WS/AI_HedgeFund && mkdir -p logs && sbatch slurm/smoke_dev.sbatch
#   sbatch --partition=dgxh100 --export=ALL,MODEL=configs/models/qwen38_27b.yaml slurm/smoke_dev.sbatch
#
#SBATCH --job-name=aihf-smoke-dev
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00              # always set it: the default is 4 h
#SBATCH --output=logs/%x-%j.out      # logs/ must already exist
set -euo pipefail
# Do NOT set CUDA_VISIBLE_DEVICES: SLURM assigns the GPU requested with --gres.

: "${AIHF_WS:?set AIHF_WS in ~/.bashrc}"
: "${AIHF_LAB:?set AIHF_LAB in ~/.bashrc}"
: "${AIHF_STORE:?set AIHF_STORE in ~/.bashrc}"
cd "$AIHF_WS/AI_HedgeFund"

SERVE_SIF=$AIHF_LAB/containers/vllm_v4.sif           # lab image, read-only use
AGENTS_SIF=$AIHF_STORE/containers/python312.sif
AGENTS_ENV=$AIHF_STORE/envs/agents
MODEL_CONFIG=${MODEL:-configs/models/llama31_8b_dev.yaml}
# Model path, name and every vLLM flag come from the model yaml.
eval "$(apptainer exec "$AGENTS_SIF" "$AGENTS_ENV/bin/python" -m aihf.scripts.model_env "$MODEL_CONFIG")"
export HF_HOME=$AIHF_STORE/hf                         # never the lab space
export HF_HUB_OFFLINE=1                               # load only the pinned snapshot, never download
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
VLLM_LOG=logs/vllm-${SLURM_JOB_ID}.log

echo "== job $SLURM_JOB_ID on $(hostname), commit $(git rev-parse --short HEAD), $(date -Is)"
echo "== model $MODEL_CONFIG: $SERVED_NAME; vLLM flags: ${VLLM_ARGS[*]}"
nvidia-smi -L

echo "== sha256 of the serving image (15 GB, takes under a minute)"
sha256sum "$SERVE_SIF" | tee "logs/image-${SLURM_JOB_ID}.sha256"
ACTUAL=$(cut -d' ' -f1 "logs/image-${SLURM_JOB_ID}.sha256")
EXPECTED=$(awk '/^serving:/{s=1} s && /sha256:/{print $2; exit}' containers/images.yaml)
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "STOP: the serving image changed (expected $EXPECTED). Check with Stefan before trusting any result."
  exit 1
fi
echo "serving image matches containers/images.yaml"

echo "== starting vLLM on port $PORT (log: $VLLM_LOG)"
# Every server flag (parser, chat template, structured-outputs setting, ...) comes from the model
# yaml's `vllm:` section via aihf.scripts.model_env (VLLM_ARGS), never from this script.
apptainer exec --nv "$SERVE_SIF" vllm serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" "${VLLM_ARGS[@]}" \
  --host 127.0.0.1 --port "$PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true' EXIT

echo "== waiting for vLLM to be ready (up to 20 min)"
ready=0
for i in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    echo "vLLM ready after about $(( i * 10 )) s"; ready=1; break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM stopped while starting. Last lines of its log:"; tail -50 "$VLLM_LOG"; exit 1
  fi
  sleep 10
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM not ready after 20 min. Last lines of its log:"; tail -50 "$VLLM_LOG"; exit 1
fi

echo "== running the smoke tests"
export AIHF_VLLM_URL="http://127.0.0.1:$PORT/v1" AIHF_MODEL_CONFIG=$MODEL_CONFIG
status=0
apptainer exec "$AGENTS_SIF" "$AGENTS_ENV/bin/pytest" -m gpu -v -s slurm/checks || status=$?

echo "== last lines of the vLLM log"
tail -20 "$VLLM_LOG"
echo "== done, exit code $status"
exit "$status"
