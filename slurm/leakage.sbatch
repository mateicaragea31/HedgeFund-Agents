#!/bin/bash
# §6.2 leakage probe: serve one model, ask it the probe questions (no tools), score them.
# Output: results/leakage/<served name>/{questions,answers,llm_log}.jsonl, summary.csv, meta.json
#
# Submit from FEP (MODEL=dev is the default; MODEL may also be any configs/models/*.yaml;
# ask for as many GPUs as the yaml's TP x PP on the command line):
#   cd $AIHF_WS/AI_HedgeFund && mkdir -p logs
#   sbatch slurm/leakage.sbatch                                        # Llama-3.1-8B, 1 GPU
#   sbatch --gres=gpu:3 --export=ALL,MODEL=70b slurm/leakage.sbatch    # Llama-3.3-70B, 3 GPUs
#   sbatch --partition=dgxh100 --export=ALL,MODEL=configs/models/qwen38_27b.yaml slurm/leakage.sbatch
# (at most 3 GPUs per job for the student account: the 70B runs pipeline parallel, see its yaml)
# Add --partition=dgxh100 to use the H100s, --exclude=<node> to avoid a broken node.
#
#SBATCH --job-name=aihf-leakage
#SBATCH --partition=dgxa100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:30:00              # always set it: the default is 4 h
#SBATCH --output=logs/%x-%j.out      # logs/ must already exist
set -euo pipefail
# Do NOT set CUDA_VISIBLE_DEVICES: SLURM assigns the GPUs requested with --gres.

: "${AIHF_WS:?set AIHF_WS in ~/.bashrc}"
: "${AIHF_LAB:?set AIHF_LAB in ~/.bashrc}"
: "${AIHF_STORE:?set AIHF_STORE in ~/.bashrc}"
: "${AIHF_DATA:?set AIHF_DATA in ~/.bashrc}"
cd "$AIHF_WS/AI_HedgeFund"

MODEL=${MODEL:-dev}
case "$MODEL" in
  dev) MODEL_CONFIG=configs/models/llama31_8b_dev.yaml ;;
  70b) MODEL_CONFIG=configs/models/llama33_70b_main.yaml ;;
  *)   MODEL_CONFIG=$MODEL ;;                          # a model yaml
esac
WAIT_MIN=40                                           # a 70B from network storage needs up to ~30 min

SERVE_SIF=$AIHF_LAB/containers/vllm_v4.sif           # lab image, read-only use
AGENTS_SIF=$AIHF_STORE/containers/python312.sif
AGENTS_ENV=$AIHF_STORE/envs/agents

eval "$(apptainer exec "$AGENTS_SIF" "$AGENTS_ENV/bin/python" -m aihf.scripts.model_env "$MODEL_CONFIG")"
GOT=$(nvidia-smi -L | wc -l)
if [ "$GOT" -ne "$GPUS" ]; then
  echo "STOP: $SERVED_NAME needs $GPUS GPU(s) (TP $TP x PP $PP) but this job has $GOT: submit with --gres=gpu:$GPUS"
  exit 1
fi
export HF_HOME=$AIHF_STORE/hf                         # never the lab space
export HF_HUB_OFFLINE=1                               # load only the pinned snapshot, never download
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
VLLM_LOG=logs/vllm-${SLURM_JOB_ID}.log

export AIHF_GIT_COMMIT=$(git rev-parse HEAD)
echo "== job $SLURM_JOB_ID on $(hostname) ($SLURM_JOB_PARTITION), commit ${AIHF_GIT_COMMIT:0:7}, $(date -Is)"
echo "== model $MODEL_CONFIG: $SERVED_NAME, tensor parallel $TP, pipeline parallel $PP"
echo "== vLLM flags: ${VLLM_ARGS[*]}"
nvidia-smi -L

echo "== sha256 of the serving image (15 GB, takes under a minute)"
sha256sum "$SERVE_SIF" | tee "logs/image-${SLURM_JOB_ID}.sha256"
ACTUAL=$(cut -d' ' -f1 "logs/image-${SLURM_JOB_ID}.sha256")
EXPECTED=$(awk '/^serving:/{s=1} s && /sha256:/{print $2; exit}' containers/images.yaml)
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "STOP: the serving image changed (expected $EXPECTED). Check with Stefan before trusting any result."
  exit 1
fi

echo "== the questions (dry run)"
apptainer exec "$AGENTS_SIF" "$AGENTS_ENV/bin/python" -m aihf.scripts.leakage_probe --model "$MODEL_CONFIG" --dry-run

echo "== starting vLLM on port $PORT (log: $VLLM_LOG)"
START=$(date +%s)
# Every server flag (parser, chat template, structured-outputs setting, ...) comes from the model
# yaml's `vllm:` section via aihf.scripts.model_env (VLLM_ARGS), never from this script.
apptainer exec --nv "$SERVE_SIF" vllm serve "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" "${VLLM_ARGS[@]}" \
  --host 127.0.0.1 --port "$PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true' EXIT

echo "== waiting for vLLM to be ready (up to $WAIT_MIN min)"
ready=0
for i in $(seq 1 $(( WAIT_MIN * 6 ))); do
  if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
    READY_AT=$(date +%s); echo "vLLM ready after $(( READY_AT - START )) s"; ready=1; break
  fi
  if ! kill -0 "$VLLM_PID" 2>/dev/null; then
    echo "vLLM stopped while starting. Last lines of its log:"; tail -50 "$VLLM_LOG"; exit 1
  fi
  sleep 10
done
if [ "$ready" -ne 1 ]; then
  echo "vLLM not ready after $WAIT_MIN min. Last lines of its log:"; tail -50 "$VLLM_LOG"; exit 1
fi

echo "== asking the questions"
status=0
apptainer exec "$AGENTS_SIF" "$AGENTS_ENV/bin/python" -m aihf.scripts.leakage_probe \
  --model "$MODEL_CONFIG" --backend-url "http://127.0.0.1:$PORT/v1" || status=$?

echo "== measurements for planning (vLLM log)"
echo "load time: $(( READY_AT - START )) s"
grep -E "KV cache size|Maximum concurrency|Loading weights took|Model loading took" "$VLLM_LOG" | sed 's/^.*INFO/INFO/' | head -6 || true
grep "generation throughput" "$VLLM_LOG" | tail -3 | sed 's/^.*Avg prompt/Avg prompt/' || true
echo "== done, exit code $status"
exit "$status"
