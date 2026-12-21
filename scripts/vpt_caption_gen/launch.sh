#!/bin/bash
# Run one worker of a stage per visible GPU on this machine; every worker drains the same claim queue.
#
#   ./launch.sh describe.py      --index ... --video-root ... --out ... --model ... [--revision ...]
#   ./launch.sh instruct.py      --index ... --video-root ... --descriptions ... --out ... --model ...
#   ./launch.sh segment_tasks.py --index ... --instructions ... --out ... --model ... --covers 5
#
# Any number of machines may run this against the same --out on a shared filesystem; they cooperate
# through its claims/ directory and finish together. Environment:
#   CUDA_VISIBLE_DEVICES  the GPUs to use (default: every GPU nvidia-smi lists)
#   WORKER_OFFSET         added to each worker's id, e.g. machine_index * gpus_per_machine, so that
#                         workers on different machines start their block rotation far apart
#   LOG_DIR               one log per worker (default: ./logs)
#   CACHE_ROOT            per-worker compiler and cache directories (default: ${TMPDIR:-/tmp}/caption_gen_cache)
#   CAPTION_GEN_PYTHON    interpreter (default: the .venv install.sh builds)
#   STAGGER_S             seconds between worker starts (default 20)
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
STAGE=${1:?usage: launch.sh <describe.py|instruct.py|segment_tasks.py> [stage arguments]}
shift
PY=${CAPTION_GEN_PYTHON:-$HERE/.venv/bin/python}
LOG_DIR=${LOG_DIR:-./logs}
CACHE_ROOT=${CACHE_ROOT:-${TMPDIR:-/tmp}/caption_gen_cache}
WORKER_OFFSET=${WORKER_OFFSET:-0}
STAGGER_S=${STAGGER_S:-20}
mkdir -p "$LOG_DIR"

if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then
    IFS=, read -r -a GPUS <<< "$CUDA_VISIBLE_DEVICES"
else
    n_gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [[ $n_gpus -eq 0 ]]; then
        GPUS=()
    else
        mapfile -t GPUS < <(seq 0 $((n_gpus - 1)))
    fi
fi
if [[ ${#GPUS[@]} -eq 0 ]]; then
    echo "no visible GPUs" >&2
    exit 1
fi
RUN=$(date +%Y%m%d_%H%M%S)_$$
echo "[$(date +%T)] $STAGE on $(hostname): ${#GPUS[@]} workers, args: $*"

pids=()
for i in "${!GPUS[@]}"; do
    # Concurrent reads of the same 17 GiB of weights from one network export stall every reader.
    [[ $i -gt 0 ]] && sleep "$STAGGER_S"
    worker=$((WORKER_OFFSET + i))
    cache=$CACHE_ROOT/${RUN}_w$worker
    mkdir -p "$cache"
    # Per-worker caches: concurrent writers to one shared Triton/Inductor/vLLM cache corrupt it.
    # Preserve HF_HOME so redirected XDG_CACHE_HOME does not re-download Hub snapshots per worker.
    # The flashinfer sampler is off as in the runs that produced the corpus; its import-time JIT
    # needs a writable home and a recent libstdc++, which batch nodes often lack.
    PATH="$(dirname "$PY"):$PATH" \
    HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}" \
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} WORKER_ID=$worker \
    VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_USE_DEEP_GEMM=0 \
    XDG_CACHE_HOME=$cache XDG_CONFIG_HOME=$cache FLASHINFER_WORKSPACE_BASE=$cache \
    TRITON_CACHE_DIR=$cache/triton TORCHINDUCTOR_CACHE_DIR=$cache/inductor \
    "$PY" "$HERE/$STAGE" "$@" > "$LOG_DIR/${STAGE%.py}_${RUN}_w$worker.log" 2>&1 &
    pids+=($!)
    echo "  worker $worker on GPU ${GPUS[$i]}: pid ${pids[-1]}"
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=$((fail + 1)); done
echo "[$(date +%T)] $STAGE done, $fail workers exited nonzero"
[[ $fail -eq 0 ]]
