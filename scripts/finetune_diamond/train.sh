#!/usr/bin/env bash
# One torchrun agent per node: one training process per GPU of this node.
#
#   scripts/finetune_diamond/train.sh train_gui_adapt --job-dir <dir> [train_gui_adapt.py arguments ...]
#   scripts/finetune_diamond/train.sh train           --job-dir <dir> [train.py arguments ...]
#
# The first argument names the stage's script. Run directly, it trains on the GPUs of this machine.
# Under Slurm, start it once per node
# (`srun --ntasks-per-node=1 scripts/finetune_diamond/train.sh ...`): the allocation supplies
# the rendezvous, so all nodes form ONE process group. (A standalone agent per node would train
# one independent model per node without any error.)
#
# Reads:  PYTHON  the interpreter           (default: .venv/bin/python of this repository)
#         NPROC   processes on this node    (default: the GPUs Slurm gave this node, else all visible)
#
# Everything exported below is a default: a value already in the environment wins. What depends on
# the cluster's network (the NCCL_* variables of the fabric between nodes) is the caller's.
set -euo pipefail
script="${1:-}"
if [[ "$script" != train && "$script" != train_gui_adapt ]]; then
    echo "usage: $0 {train_gui_adapt|train} --job-dir <dir> [arguments ...]" >&2
    exit 2
fi
shift
# Under Slurm the submit directory is the repository root (a scheduler may run a COPY of this
# script from elsewhere, so its own location says nothing).
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"
PYTHON="${PYTHON:-$PWD/.venv/bin/python}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"  # per rank; the loader workers are processes of their own
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-8}"
# The step holds large blocks of very different sizes (encoder chunks, stored activations, FP8
# copies); without expandable segments the allocator fragments and the peak is no longer what the
# budget planned for.
if [[ -z "${PYTORCH_ALLOC_CONF:-}${PYTORCH_CUDA_ALLOC_CONF:-}${PYTORCH_HIP_ALLOC_CONF:-}" ]]; then
    export PYTORCH_ALLOC_CONF=expandable_segments:True
fi
# Compiler caches on node-local storage, keyed by the Slurm job ID (preserved across requeues of
# the same job while isolating concurrent jobs on shared nodes) and never on a shared filesystem.
cache_root="${MIRROR_VP_CACHE_ROOT:-/tmp/${USER:-$(id -un)}/mirror_vp/${SLURM_JOB_ID:-$$}}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$cache_root/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$cache_root/triton}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
# Debugging switches that are fatal to a real run if they leak in from a shell profile: a forced
# NCCL protocol has wedged the sharded backward's all-gathers, and the AMD serialization and SDMA
# switches slow every kernel launch and copy (measured: +3.6 % per step for HSA_ENABLE_SDMA=0).
unset NCCL_PROTO AMD_SERIALIZE_KERNEL AMD_SERIALIZE_COPY HSA_ENABLE_SDMA

if [[ -z "${NPROC:-}" ]]; then
    if [[ "${SLURM_GPUS_ON_NODE:-}" =~ ([0-9]+) ]]; then
        NPROC="${BASH_REMATCH[1]}"
    else
        NPROC="$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())')"
    fi
fi
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_JOB_NODELIST:-}" ]]; then
    mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
    rendezvous=(
        --nnodes="${SLURM_NNODES:-1}"
        --node_rank="${SLURM_NODEID:-0}"
        --master_addr="${hosts[0]}"
        # Distinct for jobs that share a node, and below the kernel's ephemeral ports (32768 and up):
        # a port among those can be the local port of a connection the node has only just closed.
        --master_port=$((10000 + SLURM_JOB_ID % 20000))
    )
else
    rendezvous=(--standalone)  # a free port, so several local runs can share a machine
fi
exec "$PYTHON" -m torch.distributed.run --nproc_per_node="$NPROC" "${rendezvous[@]}" \
    -m "scripts.finetune_diamond.$script" "$@"
