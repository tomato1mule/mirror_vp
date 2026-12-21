#!/usr/bin/env bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

usage="Usage: scripts/vpt_pretrain/train_paper.sh {0|30000|80000|215000} JOB_DIR [train.py options...]"
if (( $# < 2 )); then
    echo "$usage" >&2
    exit 2
fi
start=$1
job_dir=$2
shift 2
clip=3.0
transition=()
case "$start" in
    0)
        end=30000 batch=8 lr=1.5e-5 clip=1.0
        ;;
    30000)
        end=80000 batch=16 lr=2e-5
        transition=(--allow-world-size-change --resume-change trainer.global_batch
                    trainer.optimizer.lr trainer.optimizer.grad_clip)
        ;;
    80000)
        end=215000 batch=32 lr=2.7e-5
        transition=(--allow-world-size-change --resume-change trainer.global_batch trainer.optimizer.lr)
        ;;
    215000)
        end=220000 batch=32 lr=5e-6
        transition=(--resume-change trainer.optimizer.lr)
        ;;
    *) echo "$usage" >&2; exit 2 ;;
esac

checkpoints="$job_dir/checkpoints"
step=0
if [[ -f "$checkpoints/latest.txt" ]]; then
    latest=$(<"$checkpoints/latest.txt")
    if [[ ! "$latest" =~ ^step_([0-9]{8})$ || ! -f "$checkpoints/$latest/.metadata" ]]; then
        echo "Invalid checkpoint in $checkpoints/latest.txt" >&2
        exit 1
    fi
    step=$((10#${BASH_REMATCH[1]}))
fi
if (( step < start || step > end )); then
    echo "Expected a checkpoint between steps $start and $end in $job_dir, found step $step" >&2
    exit 1
fi
if (( step > start )); then
    transition=()
fi

exec scripts/vpt_pretrain/train.sh --job-dir "$job_dir" \
    --max-steps "$end" --global-batch "$batch" --lr "$lr" --grad-clip "$clip" --warmup-steps 1000 \
    --no-sample-posterior --no-full-precision-checkpoints \
    --likelihood-start-step 195000 --likelihood-warmup-steps 1000 \
    "${transition[@]}" "$@"
