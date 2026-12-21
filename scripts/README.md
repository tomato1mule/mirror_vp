# Minecraft VP Scripts

Each Minecraft training pipeline imports `mirror_vp` and runs independently of the other scripts.

| Directory | Data | Starts from | Produces |
| --- | --- | --- | --- |
| `vpt_caption_gen/` | VPT contractor videos | Released `nvidia/Cosmos3-Nano` VLM (separate Python 3.12 + vLLM env) | Per-video JSON annotations (`facts`, `controls`, `task_covers`) |
| `vpt_pretrain/` | VPT videos + annotations | Released Cosmos3-Nano weights | Pretrained planner (150k steps, optional 20k BF16 annealing) |
| `finetune_basalt/` | MineRL BASALT demonstrations | Pretrained planner (weights only) | BASALT FindCave and MakeWaterfall planners |
| `finetune_diamond/` | VPT videos curated into 16 subgoal events | Pretrained planner -> 30k GUI adaptation -> 40k subgoal finetune | Subgoal-conditioned Diamond planner |

## Training Lineage

Stages chain via flat `mirror_vp.planner/1` checkpoints: each child stage initializes weights-only
from its parent's **live** weights (`--init-weights`, starting a fresh optimizer, EMA, and step),
while deployed planners use the stage's **EMA** export (`--final-export ema`).

```text
released Cosmos3-Nano --vpt_pretrain--> pretrained planner (150k or 170k)
  ├── finetune_basalt (findcave, 10k) -------------------> FindCave planner
  ├── finetune_basalt (waterfall 20k -> waterfall_fork 29k) -> MakeWaterfall planner
  └── finetune_diamond (train_gui_adapt 30k -> train 40k) ---> Diamond planner
```

The released 220k checkpoint followed the [paper's pretraining schedule](vpt_pretrain/README.md#paper-run).

All training stages require the `minecraft` extra (`uv sync --extra cosmos3 --extra minecraft`) and
run from the repository root via `scripts/<stage>/train.sh` (supports standalone single-node runs as
well as multi-node Slurm rendezvous via `srun --ntasks-per-node=1`). See each subdirectory's
`README.md` for dataset layout and launch commands.
