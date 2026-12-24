<div align="center">

# Mirror Video Planner

### Self-Improving Video-to-Action Models

[Hyunwoo Ryu](https://tomato1mule.github.io)<sup>∗</sup> · [Eric Ming Chen](https://echen01.github.io/)<sup>∗</sup> · [Max Wilcoxson](https://wilcoxsonm21.github.io/)<sup>∗</sup> · [Vincent Sitzmann](https://www.vincentsitzmann.com/)<br>
MIT CSAIL &nbsp; · &nbsp; <sup>∗</sup>Equal contribution

[![Project Page](assets/project-page.svg)](https://wilcoxsonm21.github.io/mirror/)&ensp;
[![Paper](assets/paper.svg)](https://arxiv.org/pdf/2610.24177)&ensp;
[![Checkpoints](assets/checkpoints.svg)](https://huggingface.co/datasets/hwryu/Mirror_Minecraft_VP/tree/main/v1/vp)&ensp;
[![Episodes](assets/episodes.svg)](https://gaugefix.ing/mirror/)

<a href="https://gaugefix.ing/mirror/#offline/97@1103.25"><img src="assets/mirror-diamond.webp" width="49%" alt="Mirror crafts an iron pickaxe and mines a diamond, with its video plan at bottom right. Watch Offline Episode 97 from 18:23.25."></a>
<a href="https://gaugefix.ing/mirror/basalt/#waterfall/self_improving/6"><img src="assets/mirror-waterfall.webp" width="49%" alt="Mirror builds a waterfall on a snowy cliff, with its video plan at bottom right. Watch the full episode in World 06."></a><br>
<a href="https://gaugefix.ing/mirror/"><img src="assets/diamond-challenge.svg" width="49%" alt="Diamond Challenge — View all episodes →"></a>
<a href="https://gaugefix.ing/mirror/basalt/#waterfall/self_improving"><img src="assets/basalt-challenge.svg" width="49%" alt="BASALT Challenge — View all episodes →"></a>

</div>

`mirror_vp` is the official PyTorch implementation of the 14B video diffusion planner in [Mirror](https://arxiv.org/abs/2610.24177). Built on Cosmos3-Nano and the Wan2.2 VAE, the planner takes recent video frames and an optional text goal. It can generate and score several possible futures, then replan as new frames arrive.

## Highlights

- **[Scalable Training](src/planner/trainer/)**<br>
  Train on videos of varying lengths and resolutions with block-sparse FlexAttention, FSDP2, and optional FP8 on NVIDIA (CUDA) and AMD (ROCm) GPUs.
- **[Streaming Video Planning & Likelihood Estimation](src/planner/inference/)**<br>
  Rolling KV-cache inference (`reset` / `observe` / `plan` / `decode`), batched planning, and diffusion likelihood estimation. Both branches of classifier-free guidance (CFG) can run in a single forward pass.
- **[Flexible Block-Sparse Attention & MoT](src/core/attention/)**<br>
  Write attention masks as Python functions of array coordinates, such as `(t, h, w)`, and compile them with FlexAttention. New batch contents need no recompilation, and mixture-of-transformers (MoT) sources such as video, text, and KV cache merge exactly via log-sum-exp ([guide](guides/flex_attention.md)).
- **[Data Curation (Minecraft)](scripts/)**<br>
  For pretraining, generate [timestamped captions and instructions](scripts/vpt_caption_gen/) for VPT videos.<br>
  For MineRL Diamond, use inventory changes and game statistics in VPT logs to [identify subgoal events](scripts/finetune_diamond/README.md#the-curation-offline-cpu) and select training clips for 16 subgoals, from chopping wood to mining diamonds.
- **[Interactive Demos](notebooks/) & [Guides](guides/)**<br>
  Four notebooks cover streaming inference, text guidance, autoguidance, and likelihood estimation. The guides explain FlexAttention and training.

## Installation

Requires Linux (`x86_64`), Python 3.14, and [uv](https://docs.astral.sh/uv/).

```bash
# NVIDIA GPUs (CUDA 13.0, default)
uv sync --extra cosmos3 --extra minecraft

# AMD GPUs (ROCm 7.14)
uv sync --extra cosmos3 --extra minecraft --no-group cuda --group rocm
```

*(If you plan to run the offline VLM caption pipeline in `scripts/vpt_caption_gen/`, initialize the submodule first via `git submodule update --init`.)*

## Checkpoints & Data

### Base Models
`mirror_vp` requires two upstream checkpoints:
- **Cosmos3-Nano** (`nvidia/Cosmos3-Nano`): frozen text encoder, tokenizer, and initial generator weights (`--nano-dir` / `MIRROR_VP_COSMOS3_NANO_DIR`).
- **Wan2.2 VAE** (`Wan2.2-TI2V-5B/Wan2.2_VAE.pth`): frozen 4×16×16 causal video tokenizer (`--vae` / `MIRROR_VP_WAN22_DIR`).

### Released Minecraft Checkpoints & Annotations
Pretrained/finetuned EMA checkpoints and curated annotations are hosted on Hugging Face at [`hwryu/Mirror_Minecraft_VP`](https://huggingface.co/datasets/hwryu/Mirror_Minecraft_VP/tree/main/v1):

| File (`v1/`) | Description |
| --- | --- |
| `vp/vpt_pretrain_step220000.pt` | VPT pretrained planner (220k steps; also used as autoguidance reference for BASALT) |
| `vp/diamond_step40000.pt` | Subgoal-conditioned Diamond planner (40k steps, 3× hotbar + coral cursor) |
| `vp/basalt_findcave_step10000.pt` | BASALT FindCave planner (10k steps) |
| `vp/basalt_waterfall_step29000.pt` | BASALT MakeWaterfall planner (29k steps) |
| `data/vpt_captions.tar.gz` | 58,121 VPT contractor video caption JSONs |
| `data/diamond_event_manifest.json` | Curated Diamond subgoal event manifest (18,133 recordings) |
| `data/diamond_timelines.jsonl.gz` | Pre-extracted VPT timelines for rebuilding the Diamond manifest under custom rules |

```bash
uv run hf download hwryu/Mirror_Minecraft_VP --repo-type dataset --include "v1/*" --local-dir ./weights
(cd weights/v1 && sha256sum -c SHA256SUMS)
```

## Quick Start

The fastest way to explore the planner is through the interactive notebooks in [`notebooks/`](notebooks/README.md):

| Notebook | Topic |
| --- | --- |
| [`01_streaming_planning.ipynb`](notebooks/01_streaming_planning.ipynb) | Rolling multi-turn planning, encoder offload, and solver latency |
| [`02_text_guidance.ipynb`](notebooks/02_text_guidance.ipynb) | Global & window captions, batched multi-prompt planning, and text CFG |
| [`03_autoguidance.ipynb`](notebooks/03_autoguidance.ipynb) | Dual-net autoguidance and periodic context resets |
| [`04_likelihood_scoring.ipynb`](notebooks/04_likelihood_scoring.ipynb) | Non-mutating likelihood scoring and best-of-N candidate selection |

At a high level, streaming inference follows a simple stateful loop (see [`01_streaming_planning.ipynb`](notebooks/01_streaming_planning.ipynb) for the complete setup):

```python
session = model.new_session(decoding=True)
session.reset(first_frames)                                              # uint8 [1 + 4n, H, W, 3]
plan = session.plan(num_lf=8, num_plans=2, generator=rng)
video = session.decode(plan)                                             # uint8 [2, 32, H, W, 3]
session.observe(next_frames)                                             # uint8 [4k, H, W, 3]
```

## Training

Self-contained scripts for training the Minecraft planners live under [`scripts/`](scripts/README.md).

| Stage | Script Directory | Description |
| --- | --- | --- |
| Caption Generation | [`scripts/vpt_caption_gen/`](scripts/vpt_caption_gen/README.md) | Multi-stage offline VLM captioning of VPT recordings |
| Pretraining | [`scripts/vpt_pretrain/`](scripts/vpt_pretrain/README.md) | 150k steps from Cosmos3-Nano with optional 20k BF16 annealing |
| BASALT Finetuning | [`scripts/finetune_basalt/`](scripts/finetune_basalt/README.md) | FindCave and MakeWaterfall finetuning |
| Diamond Finetuning | [`scripts/finetune_diamond/`](scripts/finetune_diamond/README.md) | GUI adaptation, subgoal curation, and subgoal finetuning |

For integrating custom datasets or understanding the static-budget training loop and block-sparse FlexAttention design, see [`guides/training.md`](guides/training.md) and [`guides/flex_attention.md`](guides/flex_attention.md).

## Repository Structure

```text
src/
  core/        Architecture-agnostic FlexAttention, MoT attention, RoPE, KV cache, and diffusion
  adapters/    Cosmos3-Nano and Wan2.1/2.2 model adapters & VAE tokenizer
  planner/     PlannerNet, likelihood head, trainer/, and inference/
scripts/       Minecraft captioning, pretraining, and finetuning pipelines
notebooks/     Interactive inference walkthroughs
guides/        Technical guides on FlexAttention and training
tests/         Sanity tests (`uv run pytest tests/`)
```

## Citation

If you find this codebase useful in your research, please consider citing:

```bibtex
@article{ryu2026mirror,
  title   = {Self-Improving Video-to-Action Models},
  author  = {Ryu, Hyunwoo and Chen, Eric Ming and Wilcoxson, Max and Sitzmann, Vincent},
  journal = {arXiv preprint arXiv:2610.24177},
  year    = {2026},
}
```

## Acknowledgements

This work was supported in part by the Toyota Research Institute (TRI) University 3.0 (URP) program, the National Science Foundation under Grant No. 2211260 and Cooperative Agreement EEC-2330040 (NSF Engineering Research Center for Human AugmentatioN via Dexterity, HAND), AMD via the MIT AI Hardware Program and the AMD University Program's AI & HPC Cluster, and the Amazon Science Hub. We further gratefully acknowledge significant compute and technical support by AMD.

## License

Mirror is released under the [MIT License](LICENSE). Third-party materials retain their [original licenses](LICENSES/).
