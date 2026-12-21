# Notebooks

Interactive walkthroughs of the `mirror_vp` inference stack (`PlannerModel`, `PlannerSession`,
`PlanRequest`, `TextBank`, `Wan22VAE`, and `LikelihoodReadout`), organized by capability:

| Notebook | Covers |
| --- | --- |
| [`01_streaming_planning.ipynb`](01_streaming_planning.ipynb) | Low-memory encoder release (`bank.release_encoder(window_num_lfs=...)`), `reset` / `observe` / `plan` / `decode`, rolling multi-turn deployment, and UniPC solver-step latency sweep |
| [`02_text_guidance.ipynb`](02_text_guidance.ipynb) | Retained text encoder, `GlobalCaption` (`prefix -> resume -> postfix`) & `WindowCaption` (`metadata`, `time`, semantics, `resolve_span`), batched multi-request `model.plan([PlanRequest(...), ...])` on a single session (`max_sessions=1, max_requests=3`), and window text CFG scale sweep |
| [`03_autoguidance.ipynb`](03_autoguidance.ipynb) | Dual-net autoguidance (`net` + `guide_net`), scale sweep (`None`, `0.0`, `1.5`, `2.5`), and rolling deployment with live periodic context resets (`GlobalCaption(resume_s=...)`) |
| [`04_likelihood_scoring.ipynb`](04_likelihood_scoring.ipynb) | Non-mutating `observe(..., commit=False)` likelihood scoring, `LikelihoodReadout` scalar & broadcast cutoff queries, perturbation diagnostics (`real`, `still`, `shuffle`, `reverse`), best-of-$N$ latent candidate selection (`decode(..., candidate=...)`), and local-alignment $\times$ global-task cross-scoring |

## Prerequisites

All notebooks read asset paths from environment variables so no machine-specific paths are hardcoded:

```bash
export MIRROR_VP_COSMOS3_NANO_DIR=/path/to/Cosmos3-Nano
export MIRROR_VP_WAN22_DIR=/path/to/Wan2.2-TI2V-5B                      # contains Wan2.2_VAE.pth
export MIRROR_VP_CHECKPOINT=/path/to/v1/vp/vpt_pretrain_step220000.pt   # or basalt_findcave_step10000.pt for 03
export MIRROR_VP_GUIDE_CHECKPOINT=/path/to/v1/vp/vpt_pretrain_step220000.pt  # required only for 03_autoguidance.ipynb
export MIRROR_VP_DEMO_VIDEO=/path/to/clip.mp4                           # any H.264 clip (>= 9 s at 20 fps from MIRROR_VP_START_FRAME)
```

Pretrained `mirror_vp.planner/1` checkpoints are available under `v1/vp/` at
[`hwryu/Mirror_Minecraft_VP`](https://huggingface.co/datasets/hwryu/Mirror_Minecraft_VP/tree/main/v1).

Optional overrides:
- `MIRROR_VP_VAE`: direct path to `Wan2.2_VAE.pth` (overrides `$MIRROR_VP_WAN22_DIR/Wan2.2_VAE.pth`).
- `MIRROR_VP_START_FRAME`: starting frame index in `MIRROR_VP_DEMO_VIDEO` (defaults to `200` in `01`–`03` and `458` in `04`).
- `MIRROR_VP_FP8`: `1` or `0` to override automatic FP8 hardware capability detection.

## Launch

```bash
uv run jupyter lab notebooks/
```
