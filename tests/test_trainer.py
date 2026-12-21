# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import pytest
import torch
import torch.distributed as dist

from mirror_vp.adapters.wan.tokenizer import WanVideoTokenizer
from mirror_vp.planner.captions import WindowCaption
from mirror_vp.planner.likelihood import LikelihoodHead
from mirror_vp.planner.net import load_flat
from mirror_vp.planner.trainer.config import BudgetConfig, LikelihoodSchedule, OptimizerConfig, TrainerConfig
from mirror_vp.planner.trainer.distributed import DistContext
from mirror_vp.planner.trainer.geometry import RankGeometry
from mirror_vp.planner.trainer.trainer import PlannerTrainer
from mirror_vp.planner.trainer.windows import PredictionWindow, VideoSample
from tests._toy import ByteTokenizer, TinyWan, toy_net, toy_reasoner


def _check_loss_scales(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        ctx = DistContext(rank, 2, 2, torch.device("cpu"))
        loss_scales = torch.compile(ctx.loss_scales, fullgraph=True, dynamic=False)
        video, likelihood = loss_scales(local_target_lf=4, local_eligible_lf=(1, 3)[rank])
        assert video == 1
        assert likelihood == (0.5, 1.5)[rank]
    finally:
        dist.destroy_process_group()


def test_likelihood_weights_only_eligible_frames_across_ranks(tmp_path):
    torch.multiprocessing.spawn(_check_loss_scales, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)


def test_likelihood_warmup_only_scales_the_gradient_into_the_trunk(device):
    head = LikelihoodHead(8).to(device)
    hidden = torch.randn(4, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        head.projection.weight.normal_(std=0.05)
    head.compile(fullgraph=True, dynamic=False)

    def gradients(scale):
        readout = head(hidden, trunk_gradient_scale=scale)
        return torch.autograd.grad(readout.sum(), (hidden, head.projection.weight))

    trunk, projection = gradients(1.0)
    assert trunk.any() and projection.any()
    for scale in (0.0, 0.5):
        torch.testing.assert_close(gradients(scale), (trunk * scale, projection))


@pytest.fixture
def make_trainer(device, tmp_path):
    ctx = DistContext(rank=0, world_size=1, local_world_size=1, device=device)
    config = TrainerConfig(
        budget=BudgetConfig(max_clean_tokens=128, max_target_tokens=128, max_text_tokens=768),
        global_batch=1,
        sample_posterior=True,
        likelihood=LikelihoodSchedule(start_step=1, warmup_steps=2),
        optimizer=OptimizerConfig(lr=1e-3, warmup_steps=2),
        ema_decay=0.9,
        seed=7,
    )

    def build():
        torch.manual_seed(0)
        return PlannerTrainer(
            config,
            net=toy_net(device),
            video_tokenizer=WanVideoTokenizer(TinyWan(device)),
            reasoner=toy_reasoner(device),
            text_tokenizer=ByteTokenizer(),
            dist=ctx,
            geometry=RankGeometry.resolve(config, ctx),
            job_dir=tmp_path / "job",
        )

    dist.init_process_group("nccl", store=dist.HashStore(), rank=0, world_size=1, device_id=device)
    try:
        yield build
    finally:
        dist.destroy_process_group()


def test_packed_windows_only_use_their_caption_and_past_frames(make_trainer, device):
    trainer = make_trainer()
    latents = torch.randn(4, 4, 6, 48, device=device)
    other = VideoSample(torch.randn_like(latents), (PredictionWindow(1, 2, 1),))

    def predict(caption):
        windows = (PredictionWindow(1, 2, 1, caption=WindowCaption(caption=caption)), PredictionWindow(3, 1, 2))
        rng = torch.Generator(device=device).manual_seed(1)
        a, b = trainer.generate([VideoSample(latents, windows), other], generator=rng, num_steps=2)
        return a.generated[0], a.generated[1], b.generated[0]

    first, second, separate = predict("mine ore")
    edited, later, untouched = predict("chop oak")
    assert not torch.equal(first, edited)
    torch.testing.assert_close((later, untouched), (second, separate))

    # LF 2 is a target of the first window and context for the second.
    latents[2].neg_()
    edited, later, untouched = predict("mine ore")
    torch.testing.assert_close((edited, untouched), (first, separate))
    assert not torch.equal(second, later)


def test_resume_matches_the_next_uninterrupted_update(make_trainer, tmp_path):
    trainer = make_trainer()
    frames = torch.randint(256, (13, 64, 96, 3), dtype=torch.uint8)
    samples = [VideoSample(frames, (PredictionWindow(1, 3, 1, distill_likelihood=True),))]
    first = trainer.step(samples)
    trainer.loader_state = {"cursor": 1}
    trainer.save()

    resumed = make_trainer()
    assert resumed.loader_state == {"cursor": 1}
    for original, restored in ((trainer.net, resumed.net), (trainer.ema, resumed.ema)):
        state = restored.state_dict()
        for name, tensor in original.state_dict().items():
            assert torch.equal(state[name], tensor), name

    expected = trainer.step(samples)
    actual = resumed.step(samples)
    assert not torch.equal(first.visualization[0].latents, expected.visualization[0].latents)
    assert actual.step == expected.step == 2
    assert actual.gradient.lr == expected.gradient.lr != first.gradient.lr
    torch.testing.assert_close(actual.visualization[0].x_t, expected.visualization[0].x_t)
    torch.testing.assert_close(actual.scalars["loss_total"], expected.scalars["loss_total"])
    expected_ema = load_flat(trainer.export(tmp_path / "uninterrupted.pt", ema=True))
    actual_ema = load_flat(resumed.export(tmp_path / "resumed.pt", ema=True))
    torch.testing.assert_close(actual_ema.state, expected_ema.state)
