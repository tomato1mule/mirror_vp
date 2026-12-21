# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import pytest
import torch

from mirror_vp.adapters.wan.tokenizer import WanVideoTokenizer
from mirror_vp.planner.captions import GlobalCaption, WindowCaption
from mirror_vp.planner.inference.config import InferenceConfig, InferenceGeometry
from mirror_vp.planner.inference.model import PlannerModel, PlanRequest
from mirror_vp.planner.inference.text_bank import TextBank
from tests._toy import ByteTokenizer, TinyWan, toy_net, toy_reasoner


def build_model(device):
    torch.manual_seed(0)
    config = InferenceConfig(
        frame_hw=(64, 96),
        stream_window_lf=6,
        observe_chunk_lf=3,
        max_context_lf=4,
        max_prediction_lf=4,
        max_sessions=2,
        parallel_guidance=True,
        text_block_tokens=256,
    )
    codec = WanVideoTokenizer(TinyWan(device), compile_decoder=True)
    geometry = InferenceGeometry.resolve(config, codec, device=device)
    bank = TextBank(toy_reasoner(device), ByteTokenizer(), config=config, geometry=geometry)
    net = toy_net(device, dtype=torch.bfloat16)
    with torch.no_grad():
        net.likelihood_head.projection.weight.normal_(std=0.05)
    return PlannerModel(
        config,
        net=net,
        tokenizer=codec,
        text_bank=bank,
        geometry=geometry,
        guide_net=toy_net(device, dtype=torch.bfloat16),
    )


def test_scoring_across_cache_wrap_preserves_the_stream(device):
    model = build_model(device)
    session = model.new_session(decoding=True)
    pixels = torch.randint(256, (49, 64, 96, 3), dtype=torch.uint8)
    initial = session.reset(pixels[:21])
    assert initial.frames.shape == pixels[:21].shape
    assert initial.likelihood.first_lf == 1 and initial.likelihood.n_lf == 5

    def plan():
        rng = torch.Generator(device=device).manual_seed(7)
        return session.plan(num_lf=2, auto_guidance_scale=1.5, generator=rng, num_steps=2)

    before = plan()
    preview = session.decode(before)
    # Seven latent frames force intermediate writes around the six-frame ring.
    trial = session.observe(pixels[21:], commit=False)
    torch.testing.assert_close(plan().latents, before.latents)
    torch.testing.assert_close(session.decode(before), preview)
    committed = session.observe(pixels[21:])
    assert committed.frames.shape == pixels[21:].shape
    assert committed.start_lf == trial.likelihood.first_lf == 6
    assert trial.likelihood.n_lf == 7
    torch.testing.assert_close(committed.latents, trial.latents)
    torch.testing.assert_close(committed.likelihood.nll_per_lf(0.5), trial.likelihood.nll_per_lf(0.5))
    with pytest.raises(RuntimeError):
        session.decode(before)


def test_batched_plans_after_releasing_the_text_encoder(device):
    with torch.inference_mode():
        model = build_model(device)
        bank = model.text_bank
        global_id = bank.add_global(GlobalCaption(resume_s=12.0))
        a, b = model.new_session(), model.new_session()
        a.reset(torch.randn(3, 4, 6, 48, device=device), global_text=global_id)
        b.reset(torch.randn(5, 4, 6, 48, device=device))

        solos, requests = [], []
        for session, goal, seed in ((a, "mine ore", 7), (b, "chop oak", 8)):
            caption = WindowCaption(caption=goal)
            rng = torch.Generator(device=device).manual_seed(seed)
            solos.append(
                session.plan(num_lf=3, text=caption, text_guidance_scale=2.0, generator=rng.clone_state(), num_steps=3)
            )
            stored = bank.add_window(caption, num_lf=3)
            requests.append(PlanRequest(session, num_lf=3, text=stored, text_guidance_scale=2.0, generator=rng))

        bank.release_encoder(window_num_lfs=[3])
        for plan, solo in zip(model.plan(requests, num_steps=3), solos, strict=True):
            torch.testing.assert_close(plan.latents, solo.latents, atol=3e-2, rtol=3e-2)
    # Evaluators close sessions outside the inference context that allocated their caches.
    a.close()
    b.close()


def test_decode_keeps_its_context_when_the_input_is_reused(device):
    session = build_model(device).new_session(decoding=False)
    frames = torch.randn(10, 4, 6, 48, device=device)
    observation = session.reset(frames)
    plan = session.plan(num_lf=2, num_steps=2)
    expected = session.decode(plan)
    frames.zero_()
    observation.latents.zero_()
    torch.testing.assert_close(session.decode(plan), expected)


def test_reset_failure_invalidates_only_a_cleared_stream(device, monkeypatch):
    model = build_model(device)
    session = model.new_session()
    frames = torch.randn(2, 4, 6, 48, device=device)
    first = session.reset(frames)
    with pytest.raises(ValueError):
        session.reset(frames[:0])
    assert session.history_kv().session_version == first.session_version

    def fail(**kwargs):
        raise RuntimeError("forward failed")

    with monkeypatch.context() as patch:
        patch.setattr(model.net, "forward", fail)
        with pytest.raises(RuntimeError, match="forward failed"):
            session.reset(frames)
    with pytest.raises(RuntimeError):
        session.observe(frames)
    session.reset(frames)
