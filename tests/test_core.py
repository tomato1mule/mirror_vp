# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import torch

from mirror_vp.core.attention.flex import FlexMask
from mirror_vp.core.attention.mot import mot_attention


def test_attention_with_empty_sources_and_padded_queries(device):
    def mask(queries, keys):
        return FlexMask.from_mask_fn(
            lambda q, k: (q[0] < queries) & (k[0] < keys), q_arr_shape=(128,), kv_arr_shape=(128,), device=device
        )

    q = torch.zeros(128, 2, 64, dtype=torch.bfloat16, device=device, requires_grad=True)
    k1 = torch.zeros_like(q, requires_grad=True)
    k2 = torch.ones_like(q, requires_grad=True)
    v1 = torch.ones_like(q, requires_grad=True)
    v2 = torch.full_like(q, 3, requires_grad=True)
    attention = torch.compile(mot_attention, fullgraph=True, dynamic=False)
    out = attention(q, ((k1, v1), mask(96, 32)), ((k2, v2), mask(64, 96)))

    # Equal logits give every visible key equal weight, including across sources.
    torch.testing.assert_close(out[:64], torch.full_like(out[:64], 2.5))
    torch.testing.assert_close(out[64:96], torch.ones_like(out[64:96]))
    assert not out[96:].any()
    out.float().sum().backward()
    assert all(t.grad.isfinite().all() for t in (q, k1, k2, v1, v2))
    assert q.grad[:64].any()
    assert not q.grad[96:].any()
