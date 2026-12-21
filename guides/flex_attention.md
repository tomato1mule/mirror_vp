# Block-sparse attention with compiled mask functions

This guide explains the attention pattern everything in this repository is built on: how an
arbitrary attention rule becomes a statically compiled block-sparse mask, how a step's content
varies without any tensor shape changing, and what a rule may and may not contain. The code is in
`src/core/attention/flex/` (`mask.py`, `build_mask.py`, `attn.py`, `policy.py`) and
`src/core/attention/mot.py`.

## 1. The idea
A training step or an inference call holds a different amount of real content every time: videos
of different lengths and resolutions, a varying number of windows, captions of any length. The
usual answer is a batch dimension, padding per row and a dense mask. Here there is **no batch
dimension**. Every array is one flat token axis of a size fixed when the model is built, the
content of a step is laid on it, and *which token may attend which* is a function of two token
indices:

```python
def mask_fn(q, k) -> Tensor:        # q, k: tuples of index tensors, one per array axis
    return some_boolean_rule(q[0], k[0])
```

`FlexMask.from_mask_fn(mask_fn, q_arr_shape=..., kv_arr_shape=..., device=..., policy=...)` turns
the rule into a block mask: the two axes are cut into blocks (128 tokens on most stacks; the
runtime policy of section 7 decides), a block pair
is skipped when the rule is false everywhere in it, taken whole when it is true everywhere, and
evaluated token by token otherwise. Attention cost follows the visited blocks, not the axis length.
Three consequences shape the rest of the code:

- **The batch is data, not shape.** Two videos in one step are two runs of tokens that the rule
  keeps apart. A third video changes values, not shapes.
- **Padding is free in attention.** A padded block pair is skipped.
- **Every shape is a constant of the run**, so every graph is compiled once
  (`fullgraph=True, dynamic=False`).

## 2. How a rule varies without recompiling
The mask builder is compiled once per rule and geometry
(`_create_block_mask_* = torch.compile(create_block_mask, fullgraph=True, dynamic=False)`). Its
cache key is the rule's code object, the two array shapes, and the shape and dtype of every tensor
the rule captures. The VALUES of the captured tensors are not part of the key. A rule is therefore
written as a factory that captures id tensors:

```python
def make_text_route_mask_fn(*, query_route: Tensor, key_route: Tensor):   # both int32, one id per token
    def mask_fn(q, k) -> Tensor:
        return key_route[k[0]] == query_route[q[0]]
    return mask_fn
```

Each step builds fresh id tensors of the same shape and dtype and passes them through the same
factory. A different mix of videos, another window draw, another caption: zero recompilations.
`tests/planner/trainer/test_loss.py` and `tests/planner/trainer/test_trainer.py` run varying mixes
under `torch._dynamo.config.patch(error_on_recompile=True)`.

Everything that can be computed outside the rule is computed outside, eagerly, on integers, and
written into the id tensors. The rule itself stays a handful of gathers and comparisons. This is
the division of labour of the whole repository: flexible, eager code at the boundary decides what
a step contains; the compiled core only reads ids.

## 3. The dialect of a rule
A rule must lower to every attention backend, including the FLASH (FlashAttention-4) backend,
whose code generator accepts little. Write a rule as a boolean combination of:

1. a gather of a captured 1-D tensor by `q[axis]` or `k[axis]`;
2. a comparison between gathered values;
3. a comparison of a raw index with an integer literal.

Not available inside a rule: `%`, arithmetic on a gathered value, `min` / `max` / `clamp`, a
captured 0-dim tensor, Python control flow on tensor values. What needs them is done on the host
before the ids are written: an interval is clamped at its video's first frame when the id tensor
is built, not inside the rule.

Captured ids are **int32**. Int64 ids cost up to 1.3x in attention time on some GPUs and are
never needed; the factories assert the dtype and the packers bound every id below 2^31 before any
tensor exists.

## 4. Composite ids instead of extra terms
Isolation between videos, windows, sessions or guidance branches is not a term of the rule. It is
folded into the id:

```
global_lf  = video * lf_stride + latent_frame        (training, `planner/trainer/masks.py`)
key_lf     = segment * SEGMENT_LF_STRIDE + latent_frame   (inference, `planner/inference/masks.py`)
```

An interval comparison on such an id cannot cross a video, because the stride exceeds every legal
frame index. The same comparisons that route attention enforce isolation, at no extra gather.

## 5. Padding and sentinels
Every axis is padded only at its tail. A padded token takes no part in attention because of the id
VALUES it carries, never because of a validity term in the rule:

| sentinel | on | effect |
|---|---|---|
| `-1` as a frame or window id | padded keys | below every real interval; equal only to another `-1`, which a `>= 0` guard on the query side excludes |
| the empty interval `[0, 0)` | padded queries | admits no key |
| `-2` as a text route | padded video queries | text filler keys carry `-1`; a second sentinel keeps padding from matching padding |

A fully masked query row is legal: the kernel clamps the softmax denominator and the row comes out
as zeros. There is no diagonal fallback and no register token; nothing is inserted to make a row
"valid". Only the TOTAL length of an axis must be a multiple of the block size, and that tail is
masked like any other padding.

## 6. Several key sets: merging by log-sum-exp
A query often reads keys that live in different places: its own row, a cache of earlier frames,
another tower's text keys. Concatenating them would copy large tensors at every call. Instead each
source is attended separately with its own mask, each call also returns the log of its softmax
denominator, and the results are recombined exactly (`mot_attention(q, *sources)`):

```
attention over the union  =  sum_s  softmax_s(lse_s) * attention over source s
```

A source is `((k, v), mask)`. Sources must be disjoint key sets. A source that offers a query no
key contributes weight zero. This is how a mixture of transformers (a text tower read by a video
tower) and a key/value cache are the same mechanism here.

## 7. Building a mask
```python
with torch.enable_grad():            # the compiled builder guards on the global grad mode
    mask = FlexMask.from_mask_fn(mask_fn, q_arr_shape=(n_q,), kv_arr_shape=(n_kv,), device=device, policy=policy)
out = attention(q, k, v, mask=mask)  # q: [*q_arr_shape, heads, head_dim], bf16
```
- Building under `enable_grad` everywhere keeps a `no_grad` caller (inference, evaluation) from
  compiling a second copy of the builder.
- `policy` (`resolve_flex_runtime_policy(device)`) fixes the block size and the backend for a
  device: FLASH where the installed stack is verified for it, Triton otherwise. The mask carries
  its policy to the attention call. Resolve it once, eagerly, and build axes from
  `policy.round_self(n)` / `policy.round_kv(n)`.
- An array shape may have several axes (`q[0]`, `q[1]`, ...); the planner uses flat axes.
- Every distinct (rule, shapes) is one graph of a process-wide compiled builder (the default one,
  whose masks may have partial blocks; a second one serves the strict whole-block contract of
  `allow_partial_blocks=False`), and the compiler keeps at most
  `torch._dynamo.config.recompile_limit` graphs of a builder (8 by default; a training step has
  three rules, an inference model several layouts). Past the limit a compiled function normally
  falls back to eager execution without a word, which for this builder means evaluating the rule on
  the full query x key grid: tens of times slower, quadratic in memory. The builder is compiled as
  one graph so that the compiler raises instead. An entrypoint sets the limit above its count
  (the scripts of this repository set 32) together with `automatic_dynamic_shapes = False`.

## 8. Important runtime invariants & caveats
| invariant | rationale |
|---|---|
| no dense token masks | quadratic memory, and the mask builder would re-trace per shape |
| bf16 queries, keys, and values in `attention` | the kernels are specialized for bf16; fp32 work lives in explicit islands around the trunk |
| no outer autocast context around a network forward | precision is built into the architecture (`core/runtime.py::deny_outer_autocast`) |
| activation checkpointing requires compiled blocks | checkpointing sits inside the block's forward and recomputes the compiled graph |
| FP8 conversion precedes compilation | FP8 conversion replaces linear modules before graphs are traced through them |
| `recompile_limit` above distinct `(rule, shapes)` | prevents silent fallback to dense eager evaluation (section 7) |
| FP8 linears require hardware FP8 GEMM support | verified eagerly at setup (`core/runtime.py::require_fp8_device`) |

Keep activation checkpointing controlled via the block's `activation_checkpointing=` flag (wrapping a
block externally with `torch.utils.checkpoint` would double-checkpoint), and derive devices from
input tensors, module parameters, or explicit caller arguments rather than hardcoding `"cuda"`.

The verified NVIDIA stack is used with one change to it. The backward preprocess of that
FlashAttention build signals a dependent kernel launch before it has finished writing, which the
block-sparse backward does not wait for; `resolve_flex_runtime_policy` turns the flag off by
wrapping one constructor of the installed package, once per process, the first time it resolves
the FLASH backend on a device, and only when the installed versions and signatures are exactly the
verified ones. Any other installation is left untouched and takes the Triton backend
(`core/attention/flex/policy.py`).

## 9. Checklist for a new rule
1. Decide the flat layout of the query and key axes and their fixed capacities.
2. Give every token the ids the rule needs; fold isolation into composite ids.
3. Write the factory: assert int32, capture, return a rule of gathers and comparisons.
4. Clamp, sort and bound on the host while writing the ids; give padding its sentinels.
5. Verify mask isolation and padding rows on a small geometry (`tests/test_trainer.py`).
6. Run varying content under `error_on_recompile=True`.
