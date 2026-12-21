# Mirror VP

1. VP runs with `torch.compile(fullgraph=True, dynamic=False)`, so tests use the
   same static compilation settings. Eager FlexAttention is much slower and can
   behave differently.
   The Wan decoder compiles for fixed-shape streaming inference and stays eager
   for variable-sized training previews to avoid repeated compilation.
2. Precision, parallelism, and AC are part of the algorithm. Outer autocast can override a module's BF16/FP32 choices. Keep casts and activation checkpointing inside each block.
   Compile the block before FSDP2 sharding so collectives stay outside both the
   compiled graph and the region recomputed during backpropagation.
3. RoPE is RELATIVE. A common shift of query and key positions preserves their
   offsets and attention scores. Different absolute indices alone do not imply
   different algorithms.
4. Keep FlexAttention's `mask_mod` simple and allow partial blocks for flexible
   packing. The predicate runs per query–key pair in partial blocks. Add special
   cases or restrict layouts only if the ACTUALLY VERIFIED speedup on the target
   workload is significant enough to justify the extra complexity.
5. Avoid coupling orthogonal parameters. These are just a few examples.
   - The training algorithm should be invariant to parallelism. Split `global_batch`
     evenly across ranks so the GPU count cannot change the training budget.
   - `train_shift` controls timestep sampling, and `flow_shift` controls the solver
     schedule. Their values can differ.
   - RoPE positions are runtime data. The same row can represent different frames,
     so read `pos` directly instead of inferring it from tensor IDs or shapes.
   - Do not unnecessarily restrict the generality of shapes (e.g., variable lengths
     and broadcasting) without a good practical or principled reason.
