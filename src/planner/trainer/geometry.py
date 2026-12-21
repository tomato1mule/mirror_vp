# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

from dataclasses import dataclass

from ...core.attention.flex.policy import FlexRuntimePolicy
from ..attention_runtime import resolve_planner_flex_policy
from .config import BudgetConfig, TrainerConfig, _require_int
from .distributed import DistContext


def per_rank_budget(slot: BudgetConfig, slots_per_rank: int) -> BudgetConfig:
    """The budget one rank compiles: the three token capacities of `slots_per_rank` slots. The
    per-video cap `max_video_lf` is a property of one video and does not scale."""
    _require_int("slots_per_rank", slots_per_rank, minimum=1)
    return BudgetConfig(
        max_clean_tokens=slot.max_clean_tokens * slots_per_rank,
        max_target_tokens=slot.max_target_tokens * slots_per_rank,
        max_text_tokens=slot.max_text_tokens * slots_per_rank,
        max_video_lf=slot.max_video_lf,
    )


@dataclass(frozen=True)
class ResolvedAttentionLayout:
    budget: BudgetConfig
    policy: FlexRuntimePolicy

    @property
    def block_size(self) -> tuple[int, int]:
        return self.policy.block_size

    @property
    def logical_video_tokens(self) -> int:
        return self.budget.max_total_tokens

    @property
    def physical_video_tokens(self) -> int:
        # The generator trunk may be converted to tensorwise FP8 after construction. Its GEMM M
        # dimension must be %16, so that is a property of the physical compiled axis and not a
        # reason to reject an otherwise valid logical capacity.
        return self.policy.round_self(self.budget.max_total_tokens, extra_multiple=16)

    @property
    def logical_text_tokens(self) -> int:
        return self.budget.max_text_tokens

    @property
    def physical_text_tokens(self) -> int:
        return self.policy.round_self(self.budget.max_text_tokens)

    def receipt(self) -> dict[str, object]:
        return {
            "block_size": list(self.block_size),
            "logical_video_tokens": self.logical_video_tokens,
            "physical_video_tokens": self.physical_video_tokens,
            "video_tail_tokens": self.physical_video_tokens - self.logical_video_tokens,
            "logical_text_tokens": self.logical_text_tokens,
            "physical_text_tokens": self.physical_text_tokens,
            "text_tail_tokens": self.physical_text_tokens - self.logical_text_tokens,
        }


@dataclass(frozen=True)
class RankGeometry:
    """The static shapes ONE rank compiles: its share of the global batch as a budget, resolved
    under the attention runtime of its device.

    Resolved once by the process entrypoint, which sizes its data stream by it, and handed to the
    trainer."""

    slots: int  # samples of the global batch this rank holds
    layout: ResolvedAttentionLayout  # the budget of `slots` slots under the rank's attention runtime

    @property
    def budget(self) -> BudgetConfig:
        return self.layout.budget

    @property
    def policy(self) -> FlexRuntimePolicy:
        return self.layout.policy

    @classmethod
    def resolve(
        cls, config: TrainerConfig, dist: DistContext, *, policy: FlexRuntimePolicy | None = None
    ) -> "RankGeometry":
        """`policy`: a policy the application resolved itself (a requested block size, its own
        tile table); by default the planner's policy for the rank's device, measured kernel tiles
        included (`planner/attention_runtime.py`)."""
        slots = dist.local_share(config.global_batch, name="global_batch")
        policy = resolve_planner_flex_policy(dist.device) if policy is None else policy
        return cls(slots=slots, layout=ResolvedAttentionLayout(per_rank_budget(config.budget, slots), policy))
