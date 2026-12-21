import os

from torch import Tensor

EOS_TOKEN_ID = 151645  # <|im_end|>
BOG_TOKEN_ID = 151652  # <|vision_start|>: final token of every rendered prompt
# <|endoftext|>: pads unused text slots; must stay masked out of all attention
# (attending to filler was measured at +10.4% initial loss and non-finite gradients under FP8).
FILLER_TOKEN_ID = 151643
PROMPT_TERMINUS = "<|im_end|><|vision_start|>"


class Cosmos3Tokenizer:
    def __init__(self, tokenizer_dir: str | os.PathLike):
        """`tokenizer_dir`: the released tokenizer directory (`text_tokenizer` of the release)."""
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))

    def tokenize(self, text: str) -> Tensor:
        """Text -> its token ids [L] int64 on the host: one ChatML user turn, the generation prompt
        and the pretrained terminus. No padding."""
        rendered = (
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + PROMPT_TERMINUS
        )
        ids = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        assert ids[-1].item() == BOG_TOKEN_ID and ids[-2].item() == EOS_TOKEN_ID, (
            f"prompt must end EOS+BOG, got {ids[-2:].tolist()}"
        )
        return ids
