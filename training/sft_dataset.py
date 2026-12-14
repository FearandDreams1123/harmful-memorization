"""verl SFT dataset that uses the prompt template of Appendix F.

verl's ``SFTDataset`` wraps the prompt in a plain user turn. Here, training and inference share the template in
``hmi.generation.build_chat``, which adds an instruction and opens the code block in the assistant turn.
"""
from verl.utils.dataset.sft_dataset import SFTDataset

from hmi.generation import build_chat


class CodeSFTDataset(SFTDataset):
    def __init__(self, parquet_files, tokenizer, config):
        super().__init__(parquet_files, tokenizer, config)
        self.tokenizer = _TemplateTokenizer(self.tokenizer)


class _TemplateTokenizer:
    """Delegates to a tokenizer, but expands the single user turn built by verl into the paper's prompt."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        if name.startswith("_"):  # avoid infinite recursion while unpickling in data loader workers
            raise AttributeError(name)
        return getattr(self._tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        (user_turn,) = messages
        return self._tokenizer.apply_chat_template(build_chat(user_turn["content"]), **kwargs)
