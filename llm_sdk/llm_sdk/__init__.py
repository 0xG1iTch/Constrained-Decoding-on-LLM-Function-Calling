# ABOUTME: LLM SDK for local model inference using Hugging Face transformers.
# ABOUTME: Provides Small_LLM_Model class for loading and running causal language models.

from inspect import signature
from threading import Lock
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel, logging
from huggingface_hub import hf_hub_download
import os


logging.set_verbosity_error()  # keep the console clean


class Small_LLM_Model:
    """Utility class wrapping a lightweight Hugging Face causal-LM for fast, low-memory experimentation.

    Parameters
    ----------
    model_name: str, default="Qwen/Qwen3-0.6B"
        Identifier of the model on the HF Hub.
    device: str | None, default=None
        Computation device. If *None* we automatically select ``mps`` when available on macOS,
        ``cuda`` when available, otherwise we fall back to ``cpu``.
    dtype: torch.dtype | None, default=None
        Numerical precision. When using a GPU or MPS we default to ``float16`` to keep memory
        usage reasonable; on CPU we keep ``float32`` for maximum compatibility.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        *,
        device: str | None = None,
        dtype: torch.dtype | None = None,
        trust_remote_code: bool = True,
    ) -> None:
        self._model_name = model_name

        # Auto-select device with priority: mps > cuda > cpu
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self._device = device

        if dtype is None:
            dtype = torch.float16 if self._device in ["cuda", "mps"] else torch.float32
        self._dtype = dtype

        # --- load tokenizer & model -------------------------------------------------
        self._tokenizer: PreTrainedTokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        if self._tokenizer.pad_token_id is None:
            # ensure we have a pad token to keep batch helpers happy
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

        self._model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self._dtype,
            device_map="auto" if self._device == "cuda" else None,
            trust_remote_code=trust_remote_code,
        )
        self._model.to(self._device)
        self._model.eval()
        forward_parameters = signature(self._model.forward).parameters
        self._use_cache = {"past_key_values", "use_cache"} <= forward_parameters.keys()
        self._keep_last_logit = "logits_to_keep" in forward_parameters
        self._inference_lock = Lock()
        self._cached_input: list[int] = []
        self._cached_output: list[float] = []
        self._past_key_values: Any = None

        # switch to inference-only mode
        for p in self._model.parameters():
            p.requires_grad = False


    def encode(self, text: str) -> torch.Tensor:
        """Tokenise *text* and return a 2-D ``input_ids`` tensor on the target device."""
        ids = self._tokenizer.encode(text, add_special_tokens=False)
        return torch.tensor([ids], device=self._device, dtype=torch.long)


    def decode(self, ids: torch.Tensor | list[int]) -> str:
        """Inverse of :py:meth:`encode`. Removes special tokens."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return self._tokenizer.decode(ids, skip_special_tokens=True)


    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return the next-token logits, reusing a matching prefix when supported."""
        with self._inference_lock:
            return self._get_cached_logits(input_ids)

    def _get_cached_logits(self, input_ids: list[int]) -> list[float]:
        """Use the most recent prefix and replace the cache after inference."""
        if not input_ids:
            raise ValueError("At least one input token is required.")
        if input_ids == self._cached_input:
            return self._cached_output.copy()

        options: dict[str, Any] = {}
        new_ids = input_ids
        if self._use_cache:
            options["use_cache"] = True
            cached_length = len(self._cached_input)
            if (self._past_key_values is not None
                    and len(input_ids) > cached_length
                    and input_ids[:cached_length] == self._cached_input):
                new_ids = input_ids[cached_length:]
                options["past_key_values"] = self._past_key_values
        if self._keep_last_logit:
            options["logits_to_keep"] = 1

        input_tensor = torch.tensor([new_ids], device=self._device, dtype=torch.long)
        self._past_key_values = None  # An interrupted forward may mutate the old cache.
        with torch.no_grad():
            out = self._model(input_ids=input_tensor, **options)
        logits = out.logits[0, -1].tolist()
        self._cached_input = input_ids.copy()
        self._cached_output = [float(x) for x in logits]
        self._past_key_values = getattr(out, "past_key_values", None)
        return self._cached_output.copy()

    def score_continuation(
        self, prefix_ids: list[int], continuation_ids: list[int]
    ) -> float:
        """Return the mean log probability of a continuation given a prefix."""
        if not prefix_ids or not continuation_ids:
            raise ValueError("The prefix and continuation must contain tokens.")
        combined = prefix_ids + continuation_ids[:-1]
        inputs = torch.tensor([combined], device=self._device, dtype=torch.long)
        targets = torch.tensor(continuation_ids, device=self._device, dtype=torch.long)
        options = {"logits_to_keep": len(continuation_ids)} if self._keep_last_logit else {}
        with self._inference_lock, torch.no_grad():
            output = self._model(input_ids=inputs, **options)
            logits = output.logits[0, -len(continuation_ids):].float()
            scores = logits.log_softmax(dim=-1).gather(1, targets[:, None])
        return float(scores.mean().item())


    def get_path_to_vocab_file(self) -> str:
        vocab_file_name = self._tokenizer.vocab_files_names.get('vocab_file', "vocab.json")
        vocab_path = hf_hub_download(
            repo_id=self._model_name,
            filename=vocab_file_name
        )
        return vocab_path


    def get_path_to_merges_file(self) -> str:
        merges_file_name = self._tokenizer.vocab_files_names.get('merges_file', "merges.txt")
        merges_path = hf_hub_download(
            repo_id=self._model_name,
            filename=merges_file_name
        )
        return merges_path


    def get_path_to_tokenizer_file(self) -> str:
        tokenizer_file_name = self._tokenizer.vocab_files_names.get('tokenizer_file', "tokenizer.json")
        tokenizer_path = hf_hub_download(
            repo_id=self._model_name,
            filename=tokenizer_file_name
        )
        return tokenizer_path
