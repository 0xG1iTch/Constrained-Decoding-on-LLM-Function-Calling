import json
from pathlib import Path
from typing import Dict, Set, Union

from pydantic import TypeAdapter, ValidationError


_VOCABULARY: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


class VocabParser:
    """Parses model vocabulary and maps token IDs to string representations.
    Handles token-to-string decoding, vocabulary loading, and prefix matching
    for constrained decoding state transitions.
    """

    def __init__(self, vocab_file_path: Union[str, Path]) -> None:
        """Initialize VocabParser by loading the vocabulary JSON file.
        Args:
            vocab_file_path: Path to the vocabulary file from Small_LLM_Model.
        """
        self.vocab_file_path = Path(vocab_file_path)
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.cleaned_id_to_token: Dict[int, str] = {}
        self._load_vocab()

        self._token_ids_by_text: dict[str, list[int]] = {}
        printable_tokens: list[tuple[int, str]] = []
        for token_id, token in self.cleaned_id_to_token.items():
            if not token:
                continue
            self._token_ids_by_text.setdefault(token, []).append(token_id)
            if token.isascii() and token.isprintable():
                printable_tokens.append((token_id, token))
        self._max_token_length = max(
            map(len, self._token_ids_by_text), default=0
        )
        self._printable_ascii_tokens = tuple(printable_tokens)

    def _load_vocab(self) -> None:
        """Read the vocabulary and build its raw and cleaned mappings."""
        try:
            with self.vocab_file_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Vocabulary file not found at: {self.vocab_file_path}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid JSON format in vocab file {self.vocab_file_path}: "
                f"{exc}"
            ) from exc

        try:
            vocabulary = _VOCABULARY.validate_python(data, strict=True)
        except ValidationError as exc:
            raise ValueError(
                "Vocab file must be a JSON object (str -> int)."
            ) from exc

        for token, idx in vocabulary.items():
            if isinstance(idx, int):
                self.token_to_id[token] = idx
                self.id_to_token[idx] = token
                self.cleaned_id_to_token[idx] = self._clean_token(token)

    @staticmethod
    def _clean_token(token: str) -> str:
        """Convert the tokenizer's space marker into a space."""
        return token.replace("Ġ", " ")

    def get_token_str(self, token_id: int) -> str:
        """Get the string representation for a given token ID."""
        return self.cleaned_id_to_token.get(token_id, "")

    def get_matching_token_ids(
        self, allowed_tokens: Set[str], prefix: str = ""
    ) -> Set[int]:
        """Find token IDs matching allowed continuations or prefixes.
        Args:
            allowed_tokens: The set of exact target strings allowed.
            prefix: Partial string already emitted in the current state.
        Returns:
            Set of valid token IDs that can be legally sampled next.
        """
        valid_ids: Set[int] = set()
        prefix_length = len(prefix)
        for target in allowed_tokens:
            end_limit = min(
                len(target), prefix_length + self._max_token_length
            )
            for end in range(prefix_length + 1, end_limit + 1):
                token_text = target[prefix_length:end]
                token_ids = self._token_ids_by_text.get(token_text)
                if token_ids is not None:
                    valid_ids.update(token_ids)
        return valid_ids

    @property
    def printable_ascii_tokens(self) -> tuple[tuple[int, str], ...]:
        """Return IDs and cleaned text for nonempty printable ASCII tokens."""
        return self._printable_ascii_tokens

    @property
    def vocab_size(self) -> int:
        """Return total vocabulary size."""
        return len(self.id_to_token)
