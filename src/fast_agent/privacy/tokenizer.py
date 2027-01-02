"""Offline byte-level BPE and source character offsets for OpenAI Privacy Filter."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING

from fast_agent.privacy.model_resolver import (
    DEFAULT_PRIVACY_FILTER_REPO,
    DEFAULT_PRIVACY_FILTER_REVISION,
    PRIVACY_FILTER_TOKENIZER_SHA256,
)
from fast_agent.session.trace_export_errors import SessionExportPrivacyFilterError

if TYPE_CHECKING:
    from pathlib import Path

# GPT-2 ByteLevel represents these bytes as consecutive characters from U+0100.
# All other bytes retain their Latin-1 code points.
_BYTE_DECODER = {
    256 + index: byte for index, byte in enumerate([*range(33), *range(127, 161), 173])
}


class PrivacyFilterTokenizer:
    """Use the snapshot's exact ranks, split pattern and special tokens, not a preset."""

    def __init__(self, path: Path) -> None:
        import tiktoken

        try:
            data = path.read_bytes()
        except OSError as exc:
            raise SessionExportPrivacyFilterError(f"Cannot read {path}: {exc}") from exc

        # A different normalizer, merge order or post-processor could silently shift spans.
        if hashlib.sha256(data).hexdigest() != PRIVACY_FILTER_TOKENIZER_SHA256:
            raise SessionExportPrivacyFilterError(
                f"Unsupported privacy filter tokenizer at {path}. Use the unmodified "
                f"tokenizer.json from {DEFAULT_PRIVACY_FILTER_REPO} at "
                f"revision {DEFAULT_PRIVACY_FILTER_REVISION}."
            )

        spec = json.loads(data)
        # The ranks already encode merge priority. Release the large merges list.
        vocab = spec.pop("model")["vocab"]
        self._encoding = tiktoken.Encoding(
            name="openai-privacy-filter",
            pat_str=spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
            mergeable_ranks={
                token.translate(_BYTE_DECODER).encode("latin-1"): rank
                for token, rank in vocab.items()
            },
            special_tokens={item["content"]: item["id"] for item in spec["added_tokens"]},
        )

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Return token IDs and half-open Python character ranges in the original text."""
        try:
            source = text.encode("utf-8")
        except UnicodeEncodeError:
            raise SessionExportPrivacyFilterError(
                "Privacy filter input is not valid UTF-8."
            ) from None

        ids = self._encoding.encode(text, allowed_special="all")
        pieces = self._encoding.decode_tokens_bytes(ids)
        if b"".join(pieces) != source:
            raise SessionExportPrivacyFilterError(
                "Privacy filter tokenization did not preserve the input bytes."
            )

        # Count UTF-8 leading bytes. When a token starts with a continuation byte,
        # it overlaps the preceding token by one character, even across windows.
        offsets: list[tuple[int, int]] = []
        end = 0
        for piece in pieces:
            start = end - 1 if 0x80 <= piece[0] < 0xC0 else end
            end += sum(not 0x80 <= byte < 0xC0 for byte in piece)
            offsets.append((start, end))
        return ids, offsets
