from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import tiktoken

from fast_agent.privacy.privacy_filter_onnx import (
    OpenAIPrivacyFilterOnnxSanitizer,
    _load_viterbi_transition_biases,
    _merge_spans,
    _privacy_filter_device,
    _provider_status_message,
    _replace_spans,
    _resolve_onnx_execution_providers,
)
from fast_agent.privacy.sanitizer import RedactionSpan
from fast_agent.privacy.tokenizer import PrivacyFilterTokenizer
from fast_agent.session.trace_export_errors import SessionExportPrivacyFilterError

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def tokenizer_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # A tiny subset of the pinned ByteLevel vocabulary, including a split emoji.
    spec = {
        "pre_tokenizer": {"pretokenizers": [{"pattern": {"Regex": r"\w+| ?[^\s\w]+|\s+"}}]},
        "model": {
            "vocab": {
                "!": 0,
                "hi": 3686,
                "Ġ": 220,
                "Ċ": 198,
                "æĿİ": 36133,
                "ð": 172,
                "Ł": 253,
                "ðŁ": 4103,
                "ĠðŁ": 9552,
                "¦": 99,
                "Ĭ": 232,
            },
        },
        "added_tokens": [{"content": "<|start|>", "id": 200006}],
    }
    path = tmp_path / "tokenizer.json"
    data = json.dumps(spec).encode()
    path.write_bytes(data)
    monkeypatch.setattr(
        "fast_agent.privacy.tokenizer.PRIVACY_FILTER_TOKENIZER_SHA256",
        hashlib.sha256(data).hexdigest(),
    )
    return path


def test_privacy_tokenizer_preserves_snapshot_ids_and_overlapping_offsets(
    tokenizer_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A preset could download its own vocabulary and has different special tokens.
    monkeypatch.setattr(tiktoken, "get_encoding", Mock(side_effect=AssertionError("preset")))
    ids, offsets = PrivacyFilterTokenizer(tokenizer_path).encode("hi 🦊李!<|start|>\n")

    # Reference: tokenizers 0.23.3 and the published privacy-filter tokenizer.json.
    assert ids == [3686, 9552, 99, 232, 36133, 0, 200006, 198]
    assert offsets == [(0, 2), (2, 4), (3, 4), (3, 4), (4, 5), (5, 6), (6, 15), (15, 16)]


def test_privacy_tokenizer_rejects_unrecognized_snapshot(tokenizer_path: Path) -> None:
    tokenizer_path.write_text("{}", encoding="utf-8")
    with pytest.raises(SessionExportPrivacyFilterError, match="unmodified tokenizer.json"):
        PrivacyFilterTokenizer(tokenizer_path)


def test_privacy_tokenizer_rejects_lossy_input(
    tokenizer_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = PrivacyFilterTokenizer(tokenizer_path)
    with pytest.raises(SessionExportPrivacyFilterError, match="UTF-8"):
        tokenizer.encode("\ud800")
    monkeypatch.setattr(tiktoken.Encoding, "decode_tokens_bytes", lambda self, ids: [b"hi"])
    with pytest.raises(SessionExportPrivacyFilterError, match="preserve the input bytes"):
        tokenizer.encode("hi!")


@pytest.mark.parametrize("prefix_length", [0, 124])
def test_onnx_sanitizer_redacts_a_split_character_once_across_windows(
    tokenizer_path: Path, monkeypatch: pytest.MonkeyPatch, prefix_length: int
) -> None:
    np = pytest.importorskip("numpy")
    ort = pytest.importorskip("onnxruntime")
    monkeypatch.setenv("FAST_AGENT_PRIVACY_FILTER_MAX_WINDOW_TOKENS", "128")
    monkeypatch.setenv("FAST_AGENT_PRIVACY_FILTER_WINDOW_OVERLAP_TOKENS", "2")
    config = {"id2label": ["O", "S-private_person"]}
    (tokenizer_path.parent / "config.json").write_text(json.dumps(config), encoding="utf-8")
    session = Mock()
    session.get_providers.return_value = ["CPUExecutionProvider"]
    session.get_inputs.return_value = [
        SimpleNamespace(name="input_ids"),
        SimpleNamespace(name="attention_mask"),
    ]
    windows = []

    def run(_outputs, inputs):
        ids = inputs["input_ids"]
        windows.append(ids[0].tolist())
        assert ids.dtype == inputs["attention_mask"].dtype == np.int64
        np.testing.assert_array_equal(inputs["attention_mask"], np.ones_like(ids))
        # Only the last byte of 🦊 is tagged, in both windows when it crosses the seam.
        private = ids == 232
        return [np.stack([~private, private], axis=-1).astype(np.float32) * 10]

    session.run.side_effect = run
    monkeypatch.setattr(ort, "InferenceSession", Mock(return_value=session))
    sanitizer = OpenAIPrivacyFilterOnnxSanitizer(tokenizer_path.parent, device="cpu")
    prefix = "!" * prefix_length
    result = sanitizer.sanitize_text(prefix + "hi 🦊李!")

    if prefix:
        assert windows == [[0] * 124 + [3686, 9552, 99, 232], [99, 232, 36133, 0]]
    else:
        assert windows == [[3686, 9552, 99, 232, 36133, 0]]
    start = prefix_length + 3
    assert result.spans == (RedactionSpan(label="private_person", start=start, end=start + 1),)
    assert result.text == prefix + "hi <PRIVATE_PERSON>李!"


def test_merge_spans_preserves_adjacent_entities() -> None:
    spans = _merge_spans(
        [
            RedactionSpan(label="private_email", start=0, end=5),
            RedactionSpan(label="private_phone", start=5, end=10),
        ]
    )

    assert spans == [
        RedactionSpan(label="private_email", start=0, end=5),
        RedactionSpan(label="private_phone", start=5, end=10),
    ]


def test_merge_spans_unions_same_label_overlap() -> None:
    spans = _merge_spans(
        [
            RedactionSpan(label="private_person", start=0, end=5),
            RedactionSpan(label="private_person", start=3, end=9),
        ]
    )

    assert spans == [RedactionSpan(label="private_person", start=0, end=9)]


def test_merge_spans_drops_overlapping_distinct_label() -> None:
    # Replacement requires non-overlapping spans; deterministically keep the
    # earlier detection rather than silently mislabeling a merged span.
    spans = _merge_spans(
        [
            RedactionSpan(label="private_email", start=0, end=10),
            RedactionSpan(label="private_phone", start=5, end=12),
        ]
    )

    assert spans == [RedactionSpan(label="private_email", start=0, end=10)]


def test_replace_spans_handles_many_redactions_in_linear_pass() -> None:
    text = "a Alice b Alice c Alice d"
    spans = [
        RedactionSpan(label="private_person", start=2, end=7),
        RedactionSpan(label="private_person", start=10, end=15),
        RedactionSpan(label="private_person", start=18, end=23),
    ]

    redacted = _replace_spans(text, spans)

    assert redacted == "a <PRIVATE_PERSON> b <PRIVATE_PERSON> c <PRIVATE_PERSON> d"


def test_load_viterbi_transition_biases_reads_default_operating_point(tmp_path) -> None:
    path = tmp_path / "viterbi_calibration.json"
    path.write_text(
        json.dumps(
            {
                "operating_points": {
                    "default": {
                        "biases": {
                            "transition_bias_background_to_start": 1.25,
                            "transition_bias_inside_to_end": -0.5,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    biases = _load_viterbi_transition_biases(path)

    assert biases["transition_bias_background_to_start"] == 1.25
    assert biases["transition_bias_inside_to_end"] == -0.5
    assert biases["transition_bias_background_stay"] == 0.0


def test_resolve_onnx_execution_providers_prefers_cuda_for_auto() -> None:
    providers = _resolve_onnx_execution_providers(
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
        device="auto",
        cuda_device_id=2,
    )

    assert providers == [
        ("CUDAExecutionProvider", {"device_id": "2"}),
        "CPUExecutionProvider",
    ]


def test_privacy_filter_device_normalizes_supported_values() -> None:
    assert _privacy_filter_device("  CUDA  ") == "cuda"


def test_resolve_onnx_execution_providers_allows_cpu_override() -> None:
    providers = _resolve_onnx_execution_providers(
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
        device="cpu",
    )

    assert providers == ["CPUExecutionProvider"]


def test_resolve_onnx_execution_providers_requires_cuda_when_requested() -> None:
    with pytest.raises(SessionExportPrivacyFilterError):
        _resolve_onnx_execution_providers(
            available_providers=["CPUExecutionProvider"],
            device="cuda",
        )


def test_provider_status_reports_cuda_fallback() -> None:
    message = _provider_status_message(
        device="auto",
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
        requested_providers=[
            ("CUDAExecutionProvider", {"device_id": "0"}),
            "CPUExecutionProvider",
        ],
        active_providers=["CPUExecutionProvider"],
    )

    assert message == (
        "Privacy filter: provider CPUExecutionProvider "
        "(CUDA was available but failed to initialize; using CPU fallback)."
    )


def test_provider_status_reports_cuda_active() -> None:
    message = _provider_status_message(
        device="auto",
        available_providers=["CPUExecutionProvider", "CUDAExecutionProvider"],
        requested_providers=[
            ("CUDAExecutionProvider", {"device_id": "0"}),
            "CPUExecutionProvider",
        ],
        active_providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert message == (
        "Privacy filter: provider CUDAExecutionProvider (GPU; fallback: CPUExecutionProvider)."
    )
