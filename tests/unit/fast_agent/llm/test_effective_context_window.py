from __future__ import annotations

import asyncio
import ssl
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import CompactionSettings, GenericSettings, OpenAISettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.compaction_support import (
    CompactAt,
    compaction_trigger_tokens,
)
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_url_discovery import (
    build_ephemeral_model_url_overlay,
    discover_model_url_catalog,
    interrogate_model_url_model,
)
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.runtime_context_window import (
    RuntimeProbeCache,
    clamp_outbound_max_tokens,
    clear_runtime_context_window_cache,
    discover_runtime_context_window,
)
from fast_agent.session.snapshot import _apply_request_settings_to_model_spec


@pytest.fixture(autouse=True)
def _reset_probe_cache():
    clear_runtime_context_window_cache()
    yield
    clear_runtime_context_window_cache()


@dataclass
class _StubCompactionLLM:
    compact_at_override: CompactAt | None = None
    default_compact_at: CompactAt | None = None


class TestContextWindowQueryParam:
    @pytest.mark.parametrize(
        ("spec", "expected"),
        [
            ("generic.Qwen/Qwen4-35B-A3B?context_window=128k", 128_000),
            ("generic.Qwen/Qwen4-35B-A3B?context_window=256ki", 262_144),
            ("generic.Qwen/Qwen4-35B-A3B?context_window=1m", 1_000_000),
            ("generic.Qwen/Qwen4-35B-A3B?context_window=1mi", 1_048_576),
            ("generic.Qwen/Qwen4-35B-A3B?context_window=262144", 262_144),
        ],
    )
    def test_parses_valid_context_window_values(self, spec: str, expected: int) -> None:
        config = ModelFactory.parse_model_string(spec)
        assert config.context_window == expected

    @pytest.mark.parametrize("raw", ["0", "-1000", "999", "abc", "128x", ""])
    def test_rejects_invalid_context_window_values(self, raw: str) -> None:
        with pytest.raises(ModelConfigError, match="Invalid context_window value"):
            ModelFactory.parse_model_string(f"generic.Qwen/Qwen4-35B-A3B?context_window={raw}")

    @pytest.mark.asyncio
    async def test_context_window_override_sets_usage_and_compaction_trigger(self) -> None:
        ctx = Context(
            config=Settings(
                generic=GenericSettings(base_url="http://127.0.0.1:9/v1", api_key="ollama")
            )
        )
        agent = LlmAgent(AgentConfig(name="cw-test"), context=ctx)
        llm = await agent.attach_llm(
            ModelFactory.create_factory(
                "generic.Qwen/Qwen4-35B-A3B?context_window=128k&compaction=client&compact_at=80%"
            )
        )
        assert isinstance(llm, GenericLLM)
        assert llm._context_window_override == 128_000
        assert llm.usage_accumulator.context_window_size == 128_000
        # Explicit ?context_window= skips runtime /v1/models probe even when unreachable
        assert not llm._should_probe_runtime_context_window()

        trigger = compaction_trigger_tokens(
            llm, CompactionSettings(), llm.usage_accumulator.context_window_size
        )
        assert trigger == 102_400

        serialized = _apply_request_settings_to_model_spec("generic.Qwen/Qwen4-35B-A3B", None, llm)
        assert serialized is not None
        assert "context_window=128000" in serialized


class TestRuntimeContextWindowDiscovery:
    @pytest.mark.asyncio
    async def test_discovers_vllm_max_model_len_and_forwards_auth_and_headers(self) -> None:
        seen_headers: list[dict[str, str]] = []
        call_count = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            seen_headers.append(dict(request.headers))
            assert request.url.path == "/v1/models"
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "Qwen/Qwen4-35B-A3B-FP8",
                            "owned_by": "vllm-frontend-rs",
                            "max_model_len": 262_144,
                        }
                    ]
                },
            )

        transport = httpx.MockTransport(handler)
        first = await discover_runtime_context_window(
            base_url="https://example.invalid/v1/",
            wire_model_name="Qwen/Qwen4-35B-A3B-FP8",
            api_key="secret-token",
            default_headers={"X-Custom": "yes"},
            transport=transport,
        )
        second = await discover_runtime_context_window(
            base_url="https://example.invalid/v1",
            wire_model_name="Qwen/Qwen4-35B-A3B-FP8",
            api_key="secret-token",
            default_headers={"X-Custom": "yes"},
            transport=transport,
        )
        assert first == 262_144
        assert second == 262_144
        assert call_count == 1
        assert seen_headers[0]["authorization"] == "Bearer secret-token"
        assert seen_headers[0]["x-custom"] == "yes"

    @pytest.mark.asyncio
    async def test_authenticated_probes_do_not_share_tls_failures_or_results(self) -> None:
        async def probe(cache: RuntimeProbeCache, *, reject: bool) -> int | None:
            async def handle(request: httpx.Request) -> httpx.Response:
                await asyncio.sleep(0)
                if reject:
                    raise httpx.ConnectError("TLS") from ssl.SSLCertVerificationError()
                return httpx.Response(200, json={"data": [{"id": "test", "max_model_len": 8192}]})

            return await discover_runtime_context_window(
                base_url="https://example.invalid/v1",
                wire_model_name="test",
                cache=cache,
                transport=httpx.MockTransport(handle),
            )

        private = RuntimeProbeCache(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
        other = RuntimeProbeCache(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))
        first, second = await asyncio.gather(
            probe(private, reject=True), probe(other, reject=False), return_exceptions=True
        )
        assert isinstance(first, httpx.ConnectError)
        assert second == 8192
        with pytest.raises(httpx.ConnectError):
            await probe(private, reject=True)

    @pytest.mark.asyncio
    async def test_single_flight_deduplication_and_negative_caching(self) -> None:
        calls = 0

        async def slow_fail(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.05)
            raise httpx.ConnectError("connection refused", request=request)

        transport = httpx.MockTransport(slow_fail)
        r1, r2 = await asyncio.gather(
            discover_runtime_context_window(
                base_url="http://unreachable.invalid/v1",
                wire_model_name="Qwen/Qwen4-35B-A3B",
                api_key="ollama",
                transport=transport,
            ),
            discover_runtime_context_window(
                base_url="http://unreachable.invalid/v1",
                wire_model_name="Qwen/Qwen4-35B-A3B",
                api_key="ollama",
                transport=transport,
            ),
        )
        assert r1 is None
        assert r2 is None
        assert calls == 1

        # Negative cache prevents subsequent probes
        r3 = await discover_runtime_context_window(
            base_url="http://unreachable.invalid/v1",
            wire_model_name="Qwen/Qwen4-35B-A3B",
            api_key="ollama",
            transport=transport,
        )
        assert r3 is None
        assert calls == 1

    @pytest.mark.asyncio
    async def test_llamacpp_meta_n_ctx_preferred_and_never_uses_n_ctx_train(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "Qwen4-35B-A3B.gguf",
                                "owned_by": "llamacpp",
                                "meta": {
                                    "n_ctx": 65_536,
                                    "n_ctx_train": 1_048_576,
                                },
                            }
                        ]
                    },
                )
            pytest.fail(f"Unexpected request to {request.url.path}")

        transport = httpx.MockTransport(handler)
        discovered = await discover_runtime_context_window(
            base_url="http://localhost:8080/v1",
            wire_model_name="Qwen4-35B-A3B.gguf",
            transport=transport,
        )
        assert discovered == 65_536

    @pytest.mark.asyncio
    async def test_llamacpp_falls_back_to_props_when_meta_n_ctx_absent(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "older-llama.gguf",
                                "owned_by": "llamacpp",
                                "meta": {"n_ctx_train": 1_048_576},
                            }
                        ]
                    },
                )
            if request.url.path == "/props":
                return httpx.Response(
                    200,
                    json={"default_generation_settings": {"n_ctx": 32_768}},
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        discovered = await discover_runtime_context_window(
            base_url="http://localhost:8081/v1",
            wire_model_name="older-llama.gguf",
            transport=transport,
        )
        assert discovered == 32_768

    @pytest.mark.asyncio
    async def test_generic_llm_applies_probed_window_and_scales_compaction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def fake_probe(**kwargs):
            return 262_144

        monkeypatch.setattr(
            "fast_agent.llm.provider.openai.llm_openai.discover_runtime_context_window",
            fake_probe,
        )
        ctx = Context(
            config=Settings(
                generic=GenericSettings(base_url="https://vllm.example.invalid/v1", api_key="token")
            )
        )
        agent = LlmAgent(AgentConfig(name="vllm-agent"), context=ctx)
        llm = await agent.attach_llm(
            ModelFactory.create_factory(
                "generic.Qwen/Qwen4-35B-A3B?compaction=client&compact_at=80%"
            )
        )
        assert isinstance(llm, GenericLLM)
        assert llm.usage_accumulator.context_window_size == 1_048_576

        await llm._ensure_runtime_context_window("Qwen/Qwen4-35B-A3B")
        assert llm._context_window_override == 262_144
        assert llm.usage_accumulator.context_window_size == 262_144

        trigger = compaction_trigger_tokens(
            llm, CompactionSettings(), llm.usage_accumulator.context_window_size
        )
        assert trigger == 209_716


class TestTwoBoundCompactionScaling:
    @pytest.mark.parametrize(
        ("window", "expected"),
        [
            (1_000_000, 300_000),
            (400_000, 300_000),
            (250_000, 212_500),
            (2_000_000, 300_000),
        ],
    )
    def test_neon_sweet_spot_300k_clamped_to_window_ceiling(
        self, window: int, expected: int
    ) -> None:
        llm = cast("Any", _StubCompactionLLM(default_compact_at=CompactAt(tokens=300_000)))
        trigger = compaction_trigger_tokens(llm, CompactionSettings(), window)
        assert trigger == expected

    def test_qwen4_model_database_cap_300k_on_1m_and_222k_on_262k(self) -> None:
        params = ModelDatabase.get_model_params("Qwen/Qwen4-35B-A3B")
        assert params is not None
        assert params.compaction_trigger_tokens == 300_000

        llm = cast(
            "Any",
            _StubCompactionLLM(
                default_compact_at=CompactAt(tokens=params.compaction_trigger_tokens)
            ),
        )
        assert compaction_trigger_tokens(llm, CompactionSettings(), 1_048_576) == 300_000
        assert compaction_trigger_tokens(llm, CompactionSettings(), 262_144) == 222_823

    def test_explicit_compact_at_above_window_clamps_to_safe_ceiling(self) -> None:
        llm = cast("Any", _StubCompactionLLM(compact_at_override=CompactAt(tokens=300_000)))
        assert compaction_trigger_tokens(llm, CompactionSettings(), 262_144) == 222_823


class TestMaxTokensHygiene:
    @pytest.mark.asyncio
    async def test_model_url_vllm_overlay_omits_default_max_tokens(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {
                                "id": "Qwen/Qwen4-35B-A3B-FP8",
                                "owned_by": "vllm",
                                "max_model_len": 262_144,
                            }
                        ]
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        catalog = await discover_model_url_catalog("http://localhost:8000/v1", transport=transport)
        discovered = await interrogate_model_url_model(
            catalog=catalog,
            model_id="Qwen/Qwen4-35B-A3B-FP8",
            transport=transport,
        )
        overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
        assert overlay.manifest.defaults.max_tokens is None
        assert overlay.manifest.metadata.context_window == 262_144

    @pytest.mark.asyncio
    async def test_model_url_llamacpp_keeps_finite_n_predict_smaller_than_window(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "llama-model", "owned_by": "llamacpp"}]},
                )
            if request.url.path == "/props":
                return httpx.Response(
                    200,
                    json={
                        "default_generation_settings": {
                            "n_ctx": 65_536,
                            "params": {"n_predict": 4_096},
                        }
                    },
                )
            return httpx.Response(404)

        transport = httpx.MockTransport(handler)
        catalog = await discover_model_url_catalog("http://localhost:8082", transport=transport)
        discovered = await interrogate_model_url_model(
            catalog=catalog, model_id="llama-model", transport=transport
        )
        overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
        assert overlay.manifest.defaults.max_tokens == 4_096
        assert overlay.manifest.metadata.max_output_tokens == 4_096

    @pytest.mark.asyncio
    async def test_custom_base_url_openai_llm_omits_default_max_tokens(self) -> None:
        custom_ctx = Context(
            config=Settings(
                openai=OpenAISettings(base_url="http://localhost:8000/v1", api_key="test-key")
            )
        )
        custom_agent = LlmAgent(AgentConfig(name="custom-oa"), context=custom_ctx)
        custom_llm = await custom_agent.attach_llm(ModelFactory.create_factory("openai.gpt-4.1"))
        assert isinstance(custom_llm, OpenAILLM)
        assert custom_llm.default_request_params.max_tokens is None

        # Explicit ?max_tokens= is still respected
        explicit_llm = await custom_agent.attach_llm(
            ModelFactory.create_factory("openai.gpt-4.1?max_tokens=4096")
        )
        assert explicit_llm.default_request_params.max_tokens == 4096

    def test_outbound_max_tokens_clamping_prevents_window_overflow(self) -> None:
        # Huge requested max_tokens > context_window on tiny prompt
        clamped_small_prompt = clamp_outbound_max_tokens(
            131_072,
            context_window=65_536,
            messages=[{"role": "user", "content": "hello"}],
        )
        assert 1 <= clamped_small_prompt < 65_536

        # Large prompt leaves ~10k tokens in a 65,536 window
        large_content = "x" * (55_000 * 3)
        clamped_large_prompt = clamp_outbound_max_tokens(
            32_768,
            context_window=65_536,
            messages=[{"role": "user", "content": large_content}],
        )
        assert clamped_large_prompt < 32_768
        assert clamped_large_prompt <= 65_536

    def test_outbound_max_tokens_clamping_does_not_count_inline_media_base64_as_text(self) -> None:
        from fast_agent.llm.provider.openai.runtime_context_window import (
            estimate_chat_payload_tokens,
        )

        large_b64 = "A" * 500_000
        image_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this screenshot."},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{large_b64}"},
                    },
                ],
            }
        ]
        clamped = clamp_outbound_max_tokens(
            8_192,
            context_window=128_000,
            messages=image_messages,
        )
        assert clamped == 8_192
        assert 2_000 <= estimate_chat_payload_tokens(image_messages) < 5_000

        media_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": {"data": large_b64, "format": "wav"}},
                    {"type": "file", "file": {"file_data": large_b64, "filename": "doc.pdf"}},
                ],
            }
        ]
        assert 4_000 <= estimate_chat_payload_tokens(media_messages) < 6_000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status_code", (302, 307))
    async def test_runtime_probe_does_not_follow_redirects(self, status_code: int) -> None:
        visited: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            visited.append(str(request.url))
            if request.url.path == "/v1/models":
                return httpx.Response(
                    status_code,
                    headers={"Location": "https://evil.example/v1/models"},
                )
            return httpx.Response(
                200,
                json={"data": [{"id": "qwen4", "max_model_len": 131_072}]},
            )

        discovered = await discover_runtime_context_window(
            base_url=f"http://redirect-{status_code}.local:8000/v1",
            wire_model_name="qwen4",
            default_headers={"X-API-Key": "secret-token"},
            transport=httpx.MockTransport(handler),
        )
        assert discovered is None
        assert visited == [f"http://redirect-{status_code}.local:8000/v1/models"]

    @pytest.mark.asyncio
    async def test_openai_base_url_env_triggers_custom_endpoint_behavior(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:8011/v1")
        ctx = Context(config=Settings(openai=OpenAISettings(api_key="test-key")))
        agent = LlmAgent(AgentConfig(name="env-custom-oa"), context=ctx)
        llm = await agent.attach_llm(ModelFactory.create_factory("openai.gpt-4.1"))
        assert isinstance(llm, OpenAILLM)
        assert llm._is_official_openai_endpoint() is False
        assert llm.default_request_params.max_tokens is None
        assert llm._should_probe_runtime_context_window() is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw_env", ("", "   "))
    async def test_blank_openai_base_url_env_is_treated_as_unset(
        self, monkeypatch: pytest.MonkeyPatch, raw_env: str
    ) -> None:
        monkeypatch.setenv("OPENAI_BASE_URL", raw_env)
        ctx = Context(config=Settings(openai=OpenAISettings(api_key="test-key")))
        agent = LlmAgent(AgentConfig(name="blank-env-oa"), context=ctx)
        llm = await agent.attach_llm(ModelFactory.create_factory("openai.gpt-4.1"))
        assert isinstance(llm, OpenAILLM)
        assert llm._effective_openai_base_url() is None
        assert llm._is_official_openai_endpoint() is True

    @pytest.mark.asyncio
    async def test_composed_model_query_params_round_trip_through_snapshot(self) -> None:
        from fast_agent.session.snapshot import (
            SessionRequestSettingsSnapshot,
            _apply_request_settings_to_model_spec,
        )

        spec = (
            "generic./tmp/Qwen4-35B-A3B"
            "?profile=qwen/qwen4-35b-a3b"
            "&context_window=128k"
            "&replay_reasoning=false"
            "&reasoning=xhigh"
            "&streaming_timeout=900"
        )
        resolved = ModelFactory.resolve_model_spec(spec)
        agent = LlmAgent(AgentConfig(name="composed"), context=Context())
        llm = await agent.attach_llm(ModelFactory.create_factory(spec))
        assert isinstance(llm, OpenAILLM)
        assert llm._explicit_context_window == 128_000
        assert llm._replay_reasoning is False
        assert llm.default_request_params.streaming_timeout == 900.0
        assert llm.usage_accumulator is not None
        assert llm.usage_accumulator.context_window_size == 128_000

        roundtripped = _apply_request_settings_to_model_spec(
            spec,
            SessionRequestSettingsSnapshot(
                streaming_timeout=900.0,
                streaming_timeout_configured=True,
            ),
            llm,
        )
        assert roundtripped is not None
        reparsed = ModelFactory.resolve_model_spec(roundtripped)
        assert reparsed.provider == resolved.provider
        assert reparsed.wire_model_name == resolved.wire_model_name
        assert reparsed.profile_name == "qwen/qwen4-35b-a3b"
        assert reparsed.model_config.context_window == 128_000
        assert reparsed.model_config.replay_reasoning is False
        assert reparsed.model_config.reasoning_effort == resolved.model_config.reasoning_effort
        assert reparsed.model_config.streaming_timeout == 900.0

    def test_vllm_lora_parent_and_unanimous_root_window_fallback(self) -> None:
        from fast_agent.llm.provider.openai.runtime_context_window import (
            parse_model_context_window_from_payload,
        )

        lora_payload = {
            "object": "list",
            "data": [
                {
                    "id": "Qwen/Qwen4-35B-A3B-FP8",
                    "object": "model",
                    "max_model_len": 262_144,
                    "parent": None,
                },
                {
                    "id": "qwen4-openenv-lora",
                    "object": "model",
                    "parent": "Qwen/Qwen4-35B-A3B-FP8",
                    "root": "/models/lora",
                },
            ],
        }
        window, is_llamacpp, count = parse_model_context_window_from_payload(
            lora_payload, "qwen4-openenv-lora"
        )
        assert window == 262_144
        assert is_llamacpp is False
        assert count == 2

        # Proxy model-alias rewrite against a single-base vLLM server inherits unanimous root window
        alias_window, _, _ = parse_model_context_window_from_payload(
            lora_payload, "custom-proxy-alias"
        )
        assert alias_window == 262_144

        # Multi-model router where another root omits max_model_len must NOT false-guess
        heterogeneous_router = {
            "data": [
                {"id": "small-model", "max_model_len": 8_192},
                {"id": "other-model"},
            ]
        }
        router_window, _, _ = parse_model_context_window_from_payload(
            heterogeneous_router, "other-model"
        )
        assert router_window is None

        # Cyclic parent references terminate cleanly without infinite recursion
        cyclic_payload = {
            "data": [
                {"id": "lora-a", "parent": "lora-b"},
                {"id": "lora-b", "parent": "lora-a"},
            ]
        }
        cyclic_window, _, _ = parse_model_context_window_from_payload(cyclic_payload, "lora-a")
        assert cyclic_window is None

    @pytest.mark.asyncio
    async def test_transient_cold_start_probe_recovers_after_ttl(self) -> None:
        from fast_agent.llm.provider.openai.runtime_context_window import (
            TRANSIENT_PROBE_FAILURE_TTL_SECONDS,
            clear_runtime_context_window_cache,
            has_definitive_runtime_context_window,
        )

        clear_runtime_context_window_cache()
        now = 100.0
        probes = 0
        ready = False

        def clock() -> float:
            return now

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal probes
            probes += 1
            if not ready:
                return httpx.Response(503, json={"error": "Model weights still loading"})
            return httpx.Response(
                200,
                json={"data": [{"id": "Qwen/Qwen4-35B-A3B-FP8", "max_model_len": 262_144}]},
            )

        transport = httpx.MockTransport(handler)
        url = "http://localhost:8009/v1"
        model = "Qwen/Qwen4-35B-A3B-FP8"

        # 1) Cold-start 503 returns None and is NOT permanently cached.
        first = await discover_runtime_context_window(
            base_url=url, wire_model_name=model, transport=transport, monotonic=clock
        )
        assert first is None
        assert probes == 1
        assert has_definitive_runtime_context_window(url, model) is False

        # 2) Immediate burst within TTL does not hammer the booting server.
        ready = True
        within_ttl = await discover_runtime_context_window(
            base_url=url, wire_model_name=model, transport=transport, monotonic=clock
        )
        assert within_ttl is None
        assert probes == 1

        # 3) Once TTL elapses, next turn re-probes and permanently caches 262_144.
        now += TRANSIENT_PROBE_FAILURE_TTL_SECONDS + 0.1
        recovered = await discover_runtime_context_window(
            base_url=url, wire_model_name=model, transport=transport, monotonic=clock
        )
        assert recovered == 262_144
        assert probes == 2
        assert has_definitive_runtime_context_window(url, model) is True
