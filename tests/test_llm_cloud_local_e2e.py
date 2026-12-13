"""End-to-End Cloud & Local LLM Protocol Suite via Real Local HTTP Servers (Zero Mocked invoke_llm_*)."""
from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import keyring
import pytest
from aec_agents import (
    RequestBudget,
    StudioCrew,
    discover_ollama_models,
    load_llm_settings,
    probe_and_discover_models,
    save_llm_profile,
)
from aec_agents.llm_gateway import (
    _CAPABILITY_DOWNGRADE,
    LLMProfileConfig,
    SSRFBlockedError,
    get_profile_api_key,
    invoke_llm_json,
    invoke_llm_with_tools,
    profile_is_usable,
    validate_and_pin_url,
)
from aec_harness.schema_transpiler import transpile_tools_for_provider
from aec_mcp import build_aec_mcp_server, create_http_app, create_studio_runtime
from keyring.errors import PasswordDeleteError
from starlette.testclient import TestClient


@pytest.fixture(autouse=True)
def _isolate_os_keyring(monkeypatch: pytest.MonkeyPatch):
    """Prevent test dummy API keys from reading/polluting the real OS Credential Manager."""
    store: dict[tuple[str, str], str] = {}

    def _get(service: str, username: str) -> str | None:
        return store.get((service, username))

    def _set(service: str, username: str, password: str) -> None:
        store[(service, username)] = password

    def _delete(service: str, username: str) -> None:
        if (service, username) not in store:
            raise PasswordDeleteError(f"No entry for {service}/{username}")
        del store[(service, username)]

    monkeypatch.setattr(keyring, "get_password", _get)
    monkeypatch.setattr(keyring, "set_password", _set)
    monkeypatch.setattr(keyring, "delete_password", _delete)
    return store


class _ProtocolServer:
    """Thread-safe ephemeral 127.0.0.1 HTTP server recording full requests for real HTTP transport tests."""

    def __init__(self, handler_fn: Callable[[str, str, dict[str, str], dict[str, Any]], tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b""
                parsed_body: dict[str, Any] = {}
                if raw_body:
                    parsed_body = json.loads(raw_body.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                with parent._lock:
                    parent.requests.append(
                        {
                            "method": method,
                            "path": self.path,
                            "headers": hdrs,
                            "body": parsed_body,
                        }
                    )
                status, resp_obj, extra_hdrs = handler_fn(method, self.path, hdrs, parsed_body)
                payload = json.dumps(resp_obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                for ek, ev in extra_hdrs.items():
                    self.send_header(ek, ev)
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self._handle("GET")

            def do_POST(self) -> None:
                self._handle("POST")

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> Self:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3)


@pytest.mark.asyncio
async def test_gemini_openai_compat_url_and_multiturn_studiocrew(tmp_path: Path):
    """Gemini OpenAI-compat hits /v1beta/openai/models & /v1beta/openai/chat/completions (NEVER /v1/chat/completions) and executes multi-turn StudioCrew tools."""
    _CAPABILITY_DOWNGRADE.clear()
    turn_counter = {"n": 0}

    def _gemini_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "GET" and path == "/v1beta/openai/models":
            return 200, {"data": [{"id": "gemini-2.5-flash"}, {"id": "gemini-2.5-pro"}]}, {}
        if method == "POST" and path == "/v1beta/openai/chat/completions":
            assert "tools" in body and len(body["tools"]) >= 5
            msgs = body["messages"]
            turn_counter["n"] += 1
            if not any(m.get("role") == "tool" for m in msgs):
                return (
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "gem_tc_1",
                                            "type": "function",
                                            "function": {
                                                "name": "compose_program",
                                                "arguments": json.dumps(
                                                    {
                                                        "typology": "residential",
                                                        "bhk": 2,
                                                        "num_floors": 1,
                                                        "plot_width_m": 12,
                                                        "plot_depth_m": 10,
                                                    }
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    {},
                )
            if sum(1 for m in msgs if m.get("role") == "tool") == 1:
                return (
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "gem_tc_2",
                                            "type": "function",
                                            "function": {"name": "run_verifiers", "arguments": "{}"},
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                    {},
                )
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps({"summary": "2BHK residence composed and verified via Gemini."}),
                            }
                        }
                    ]
                },
                {},
            )
        return 404, {"error": f"Unexpected Gemini path {method} {path}"}, {}

    with _ProtocolServer(_gemini_handler) as srv:
        ws = tmp_path / "gemini_ws"
        rt = await create_studio_runtime(ws)
        try:
            save_llm_profile(
                ws,
                profile_id="gemini",
                provider="gemini",
                display_name="Gemini Test",
                base_url=f"http://127.0.0.1:{srv.port}/v1beta/openai",
                model_id="gemini-2.5-flash",
                api_key="AIzaTestGeminiKey123456789",
                allow_lan=True,
                allow_insecure_http_auth=True,
            )
            pr = await probe_and_discover_models(ws, "gemini")
            assert pr.ok is True and "gemini-2.5-flash" in pr.models

            # Verify schema transpiler strips unsupported keywords for Gemini tool parameters
            sample_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": "compose_program",
                        "description": "test",
                        "parameters": {
                            "$schema": "http://json-schema.org/draft-07/schema#",
                            "title": "ComposeArgs",
                            "type": "object",
                            "properties": {"bhk": {"type": "integer", "default": 2, "title": "BHK"}},
                        },
                    },
                }
            ]
            transpiled = transpile_tools_for_provider(sample_tools, "gemini", strict=False)
            params_str = json.dumps(transpiled)
            assert '"$schema"' not in params_str and '"default"' not in params_str and '"title"' not in params_str

            crew = StudioCrew(workspace_dir=ws, bus=rt.bus, monty=rt.monty)
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            out = await crew.run_cycle(
                branch_id=rt.branch_id,
                rev_sha256=bstate.head_rev_sha256,
                current_bim=rt.scene_dag.get_bim(bstate.head_rev_sha256),  # type: ignore[union-attr]
                site=rt.site,
                update_site_cb=lambda s: setattr(rt, "site", s),
                user_prompt="Design a 2BHK single-floor home on 12m x 10m plot",
                include_som_vision=False,
            )
            assert out.ok is True
            assert "llm_hybrid" in out.mode
            assert "Gemini" in out.reply
            paths = [r["path"] for r in srv.requests]
            assert "/v1beta/openai/models" in paths
            assert "/v1beta/openai/chat/completions" in paths
            assert not any("/v1/chat/completions" in p for p in paths)
            assert not any("/v1beta/openai/v1/" in p for p in paths)
            # Confirm real BIM mutation persisted via CommandBus
            new_state = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            assert new_state.head_rev_sha256 != bstate.head_rev_sha256
        finally:
            rt.geom_worker.close()
            rt.db.close()


@pytest.mark.asyncio
async def test_openai_openrouter_multiturn_tool_chaining(tmp_path: Path):
    """OpenRouter/OpenAI protocol chains compose_program -> add_window_to_space -> render_som_plan -> run_verifiers."""
    _CAPABILITY_DOWNGRADE.clear()

    def _or_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "POST" and path == "/api/v1/chat/completions":
            assert headers.get("http-referer") == "https://open-architect.local"
            assert headers.get("x-title") == "Open Architect"
            tool_msgs = [m for m in body["messages"] if m.get("role") == "tool"]
            step = len(tool_msgs)
            if step == 0:
                tc = ("call_1", "compose_program", {"typology": "residential", "bhk": 2, "num_floors": 1, "plot_width_m": 12, "plot_depth_m": 10})
            elif step == 1:
                tc = ("call_2", "add_window_to_space", {"space_id": "living", "width_mm": 1500, "height_mm": 1350})
            elif step == 2:
                tc = ("call_3", "render_som_plan", {"size_px": 768})
            elif step == 3:
                tc = ("call_4", "run_verifiers", {})
            else:
                return (
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": json.dumps({"summary": "4-step OpenRouter chain complete."})}}]},
                    {},
                )
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": tc[0],
                                        "type": "function",
                                        "function": {"name": tc[1], "arguments": json.dumps(tc[2])},
                                    }
                                ],
                            }
                        }
                    ]
                },
                {},
            )
        return 404, {"error": f"Unexpected OpenRouter path {path}"}, {}

    with _ProtocolServer(_or_handler) as srv:
        ws = tmp_path / "openrouter_ws"
        rt = await create_studio_runtime(ws)
        try:
            save_llm_profile(
                ws,
                profile_id="openrouter",
                provider="openrouter",
                display_name="OpenRouter Test",
                base_url=f"http://127.0.0.1:{srv.port}/api/v1",
                model_id="openai/gpt-4.1",
                api_key="sk-or-v1-testsecret001",
                allow_lan=True,
                allow_insecure_http_auth=True,
            )
            crew = StudioCrew(workspace_dir=ws, bus=rt.bus, monty=rt.monty)
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            out = await crew.run_cycle(
                branch_id=rt.branch_id,
                rev_sha256=bstate.head_rev_sha256,
                current_bim=rt.scene_dag.get_bim(bstate.head_rev_sha256),  # type: ignore[union-attr]
                site=rt.site,
                update_site_cb=lambda s: setattr(rt, "site", s),
                user_prompt="Create a 2BHK plan with living window and verify",
                include_som_vision=False,
                budget=RequestBudget(total_seconds=90.0, max_hops=6),
            )
            assert out.ok is True
            assert "OpenRouter" in out.reply
            post_reqs = [r for r in srv.requests if r["method"] == "POST"]
            assert len(post_reqs) == 5
            last_tools = [m.get("name") for m in post_reqs[-1]["body"]["messages"] if m.get("role") == "tool"]
            assert last_tools == ["compose_program", "add_window_to_space", "render_som_plan", "run_verifiers"]
        finally:
            rt.geom_worker.close()
            rt.db.close()


@pytest.mark.asyncio
async def test_anthropic_custom_base_429_retry_and_tool_use_loop(tmp_path: Path):
    """Anthropic uses custom base path + /v1/messages, retries transient 429, and runs tool_use -> tool_result."""
    _CAPABILITY_DOWNGRADE.clear()
    state = {"calls": 0}

    def _anth_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "POST" and path == "/custom-anth/v1/messages":
            assert headers.get("x-api-key") == "sk-ant-test-987654"
            assert headers.get("anthropic-version") == "2023-06-01"
            state["calls"] += 1
            if state["calls"] == 1:
                return 429, {"error": {"type": "rate_limit_error", "message": "slow down"}}, {"Retry-After": "0.02"}
            msgs = body["messages"]
            has_tool_result = any(
                isinstance(m.get("content"), list)
                and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in m["content"])
                for m in msgs
            )
            if not has_tool_result:
                assert "tools" in body and any(t.get("name") == "compose_program" for t in body["tools"])
                return (
                    200,
                    {
                        "id": "msg_1",
                        "stop_reason": "tool_use",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_01",
                                "name": "compose_program",
                                "input": {"typology": "cafe", "num_floors": 1, "plot_width_m": 12, "plot_depth_m": 10},
                            }
                        ],
                    },
                    {},
                )
            return (
                200,
                {
                    "id": "msg_2",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": json.dumps({"summary": "Cafe plan synthesized via Anthropic."})}],
                },
                {},
            )
        return 404, {"error": f"Unexpected Anthropic path {path}"}, {}

    with _ProtocolServer(_anth_handler) as srv:
        ws = tmp_path / "anth_ws"
        rt = await create_studio_runtime(ws)
        try:
            save_llm_profile(
                ws,
                profile_id="anthropic",
                provider="anthropic",
                display_name="Anthropic Proxy",
                base_url=f"http://127.0.0.1:{srv.port}/custom-anth",
                model_id="claude-sonnet-4",
                api_key="sk-ant-test-987654",
                allow_lan=True,
                allow_insecure_http_auth=True,
            )
            crew = StudioCrew(workspace_dir=ws, bus=rt.bus, monty=rt.monty)
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            out = await crew.run_cycle(
                branch_id=rt.branch_id,
                rev_sha256=bstate.head_rev_sha256,
                current_bim=rt.scene_dag.get_bim(bstate.head_rev_sha256),  # type: ignore[union-attr]
                site=rt.site,
                update_site_cb=lambda s: setattr(rt, "site", s),
                user_prompt="Design a specialty cafe on 12m x 10m plot",
                include_som_vision=False,
            )
            assert out.ok is True
            assert "anthropic_tools" in out.mode
            assert state["calls"] == 3  # 1x 429 retry + 2x tool loop turns
            last_bim = rt.scene_dag.get_bim((await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)).head_rev_sha256)  # type: ignore[union-attr]
            assert any(sp.room_type == "cafe" for sp in last_bim.spaces.values())
        finally:
            rt.geom_worker.close()
            rt.db.close()


@pytest.mark.asyncio
async def test_ollama_lan_usability_and_capability_downgrade_json_dispatch(tmp_path: Path):
    """Ollama /api/tags + LAN allow_lan keyless usability + HTTP 400 automatic json_tool_dispatch downgrade."""
    _CAPABILITY_DOWNGRADE.clear()

    def _local_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "GET" and path == "/api/tags":
            return (
                200,
                {
                    "models": [
                        {
                            "name": "qwen2.5:14b",
                            "size": 8_000_000_000,
                            "details": {"parameter_size": "14B", "quantization_level": "Q4_K_M", "families": ["qwen2"]},
                        }
                    ]
                },
                {},
            )
        if method == "GET" and path == "/v1/models":
            return 200, {"data": [{"id": "qwen2.5:14b"}]}, {}
        if method == "POST" and path == "/v1/chat/completions":
            if "tools" in body:
                return 400, {"error": {"message": "registry.ollama.ai/library/qwen2.5:14b does not support tools"}}, {}
            msgs = body["messages"]
            has_tool_res = any("Tool execution results:" in str(m.get("content", "")) for m in msgs)
            if not has_tool_res:
                return (
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps(
                                        {
                                            "tool_calls": [
                                                {
                                                    "name": "compose_program",
                                                    "arguments": {"typology": "office", "num_floors": 1, "plot_width_m": 14, "plot_depth_m": 12},
                                                }
                                            ],
                                            "final_summary": "",
                                        }
                                    ),
                                }
                            }
                        ]
                    },
                    {},
                )
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(
                                    {
                                        "tool_calls": [],
                                        "final_summary": "Office layout built via json_tool_dispatch fallback.",
                                    }
                                ),
                            }
                        }
                    ]
                },
                {},
            )
        return 404, {"error": f"Unexpected local path {path}"}, {}

    with _ProtocolServer(_local_handler) as srv:
        ws = tmp_path / "local_ws"
        ws.mkdir(parents=True, exist_ok=True)

        # 1. Keyless LAN allow_lan usability check
        lan_prof_disabled = LLMProfileConfig(
            profile_id="lan_vllm",
            provider="custom_openai",
            display_name="LAN vLLM",
            base_url="http://192.168.1.50:8000/v1",
            model_id="qwen2.5-coder",
            allow_lan=False,
        )
        assert profile_is_usable(lan_prof_disabled, ws) is False
        lan_prof_enabled = lan_prof_disabled.model_copy(update={"allow_lan": True})
        assert profile_is_usable(lan_prof_enabled, ws) is True

        # 2. Ollama /api/tags discovery (zero pull)
        ol_disc = await discover_ollama_models(f"http://127.0.0.1:{srv.port}/v1")
        assert ol_disc["online"] is True and ol_disc["pull_disabled"] is True
        assert any(m["model_id"] == "qwen2.5:14b" for m in ol_disc["models"])

        # 3. StudioCrew automatic capability downgrade on HTTP 400 -> json_tool_dispatch
        rt = await create_studio_runtime(ws)
        try:
            save_llm_profile(
                ws,
                profile_id="ollama_local",
                provider="ollama_local",
                display_name="Local Ollama",
                base_url=f"http://127.0.0.1:{srv.port}/v1",
                model_id="qwen2.5:14b",
                allow_lan=True,
                allow_insecure_http_auth=True,
            )
            crew = StudioCrew(workspace_dir=ws, bus=rt.bus, monty=rt.monty)
            bstate = await rt.db.get_branch_state("local", rt.project_id, rt.branch_id)
            out = await crew.run_cycle(
                branch_id=rt.branch_id,
                rev_sha256=bstate.head_rev_sha256,
                current_bim=rt.scene_dag.get_bim(bstate.head_rev_sha256),  # type: ignore[union-attr]
                site=rt.site,
                update_site_cb=lambda s: setattr(rt, "site", s),
                user_prompt="Design a small office on 14m x 12m plot",
                include_som_vision=False,
            )
            assert out.ok is True
            assert "json_tool_dispatch" in out.mode
            assert _CAPABILITY_DOWNGRADE.get(("ollama_local", "qwen2.5:14b")) == "json_tool_dispatch"

            # Subsequent call uses cached downgrade directly (never sends "tools" again)
            pre_count = len(srv.requests)
            res2 = await invoke_llm_with_tools(
                ws,
                role_id="spatial_architect",
                system_prompt="Architect",
                user_prompt="Verify",
                tools=[],
                tool_executor=lambda _n, _a: {"ok": True},
                profile_id="ollama_local",
                max_turns=1,
            )
            assert res2["mode"] == "json_tool_dispatch"
            new_posts = [r for r in srv.requests[pre_count:] if r["method"] == "POST"]
            assert new_posts and "tools" not in new_posts[0]["body"]
        finally:
            rt.geom_worker.close()
            rt.db.close()


@pytest.mark.asyncio
async def test_api_llm_probe_unsaved_overrides_ssrf_and_secret_redaction(tmp_path: Path):
    """POST /api/llm/probe supports unsaved draft overrides, enforces SSRF blocking, never persists draft keys, and redacts secrets."""

    def _probe_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "GET" and path == "/v1/models":
            auth = headers.get("authorization", "")
            if auth == "Bearer sk-unsaved-draft-key-555":
                return 200, {"data": [{"id": "gpt-4.1-mini"}]}, {}
            if auth == "Bearer sk-leak-check-777":
                return 500, {"error": "Auth failed for Bearer sk-leak-check-777"}, {}
            return 401, {"error": "Unauthorized"}, {}
        return 404, {}, {}

    with _ProtocolServer(_probe_handler) as srv:
        ws = tmp_path / "probe_ws"
        rt = await create_studio_runtime(ws)
        try:
            mcp = build_aec_mcp_server(rt)
            app = create_http_app(mcp, desktop_mode=True)
            with TestClient(app) as tc:
                # 1. Unsaved draft probe succeeds against local server without saving key to disk
                r_ok = tc.post(
                    "/api/llm/probe",
                    json={
                        "profile_id": "draft_openai",
                        "provider": "openai",
                        "base_url": f"http://127.0.0.1:{srv.port}/v1",
                        "api_key": "sk-unsaved-draft-key-555",
                        "allow_lan": True,
                        "allow_insecure_http_auth": True,
                    },
                )
                assert r_ok.status_code == 200
                j_ok = r_ok.json()
                assert j_ok["ok"] is True and "gpt-4.1-mini" in j_ok["models"]
                assert "sk-unsaved-draft-key-555" not in r_ok.text
                # Ensure unsaved draft was NOT persisted
                assert get_profile_api_key("draft_openai", workspace_dir=ws) == ""
                assert "draft_openai" not in load_llm_settings(ws).profiles

                # 2. SSRF rejection on cloud metadata IP with secret redaction
                r_ssrf = tc.post(
                    "/api/llm/probe",
                    json={
                        "profile_id": "openai",
                        "provider": "openai",
                        "base_url": "http://169.254.169.254/latest/meta-data",
                        "api_key": "sk-ssrf-secret-999",
                        "allow_lan": True,
                        "allow_insecure_http_auth": True,
                    },
                )
                assert r_ssrf.status_code == 200
                j_ssrf = r_ssrf.json()
                assert j_ssrf["ok"] is False
                assert "sk-ssrf-secret-999" not in r_ssrf.text
                assert j_ssrf["error"]

                # 3. Secret redaction if upstream error contains token
                r_err = tc.post(
                    "/api/llm/probe",
                    json={
                        "profile_id": "openai",
                        "provider": "openai",
                        "base_url": f"http://127.0.0.1:{srv.port}/v1",
                        "api_key": "sk-leak-check-777",
                        "allow_lan": True,
                        "allow_insecure_http_auth": True,
                    },
                )
                assert r_err.status_code == 200
                j_err = r_err.json()
                assert j_err["ok"] is False
                assert "sk-leak-check-777" not in r_err.text
        finally:
            rt.geom_worker.close()
            rt.db.close()


def test_validate_and_pin_url_lan_insecure_http_auth_policy():
    """LAN HTTP with credentials succeeds only when allow_insecure_http_auth=True and raises SSRFBlockedError when False."""
    ep = validate_and_pin_url(
        "http://192.168.1.50:8000/v1",
        allow_lan=True,
        has_secret=True,
        allow_insecure_http_auth=True,
        skip_dns=True,
    )
    assert ep.original_url == "http://192.168.1.50:8000/v1"
    assert ep.pinned_base_url == "http://192.168.1.50:8000/v1"
    assert ep.is_loopback is False
    assert ep.resolved_ips == ("192.168.1.50",)

    with pytest.raises(SSRFBlockedError, match="HTTPS"):
        validate_and_pin_url(
            "http://192.168.1.50:8000/v1",
            allow_lan=True,
            has_secret=True,
            allow_insecure_http_auth=False,
            skip_dns=True,
        )


@pytest.mark.asyncio
async def test_nvidia_nim_vision_detection_thinking_strip_retry_and_reasoning_fallback(tmp_path: Path):
    """NIM -vl/-omni vision discovery, chat_template_kwargs strip-retry on HTTP 400, and reasoning_content fallback."""
    _CAPABILITY_DOWNGRADE.clear()
    seen_posts: list[dict[str, Any]] = []

    def _nim_handler(method: str, path: str, headers: dict[str, str], body: dict[str, Any]):
        if method == "GET" and path == "/v1/models":
            assert headers.get("authorization") == "Bearer nvapi-test-secret-001"
            return (
                200,
                {
                    "data": [
                        {"id": "nvidia/nemotron-3.5-super-vl-120b-a12b"},
                        {"id": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"},
                        {"id": "nvidia/nemotron-3-ultra-550b-a55b"},
                    ]
                },
                {},
            )
        if method == "POST" and path == "/v1/chat/completions":
            seen_posts.append(body)
            if len(seen_posts) == 1:
                assert body.get("chat_template_kwargs") == {"enable_thinking": False}
                return 400, {"error": {"message": "chat_template_kwargs unsupported"}}, {}
            assert "chat_template_kwargs" not in body
            return (
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "reasoning_content": json.dumps({"ok": True, "note": "from_reasoning_content"}),
                            }
                        }
                    ]
                },
                {},
            )
        return 404, {"error": f"Unexpected NIM path {method} {path}"}, {}

    with _ProtocolServer(_nim_handler) as srv:
        ws = tmp_path / "nim_ws"
        ws.mkdir(parents=True, exist_ok=True)
        save_llm_profile(
            ws,
            profile_id="nvidia_nim",
            provider="nvidia_nim",
            display_name="NVIDIA NIM",
            base_url=f"http://127.0.0.1:{srv.port}/v1",
            model_id="nvidia/nemotron-3-ultra-550b-a55b",
            vision_model_id="nvidia/nemotron-3.5-super-vl-120b-a12b",
            api_key="nvapi-test-secret-001",
            allow_lan=True,
            allow_insecure_http_auth=True,
        )
        pr = await probe_and_discover_models(ws, "nvidia_nim")
        assert pr.ok is True
        caps = {d["model_id"]: d["supports_vision"] for d in pr.model_details}
        assert caps["nvidia/nemotron-3.5-super-vl-120b-a12b"] is True
        assert caps["nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"] is True
        assert caps["nvidia/nemotron-3-ultra-550b-a55b"] is False

        out = await invoke_llm_json(
            ws,
            system_prompt="Return strict JSON.",
            user_prompt='Reply with {"ok": true, "note": "from_reasoning_content"}',
            profile_id="nvidia_nim",
            response_schema={
                "type": "object",
                "properties": {"ok": {"type": "boolean"}, "note": {"type": "string"}},
                "required": ["ok", "note"],
            },
        )
        assert out == {"ok": True, "note": "from_reasoning_content"}
        assert len(seen_posts) == 2
