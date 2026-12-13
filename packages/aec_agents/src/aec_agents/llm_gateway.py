"""Universal Hybrid LLM Gateway: NVIDIA NIM, OpenRouter, OpenAI, Gemini, Anthropic & Local Ollama.

Provides:
- SecretRedactingFilter attached to root/uvicorn/httpx loggers
- OS Keyring ('agentic-aec-studio' with transparent legacy 'automate-architect' fallback) + Win32 DPAPI encrypted blob fallback
- DNS-pinned SSRF guard (PinnedEndpoint) preventing DNS rebinding & metadata SSRF
- Local Ollama installed-model discovery (/api/tags + /v1/models) — STRICTLY ZERO /api/pull
- Multi-profile (llm_profiles.json + profiles.json) & 7-role AgentRoutingConfig
- Per-provider schema transpilation via aec_harness.schema_transpiler & capability downgrade cache
"""
from __future__ import annotations

import asyncio
import base64
import ctypes
import inspect
import ipaddress
import json
import logging
import os
import re
import socket
import sys
import time
import weakref
from collections.abc import Awaitable, Callable
from contextlib import suppress
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
import keyring
from aec_harness.schema_transpiler import (
    transpile_schema_for_provider,
    transpile_tools_for_provider,
)
from pydantic import BaseModel, Field

KEYRING_SERVICE = "agentic-aec-studio"
LEGACY_KEYRING_SERVICES: tuple[str, ...] = ("automate-architect", "automate_architect")

DEFAULT_MAX_TOKENS = 4096

ProviderPresetKind = Literal[
    "nvidia_nim",
    "openrouter",
    "openai",
    "gemini",
    "anthropic",
    "ollama_local",
    "custom_openai",
]

AgentRoleId = Literal[
    "brief_strategist",
    "spatial_architect",
    "code_critic",
    "exterior_designer",
    "interior_designer",
    "vision_analyst",
    "value_engineer",
]

AGENT_ROLE_IDS: tuple[AgentRoleId, ...] = (
    "brief_strategist",
    "spatial_architect",
    "code_critic",
    "exterior_designer",
    "interior_designer",
    "vision_analyst",
    "value_engineer",
)

PROVIDER_DEFAULTS: dict[ProviderPresetKind, dict[str, str]] = {
    "nvidia_nim": {
        "name": "NVIDIA NIM API",
        "base_url": "https://integrate.api.nvidia.com/v1",
    },
    "openrouter": {
        "name": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
    },
    "openai": {
        "name": "OpenAI",
        "base_url": "https://api.openai.com/v1",
    },
    "gemini": {
        "name": "Google Gemini (OpenAI Compat)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    },
    "anthropic": {
        "name": "Anthropic Claude",
        "base_url": "https://api.anthropic.com/v1",
    },
    "ollama_local": {
        "name": "Local Ollama",
        "base_url": "http://127.0.0.1:11434/v1",
    },
    "custom_openai": {
        "name": "Custom OpenAI-Compatible",
        "base_url": "http://127.0.0.1:8000/v1",
    },
}

ENV_KEY_MAP: dict[str, str] = {
    "nvidia_nim": "NVIDIA_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "ollama_local": "OLLAMA_BASE_URL",
    "ollama": "OLLAMA_BASE_URL",
    "groq": "GROQ_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
}

_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_ULA_NET = ipaddress.ip_network("fc00::/7")
_METADATA_HOSTS = frozenset({"metadata.google.internal", "metadata", "instance-data", "metadata.azure.com"})
_VISION_MODEL_RE = re.compile(
    r"(gemini-|gpt-4o|gpt-4\.1|gpt-4-turbo|gpt-5|o1|o3|o4-mini|claude-3|claude-4|"
    r"qwen.*vl|(?:-vl\b|-vl-|vl-)|omni|cosmos-reason|"
    r"llava|minicpm-v|pixtral|vision|internvl|moondream|gemma-3|gemma3|mistral-small-3|llama-3\.2-.*vision)",
    re.IGNORECASE,
)
_NON_CHAT_MODEL_RE = re.compile(
    r"(embed|rerank|pii|detector|safety|guard|nvclip|starcoder|riva-translate)",
    re.IGNORECASE,
)
_FLAGSHIP_CHAT_RE = re.compile(
    r"(nemotron-3-ultra|nemotron-3\.5-lightning|llama-3\.3|gpt-4o|gpt-4\.1|claude-(?:sonnet-4|3\.5)|gemini-2\.5)",
    re.IGNORECASE,
)
_CHAT_PRIORITY_RE = re.compile(
    r"(nemotron-3|instruct|chat|llama-3|gpt-|claude|gemini|qwen|mistral|deepseek|gemma|kimi|glm)",
    re.IGNORECASE,
)


def _model_discovery_sort_key(model_id: str) -> tuple[int, str]:
    """Rank flagship reliable chat/instruct models ahead of general chat and non-chat endpoints."""
    if _NON_CHAT_MODEL_RE.search(model_id):
        tier = 3
    elif _FLAGSHIP_CHAT_RE.search(model_id):
        tier = 0
    elif _CHAT_PRIORITY_RE.search(model_id):
        tier = 1
    else:
        tier = 2
    return (tier, model_id.lower())

# ---------------------------------------------------------------------------
# Secret Redacting Log Filter
# ---------------------------------------------------------------------------

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]{6,}", re.IGNORECASE),
    re.compile(r"\bnvapi-[A-Za-z0-9._\-]{8,}"),
    re.compile(r"\bsk-[A-Za-z0-9._\-]{8,}"),
    re.compile(r"\bAIza[A-Za-z0-9._\-]{10,}"),
    re.compile(r"([?&](?:key|api_key|token)=)[^&\s\"']+", re.IGNORECASE),
    re.compile(
        r"((?:x-architect-token|x-(?:goog-)?api-key|authorization)[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]+",
        re.IGNORECASE,
    ),
)


def redact_secrets(text: str) -> str:
    out = str(text or "")
    for pat in _SECRET_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(r"\1[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that masks API keys, bearer tokens, and IPC tokens across loggers."""

    def filter(self, record: logging.LogRecord) -> bool:
        with suppress(Exception):
            msg = record.getMessage()
            clean = redact_secrets(msg)
            if clean != msg:
                record.msg = clean
                record.args = ()
        return True


def install_secret_redacting_filter() -> None:
    """Attach SecretRedactingFilter idempotently to root, uvicorn, httpx, and studio loggers."""
    target_names = (
        "",
        "uvicorn",
        "uvicorn.error",
        "uvicorn.access",
        "httpx",
        "httpcore",
        "aec_agents",
        "aec_mcp",
    )
    for lname in target_names:
        lg = logging.getLogger(lname) if lname else logging.getLogger()
        if not any(isinstance(f, SecretRedactingFilter) for f in lg.filters):
            lg.addFilter(SecretRedactingFilter())
        for h in lg.handlers:
            if not any(isinstance(f, SecretRedactingFilter) for f in h.filters):
                h.addFilter(SecretRedactingFilter())


install_secret_redacting_filter()
logger = logging.getLogger("aec_agents.llm_gateway")

# ---------------------------------------------------------------------------
# Win32 DPAPI Encrypted Blob Fallback + OS Keyring + Legacy Migration
# ---------------------------------------------------------------------------

if sys.platform == "win32":

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    _crypt32 = ctypes.windll.crypt32
    _kernel32 = ctypes.windll.kernel32

    def _dpapi_protect(plaintext: str) -> str | None:
        raw = plaintext.encode("utf-8")
        if not raw:
            return ""
        buf = ctypes.create_string_buffer(raw, len(raw))
        in_blob = _DATA_BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = _DATA_BLOB()
        # CRYPTPROTECT_UI_FORBIDDEN (0x01)
        if not _crypt32.CryptProtectData(
            ctypes.byref(in_blob), "AgenticAECStudio", None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return None
        try:
            enc = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return "dpapi:" + base64.b64encode(enc).decode("ascii")
        finally:
            _kernel32.LocalFree(out_blob.pbData)

    def _dpapi_unprotect(stored: str) -> str | None:
        if not stored.startswith("dpapi:"):
            return stored
        enc = base64.b64decode(stored[6:])
        if not enc:
            return ""
        buf = ctypes.create_string_buffer(enc, len(enc))
        in_blob = _DATA_BLOB(len(enc), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
        out_blob = _DATA_BLOB()
        if not _crypt32.CryptUnprotectData(
            ctypes.byref(in_blob), None, None, None, None, 0x01, ctypes.byref(out_blob)
        ):
            return None
        try:
            dec = ctypes.string_at(out_blob.pbData, out_blob.cbData)
            return dec.decode("utf-8")
        finally:
            _kernel32.LocalFree(out_blob.pbData)
else:

    def _dpapi_protect(plaintext: str) -> str | None:
        return None

    def _dpapi_unprotect(stored: str) -> str | None:
        return stored


def _default_secrets_dir() -> Path:
    env_dir = os.environ.get("AEC_STUDIO_WORKSPACE")
    if env_dir:
        return Path(env_dir)
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "AgenticAECStudio"
    return Path.home() / ".agentic_aec_studio"


def _fallback_secrets_path(workspace_dir: Path | None = None) -> Path:
    base = workspace_dir if workspace_dir is not None else _default_secrets_dir()
    return base / ".provider_secrets.json"


def _read_fallback_secrets(workspace_dir: Path | None = None) -> dict[str, str]:
    p = _fallback_secrets_path(workspace_dir)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _write_fallback_secrets(data: dict[str, str], workspace_dir: Path | None = None) -> None:
    p = _fallback_secrets_path(workspace_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_suffix(".tmp")
    encoded = json.dumps(data, indent=2).encode("utf-8")
    if os.name == "posix":
        fd = os.open(tmp_p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, encoded)
        finally:
            os.close(fd)
        os.replace(tmp_p, p)
        os.chmod(p, 0o600)
    else:
        tmp_p.write_bytes(encoded)
        os.replace(tmp_p, p)


def _profile_id_aliases(profile_id: str) -> tuple[str, ...]:
    pid = profile_id.strip().lower()
    if pid in ("ollama_local", "ollama"):
        return ("ollama_local", "ollama")
    return (pid,)


def set_profile_api_key(
    profile_id: str,
    api_key: str,
    workspace_dir: Path | None = None,
) -> str:
    """Persist API key in OS Keyring with Win32 DPAPI encrypted blob fallback."""
    clean = api_key.strip()
    pid = profile_id.strip().lower()
    try:
        keyring.set_password(KEYRING_SERVICE, pid, clean)
        verify = keyring.get_password(KEYRING_SERVICE, pid)
        if verify and verify.strip() == clean:
            return "keyring"
    except Exception as exc:  # noqa: BLE001
        logger.info("Keyring unavailable for %s (%s); using DPAPI encrypted fallback.", pid, type(exc).__name__)

    secrets = _read_fallback_secrets(workspace_dir)
    protected = _dpapi_protect(clean)
    if protected is not None:
        secrets[pid] = protected
        _write_fallback_secrets(secrets, workspace_dir)
        return "dpapi"
    # POSIX / non-DPAPI fallback: store in 0600 file or env
    if os.name == "posix":
        secrets[pid] = clean
        _write_fallback_secrets(secrets, workspace_dir)
        return "keyfile_0600"
    os.environ[f"AEC_API_KEY_{pid.upper()}"] = clean
    return "env"


def get_profile_api_key(
    profile_id: str,
    workspace_dir: Path | None = None,
) -> str:
    """Read API key from OS Keyring ('agentic-aec-studio'), legacy 'automate-architect', DPAPI blob, or env."""
    aliases = _profile_id_aliases(profile_id)
    # 1. Primary OS keyring entries
    for alias in aliases:
        for svc in (KEYRING_SERVICE, f"{KEYRING_SERVICE}:{alias}"):
            with suppress(Exception):
                val = keyring.get_password(svc, alias)
                if val and val.strip():
                    return val.strip()

    # 2. Legacy automate-architect keyring entries (transparent read fallback)
    for alias in aliases:
        for leg in LEGACY_KEYRING_SERVICES:
            for svc in (leg, f"{leg}:{alias}"):
                with suppress(Exception):
                    val = keyring.get_password(svc, alias)
                    if val and val.strip():
                        return val.strip()

    # 3. Win32 DPAPI / 0600 encrypted fallback blob
    fb = _read_fallback_secrets(workspace_dir)
    for alias in aliases:
        raw_fb = fb.get(alias)
        if raw_fb:
            dec = _dpapi_unprotect(raw_fb.strip())
            if dec and dec.strip():
                return dec.strip()

    # 4. Explicit env overrides
    for alias in aliases:
        env_aec = os.environ.get(f"AEC_API_KEY_{alias.upper()}", "").strip()
        if env_aec:
            return env_aec
        env_std = ENV_KEY_MAP.get(alias)
        if env_std:
            val_std = os.environ.get(env_std, "").strip()
            if val_std:
                return val_std
    return ""


def delete_profile_api_key(profile_id: str, workspace_dir: Path | None = None) -> None:
    aliases = _profile_id_aliases(profile_id)
    for alias in aliases:
        for svc in (KEYRING_SERVICE, f"{KEYRING_SERVICE}:{alias}"):
            with suppress(Exception):
                keyring.delete_password(svc, alias)
        os.environ.pop(f"AEC_API_KEY_{alias.upper()}", None)
    fb = _read_fallback_secrets(workspace_dir)
    changed = False
    for alias in aliases:
        if alias in fb:
            fb.pop(alias, None)
            changed = True
    if changed:
        _write_fallback_secrets(fb, workspace_dir)


# ---------------------------------------------------------------------------
# DNS-Pinned SSRF Protection
# ---------------------------------------------------------------------------


class SSRFBlockedError(ValueError):
    """Raised when an LLM endpoint fails URL/IP SSRF or plaintext-auth security policy."""


@dataclass(frozen=True)
class PinnedEndpoint:
    original_url: str
    pinned_base_url: str
    host_header: str
    sni_hostname: str
    scheme: str
    base_path: str
    is_loopback: bool
    resolved_ips: tuple[str, ...] = ()


_CUSTOM_TEST_TRANSPORT: httpx.AsyncBaseTransport | None = None
_CAPABILITY_DOWNGRADE: dict[tuple[str, str], str] = {}
_ENDPOINT_SEMAPHORES: dict[tuple[int, str], asyncio.Semaphore] = {}
_ENDPOINT_SEMAPHORE_LOOPS: dict[int, weakref.ref[asyncio.AbstractEventLoop]] = {}


def set_custom_test_transport(transport: httpx.AsyncBaseTransport | None) -> None:
    """Attach/clear a custom AsyncBaseTransport for offline unit tests."""
    global _CUSTOM_TEST_TRANSPORT
    _CUSTOM_TEST_TRANSPORT = transport


def _unwrap_ip(ip_obj: ipaddress._BaseAddress) -> ipaddress._BaseAddress:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped:
        return ip_obj.ipv4_mapped
    return ip_obj


def _is_forbidden_ip(raw_ip: ipaddress._BaseAddress, *, allow_lan: bool) -> str | None:
    ip = _unwrap_ip(raw_ip)
    if ip.is_unspecified:
        return f"SSRF blocked unspecified address ({ip})"
    if ip.is_multicast:
        return f"SSRF blocked multicast address ({ip})"
    if ip.is_link_local or ip in _CGNAT_NET or ip in _ULA_NET or ip.is_reserved:
        return f"SSRF blocked private/link-local/internal IP {ip}"
    if ip.is_loopback:
        return None
    if ip.is_private and not allow_lan:
        return f"SSRF blocked private/internal IP {ip} (enable allow_lan to permit LAN)"
    return None


def _is_loopback_hostname(host: str) -> bool:
    h = host.lower().strip("[]")
    if h in {"localhost", "ip6-localhost", "127.0.0.1", "::1"}:
        return True
    try:
        ip = _unwrap_ip(ipaddress.ip_address(h))
        return ip.is_loopback
    except ValueError:
        return False


def validate_and_pin_url(
    base_url: str,
    *,
    allow_lan: bool = False,
    has_secret: bool = False,
    allow_insecure_http_auth: bool = False,
    skip_dns: bool = False,
    allow_offline_dns_error: bool = False,
) -> PinnedEndpoint:
    """Validate URL against SSRF/metadata/HTTPS policy and pin resolved IP to block DNS rebinding."""
    raw = str(base_url or "").strip()
    if not raw:
        raise SSRFBlockedError("Invalid LLM base URL: empty")
    parsed = urlsplit(raw)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise SSRFBlockedError(f"Invalid LLM base URL scheme '{scheme}': {base_url}")
    if parsed.username or parsed.password:
        raise SSRFBlockedError("SSRF blocked embedded URL credentials")
    if parsed.query or parsed.fragment:
        raise SSRFBlockedError("LLM base URL must not contain query or fragment")

    host = (parsed.hostname or "").strip()
    if not host:
        raise SSRFBlockedError(f"Invalid LLM base URL: {base_url}")
    if host.lower() in _METADATA_HOSTS:
        raise SSRFBlockedError(f"SSRF blocked metadata hostname: {host}")

    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as exc:
        raise SSRFBlockedError(f"Invalid port in URL: {base_url}") from exc
    if port < 1 or port > 65535:
        raise SSRFBlockedError(f"Invalid port range in URL: {base_url}")

    resolved_ips: list[ipaddress._BaseAddress] = []
    ip_lit: ipaddress._BaseAddress | None = None
    try:
        ip_lit = _unwrap_ip(ipaddress.ip_address(host.strip("[]")))
    except ValueError:
        ip_lit = None

    if ip_lit is not None:
        err = _is_forbidden_ip(ip_lit, allow_lan=allow_lan)
        if err:
            raise SSRFBlockedError(err)
        resolved_ips.append(ip_lit)
    elif not skip_dns and _CUSTOM_TEST_TRANSPORT is None:
        try:
            infos = socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP)
        except socket.gaierror as exc:
            if not allow_offline_dns_error:
                raise SSRFBlockedError(f"DNS lookup failed for host '{host}': {exc}") from exc
            infos = []
        for info in infos:
            ip_str = str(info[4][0]).split("%", 1)[0]
            ip_obj = _unwrap_ip(ipaddress.ip_address(ip_str))
            err = _is_forbidden_ip(ip_obj, allow_lan=allow_lan)
            if err:
                raise SSRFBlockedError(f"{err} for {host}")
            resolved_ips.append(ip_obj)

    loopback_only = (
        _is_loopback_hostname(host)
        if not resolved_ips
        else all(_unwrap_ip(ip).is_loopback for ip in resolved_ips)
    )

    if scheme != "https" and not loopback_only:
        if not allow_lan:
            raise SSRFBlockedError(f"External LLM endpoint must use HTTPS: {base_url}")
        if has_secret and not allow_insecure_http_auth:
            raise SSRFBlockedError(f"External LLM endpoint must use HTTPS when credentials are sent: {base_url}")

    clean_path = parsed.path.rstrip("/")
    orig_netloc = f"{host}:{port}" if parsed.port else host
    if ":" in host and not host.startswith("["):
        orig_netloc = f"[{host}]:{port}" if parsed.port else f"[{host}]"
    orig_url = urlunsplit((scheme, orig_netloc, clean_path, "", ""))

    if _CUSTOM_TEST_TRANSPORT is not None or not resolved_ips:
        pinned_base = orig_url
    else:
        chosen_ip = next((ip for ip in resolved_ips if isinstance(ip, ipaddress.IPv4Address)), resolved_ips[0])
        ip_host = f"[{chosen_ip}]" if isinstance(chosen_ip, ipaddress.IPv6Address) else str(chosen_ip)
        default_port = 443 if scheme == "https" else 80
        pin_netloc = ip_host if port == default_port else f"{ip_host}:{port}"
        pinned_base = urlunsplit((scheme, pin_netloc, clean_path, "", ""))

    return PinnedEndpoint(
        original_url=orig_url,
        pinned_base_url=pinned_base,
        host_header=orig_netloc,
        sni_hostname=host,
        scheme=scheme,
        base_path=clean_path,
        is_loopback=loopback_only,
        resolved_ips=tuple(str(ip) for ip in resolved_ips),
    )


def validate_endpoint_url(url: str) -> tuple[str, bool]:
    """Validate URL and enforce HTTPS + public IP pinning for non-loopback endpoints (allows offline DNS save)."""
    ep = validate_and_pin_url(
        url,
        allow_lan=False,
        has_secret=True,
        allow_insecure_http_auth=False,
        allow_offline_dns_error=True,
    )
    return ep.original_url, ep.is_loopback


_KNOWN_API_ROOT_SUFFIXES: tuple[str, ...] = (
    "/v1beta/openai",
    "/api/paas/v4",
    "/api/v1",
    "/openai",
    "/v1beta",
    "/v2",
    "/v1",
)


def _resolve_endpoint_relpath(base_path: str, endpoint_suffix: str) -> str:
    """Resolve endpoint relpath without prepending /v1 onto already-versioned base paths."""
    clean_base = str(base_path or "").rstrip("/")
    clean_suffix = str(endpoint_suffix or "").lstrip("/")
    if any(clean_base.endswith(sfx) for sfx in _KNOWN_API_ROOT_SUFFIXES):
        return f"/{clean_suffix}"
    return f"/v1/{clean_suffix}"


resolve_endpoint_relpath = _resolve_endpoint_relpath


def _get_endpoint_semaphore(base_url: str, is_local: bool) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    loop_id = id(loop)
    stale_loop_ids = [
        lid
        for lid, lref in _ENDPOINT_SEMAPHORE_LOOPS.items()
        if (lp := lref()) is None or lp.is_closed() or (lid == loop_id and lp is not loop)
    ]
    if stale_loop_ids:
        stale_set = set(stale_loop_ids)
        for k in [k for k in _ENDPOINT_SEMAPHORES if k[0] in stale_set]:
            del _ENDPOINT_SEMAPHORES[k]
        for lid in stale_loop_ids:
            _ENDPOINT_SEMAPHORE_LOOPS.pop(lid, None)

    if loop_id not in _ENDPOINT_SEMAPHORE_LOOPS:
        _ENDPOINT_SEMAPHORE_LOOPS[loop_id] = weakref.ref(loop)

    netloc = (urlsplit(base_url).netloc or base_url).lower()
    key = (loop_id, netloc)
    sem = _ENDPOINT_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(1 if is_local else 4)
        _ENDPOINT_SEMAPHORES[key] = sem
    return sem


async def _pinned_request(
    endpoint: PinnedEndpoint,
    method: str,
    rel_path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    timeout_s: float = 45.0,
) -> httpx.Response:
    url = f"{endpoint.pinned_base_url}{rel_path}"
    req_headers = dict(headers or {})
    if endpoint.pinned_base_url != endpoint.original_url:
        req_headers.setdefault("Host", endpoint.host_header)
    extensions: dict[str, Any] = {}
    if endpoint.scheme == "https" and endpoint.pinned_base_url != endpoint.original_url:
        extensions["sni_hostname"] = endpoint.sni_hostname

    client_kwargs: dict[str, Any] = {
        "follow_redirects": False,
        "timeout": httpx.Timeout(timeout_s, connect=min(8.0, timeout_s)),
        "trust_env": (not endpoint.is_loopback) and (_CUSTOM_TEST_TRANSPORT is None),
    }
    if _CUSTOM_TEST_TRANSPORT is not None:
        client_kwargs["transport"] = _CUSTOM_TEST_TRANSPORT

    async with httpx.AsyncClient(**client_kwargs) as client:
        return await client.request(
            method,
            url,
            headers=req_headers,
            json=json_body,
            extensions=extensions or None,
        )


async def _pinned_request_with_retry(
    endpoint: PinnedEndpoint,
    method: str,
    rel_path: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: Any = None,
    timeout_s: float = 45.0,
    max_attempts: int = 3,
) -> httpx.Response:
    last_resp: httpx.Response | None = None
    for attempt in range(max(1, max_attempts)):
        resp = await _pinned_request(
            endpoint,
            method,
            rel_path,
            headers=headers,
            json_body=json_body,
            timeout_s=timeout_s,
        )
        last_resp = resp
        if resp.status_code not in (429, 500, 502, 503, 504) or attempt == max_attempts - 1:
            return resp
        retry_after = 0.0
        with suppress(Exception):
            retry_after = float(resp.headers.get("Retry-After", "0") or 0)
        delay = min(2.0, max(retry_after, 0.25 * (2**attempt)))
        await asyncio.sleep(delay)
    assert last_resp is not None
    return last_resp


# ---------------------------------------------------------------------------
# Profiles & 7-Role Agent Routing Store
# ---------------------------------------------------------------------------


class LLMProfileConfig(BaseModel):
    profile_id: str
    provider: ProviderPresetKind
    display_name: str
    base_url: str
    model_id: str = ""
    vision_model_id: str = ""
    enabled: bool = True
    has_api_key: bool = False
    allow_lan: bool = False
    allow_insecure_http_auth: bool = False


class LLMSettingsStore(BaseModel):
    active_profile_id: str = "nvidia_nim"
    profiles: dict[str, LLMProfileConfig] = Field(default_factory=dict)


class AgentRouteTarget(BaseModel):
    profile_id: str = ""
    model_name: str = ""


class AgentRoutingConfig(BaseModel):
    global_default: AgentRouteTarget = Field(default_factory=AgentRouteTarget)
    role_routes: dict[str, AgentRouteTarget] = Field(default_factory=dict)


def _profile_file(workspace_dir: Path) -> Path:
    return workspace_dir / "llm_profiles.json"


def _alt_profile_file(workspace_dir: Path) -> Path:
    return workspace_dir / "profiles.json"


def _routing_file(workspace_dir: Path) -> Path:
    return workspace_dir / "routing.json"


def _alt_routing_file(workspace_dir: Path) -> Path:
    return workspace_dir / "agent_routing.json"


def _default_profiles_store() -> LLMSettingsStore:
    return LLMSettingsStore(
        active_profile_id="nvidia_nim",
        profiles={
            pid: LLMProfileConfig(
                profile_id=pid,
                provider=pid,  # type: ignore[arg-type]
                display_name=meta["name"],
                base_url=meta["base_url"],
            )
            for pid, meta in PROVIDER_DEFAULTS.items()
        },
    )


def load_llm_settings(workspace_dir: Path) -> LLMSettingsStore:
    pf = _profile_file(workspace_dir)
    alt = _alt_profile_file(workspace_dir)
    src = pf if pf.exists() else (alt if alt.exists() else None)
    if src is not None:
        raw_text = src.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text)
        if isinstance(raw_obj, dict) and isinstance(raw_obj.get("profiles"), list):
            # Support automate_architect list-based profiles.json format
            profs: dict[str, LLMProfileConfig] = _default_profiles_store().profiles
            for item in raw_obj["profiles"]:
                if not isinstance(item, dict):
                    continue
                pid = str(item.get("profile_id") or "")
                if not pid:
                    continue
                kind = str(item.get("kind") or item.get("provider") or "custom_openai")
                prov: ProviderPresetKind = (
                    kind  # type: ignore[assignment]
                    if kind in PROVIDER_DEFAULTS
                    else ("ollama_local" if kind == "ollama" else "custom_openai")
                )
                profs[pid] = LLMProfileConfig(
                    profile_id=pid,
                    provider=prov,
                    display_name=str(item.get("label") or item.get("display_name") or pid),
                    base_url=str(item.get("base_url") or ""),
                    model_id=str(item.get("default_model") or item.get("model_id") or ""),
                    enabled=bool(item.get("enabled", True)),
                    allow_lan=bool(item.get("allow_lan", False)),
                    allow_insecure_http_auth=bool(item.get("allow_insecure_http_auth", False)),
                )
            store = LLMSettingsStore(
                active_profile_id=str(raw_obj.get("active_profile_id") or "nvidia_nim"),
                profiles=profs,
            )
        else:
            store = LLMSettingsStore.model_validate(raw_obj)
    else:
        store = _default_profiles_store()

    for pid, p in store.profiles.items():
        p.has_api_key = bool(get_profile_api_key(pid, workspace_dir=workspace_dir))
    return store


def save_llm_profile(
    workspace_dir: Path,
    *,
    profile_id: str,
    provider: ProviderPresetKind,
    display_name: str,
    base_url: str,
    model_id: str,
    vision_model_id: str = "",
    api_key: str | None = None,
    set_active: bool = True,
    allow_lan: bool = False,
    allow_insecure_http_auth: bool = False,
    enabled: bool = True,
) -> LLMSettingsStore:
    if allow_lan:
        ep = validate_and_pin_url(
            base_url,
            allow_lan=True,
            has_secret=bool(api_key),
            allow_insecure_http_auth=allow_insecure_http_auth,
            allow_offline_dns_error=True,
        )
        clean_url = ep.original_url
    else:
        clean_url, _ = validate_endpoint_url(base_url)

    store = load_llm_settings(workspace_dir)
    if api_key is not None and api_key.strip():
        set_profile_api_key(profile_id, api_key.strip(), workspace_dir=workspace_dir)

    has_key = bool(get_profile_api_key(profile_id, workspace_dir=workspace_dir))
    store.profiles[profile_id] = LLMProfileConfig(
        profile_id=profile_id,
        provider=provider,
        display_name=display_name or PROVIDER_DEFAULTS.get(provider, {}).get("name", profile_id),
        base_url=clean_url,
        model_id=model_id.strip(),
        vision_model_id=vision_model_id.strip(),
        enabled=enabled,
        has_api_key=has_key,
        allow_lan=allow_lan,
        allow_insecure_http_auth=allow_insecure_http_auth,
    )
    if set_active:
        store.active_profile_id = profile_id
    workspace_dir.mkdir(parents=True, exist_ok=True)
    serialized = store.model_dump_json(indent=2)
    _profile_file(workspace_dir).write_text(serialized, encoding="utf-8")
    _alt_profile_file(workspace_dir).write_text(serialized, encoding="utf-8")
    return store


def load_agent_routing(workspace_dir: Path) -> AgentRoutingConfig:
    for path in (_routing_file(workspace_dir), _alt_routing_file(workspace_dir)):
        if path.exists():
            with suppress(Exception):
                return AgentRoutingConfig.model_validate_json(path.read_text(encoding="utf-8"))
    return AgentRoutingConfig()


def save_agent_routing(workspace_dir: Path, cfg: AgentRoutingConfig) -> AgentRoutingConfig:
    cleaned = {
        role_id: target
        for role_id, target in cfg.role_routes.items()
        if role_id in AGENT_ROLE_IDS
    }
    out = AgentRoutingConfig(global_default=cfg.global_default, role_routes=cleaned)
    workspace_dir.mkdir(parents=True, exist_ok=True)
    payload = out.model_dump_json(indent=2)
    _routing_file(workspace_dir).write_text(payload, encoding="utf-8")
    _alt_routing_file(workspace_dir).write_text(payload, encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Local Ollama Discovery (Installed Models Only — Strictly ZERO Pull)
# ---------------------------------------------------------------------------


def _infer_supports_vision(provider: str, model_name: str) -> bool:
    if provider == "anthropic":
        return True
    if provider == "gemini":
        return "embedding" not in model_name.lower()
    return bool(_VISION_MODEL_RE.search(model_name or ""))


async def discover_ollama_models(base_url: str = "http://127.0.0.1:11434") -> dict[str, Any]:
    """
    Probe local Ollama (/api/tags and /v1/models) to list ALREADY-INSTALLED models & metadata.
    STRICT POLICY: NEVER calls /api/pull, `ollama pull`, or auto-downloads any weights.
    """
    raw_url = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
    # Normalize /v1 suffix to base root for /api/tags
    root_url = raw_url.removesuffix("/v1")

    try:
        ep = validate_and_pin_url(
            root_url,
            allow_lan=True,
            has_secret=False,
            allow_insecure_http_auth=True,
        )
    except SSRFBlockedError as exc:
        return {
            "ok": False,
            "online": False,
            "base_url": root_url,
            "models": [],
            "error": str(exc),
            "pull_disabled": True,
        }

    models_map: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    # 1. Native Ollama /api/tags (already-installed models + parameter_size)
    try:
        resp = await _pinned_request(ep, "GET", "/api/tags", timeout_s=2.5)
        if resp.status_code == 200:
            rows = resp.json().get("models") or []
            for r in rows[:40]:
                if not isinstance(r, dict):
                    continue
                name = str(r.get("name") or r.get("model") or "").strip()
                if not name:
                    continue
                details = r.get("details") if isinstance(r.get("details"), dict) else {}
                param_size = str(details.get("parameter_size") or "")
                families = details.get("families") or []
                vis = any("clip" in str(f).lower() or "vision" in str(f).lower() for f in families) or bool(
                    _VISION_MODEL_RE.search(name)
                )
                models_map[name] = {
                    "name": name,
                    "model_id": name,
                    "parameter_size": param_size,
                    "quantization": str(details.get("quantization_level") or ""),
                    "size_bytes": int(r.get("size") or 0),
                    "supports_vision": vis,
                }
        else:
            errors.append(f"/api/tags HTTP {resp.status_code}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"/api/tags {type(exc).__name__}")

    # 2. OpenAI-compat /v1/models fallback/merge
    try:
        resp_v1 = await _pinned_request(ep, "GET", "/v1/models", timeout_s=2.5)
        if resp_v1.status_code == 200:
            rows_v1 = resp_v1.json().get("data") or resp_v1.json().get("models") or []
            for r in rows_v1[:40]:
                if not isinstance(r, dict):
                    continue
                mid = str(r.get("id") or r.get("name") or "").strip()
                if not mid:
                    continue
                if mid not in models_map:
                    models_map[mid] = {
                        "name": mid,
                        "model_id": mid,
                        "parameter_size": "",
                        "quantization": "",
                        "size_bytes": 0,
                        "supports_vision": bool(_VISION_MODEL_RE.search(mid)),
                    }
    except Exception as exc:  # noqa: BLE001
        errors.append(f"/v1/models {type(exc).__name__}")

    # Optional read-only /api/show vision check for first few installed models
    for mname in list(models_map.keys())[:6]:
        if not models_map[mname]["supports_vision"]:
            with suppress(Exception):
                s_resp = await _pinned_request(ep, "POST", "/api/show", json_body={"name": mname}, timeout_s=1.5)
                if s_resp.status_code == 200:
                    s_data = s_resp.json()
                    caps = [str(c).lower() for c in (s_data.get("capabilities") or [])]
                    if "vision" in caps or s_data.get("projector_info"):
                        models_map[mname]["supports_vision"] = True

    online = bool(models_map) or (not errors)
    return {
        "ok": online,
        "online": online,
        "base_url": ep.original_url,
        "models": [models_map[k] for k in sorted(models_map.keys())],
        "error": None if online else ("; ".join(errors) or "Ollama offline"),
        "pull_disabled": True,
    }


@dataclass(slots=True)
class GatewayProbeResult:
    ok: bool
    profile_id: str
    latency_ms: int
    models: list[str]
    error: str | None = None
    model_details: list[dict[str, Any]] = field(default_factory=list)


async def probe_and_discover_models(workspace_dir: Path, profile_id: str) -> GatewayProbeResult:
    store = load_llm_settings(workspace_dir)
    prof = store.profiles.get(profile_id)
    if not prof:
        return GatewayProbeResult(ok=False, profile_id=profile_id, latency_ms=0, models=[], error="Unknown profile")

    key = get_profile_api_key(profile_id, workspace_dir=workspace_dir)
    is_local_prof = prof.provider == "ollama_local" or _is_loopback_hostname(urlsplit(prof.base_url).hostname or "")
    try:
        ep = validate_and_pin_url(
            prof.base_url,
            allow_lan=prof.allow_lan or is_local_prof,
            has_secret=bool(key and not is_local_prof),
            allow_insecure_http_auth=prof.allow_insecure_http_auth or is_local_prof,
        )
    except SSRFBlockedError as exc:
        return GatewayProbeResult(ok=False, profile_id=profile_id, latency_ms=0, models=[], error=str(exc))

    if not key and not ep.is_loopback and not prof.allow_lan:
        return GatewayProbeResult(
            ok=False, profile_id=profile_id, latency_ms=0, models=[], error="API key not configured"
        )

    t0 = time.perf_counter()
    if prof.provider == "ollama_local":
        ol = await discover_ollama_models(prof.base_url)
        ms = int((time.perf_counter() - t0) * 1000)
        names = [m["model_id"] for m in ol.get("models", [])]
        return GatewayProbeResult(
            ok=bool(ol["ok"]),
            profile_id=profile_id,
            latency_ms=ms,
            models=names[:80],
            error=ol.get("error"),
            model_details=list(ol.get("models", [])),
        )

    headers: dict[str, str] = {}
    if prof.provider == "anthropic":
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    elif key:
        headers = {"Authorization": f"Bearer {key}"}

    try:
        rel_models = _resolve_endpoint_relpath(ep.base_path, "models")
        resp = await _pinned_request(ep, "GET", rel_models, headers=headers, timeout_s=15.0)
        ms = int((time.perf_counter() - t0) * 1000)
        if resp.status_code >= 400:
            return GatewayProbeResult(
                ok=False, profile_id=profile_id, latency_ms=ms, models=[], error=f"HTTP {resp.status_code}"
            )
        data = resp.json()
        raw_list = data.get("data") or data.get("models") or []
        models = sorted(
            {
                str(m.get("id") or m.get("name") or "")
                for m in raw_list
                if isinstance(m, dict) and (m.get("id") or m.get("name"))
            },
            key=_model_discovery_sort_key,
        )
        details = [
            {
                "name": m,
                "model_id": m,
                "supports_vision": _infer_supports_vision(prof.provider, m),
            }
            for m in models
        ]
        return GatewayProbeResult(
            ok=True,
            profile_id=profile_id,
            latency_ms=ms,
            models=models,
            model_details=details,
        )
    except Exception as exc:  # noqa: BLE001
        return GatewayProbeResult(
            ok=False,
            profile_id=profile_id,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            models=[],
            error=redact_secrets(str(exc)),
        )


# ---------------------------------------------------------------------------
# Role Resolution & Schema-Transpiled Structured Invocation
# ---------------------------------------------------------------------------


def profile_is_usable(prof: LLMProfileConfig | None, workspace_dir: Path) -> bool:
    """Return True when profile is enabled, has a model_id/vision_model_id, and has key, loopback, or allow_lan."""
    if prof is None or not prof.enabled or not prof.base_url:
        return False
    if not (prof.model_id.strip() or prof.vision_model_id.strip()):
        return False
    host = urlsplit(prof.base_url).hostname or ""
    if _is_loopback_hostname(host) or prof.allow_lan:
        return True
    return bool(get_profile_api_key(prof.profile_id, workspace_dir=workspace_dir))


def resolve_target_for_role(
    workspace_dir: Path,
    role_id: AgentRoleId | str,
    *,
    explicit_profile_id: str | None = None,
    explicit_model: str | None = None,
) -> tuple[LLMProfileConfig, str, str] | None:
    """Resolve (LLMProfileConfig, model_id, api_key) honoring per-role routing -> global default -> active."""
    store = load_llm_settings(workspace_dir)
    routing = load_agent_routing(workspace_dir)

    candidates: list[tuple[str, str]] = []
    if explicit_profile_id:
        candidates.append((explicit_profile_id, explicit_model or ""))
    role_tgt = routing.role_routes.get(str(role_id))
    if role_tgt and role_tgt.profile_id:
        candidates.append((role_tgt.profile_id, role_tgt.model_name or explicit_model or ""))
    if routing.global_default.profile_id:
        candidates.append((routing.global_default.profile_id, routing.global_default.model_name or explicit_model or ""))
    if store.active_profile_id:
        candidates.append((store.active_profile_id, explicit_model or ""))

    for pid, model_ovr in candidates:
        prof = store.profiles.get(pid)
        if not prof or not prof.enabled or not prof.base_url:
            continue
        key = get_profile_api_key(pid, workspace_dir=workspace_dir)
        is_local = prof.provider == "ollama_local" or _is_loopback_hostname(urlsplit(prof.base_url).hostname or "")
        if not key and not is_local and not prof.allow_lan:
            continue
        chosen_model = (
            model_ovr
            or (prof.vision_model_id if str(role_id) == "vision_analyst" and prof.vision_model_id else prof.model_id)
            or prof.vision_model_id
        ).strip()
        if not chosen_model:
            continue
        return prof, chosen_model, key
    return None


def _extract_json_block(text: str) -> dict[str, Any]:
    s = str(text or "").strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL | re.IGNORECASE).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.DOTALL)
    if m:
        s = m.group(1)
    else:
        i0, i1 = s.find("{"), s.rfind("}")
        if i0 != -1 and i1 > i0:
            s = s[i0 : i1 + 1]
    parsed = json.loads(s)
    if not isinstance(parsed, dict):
        raise TypeError("Expected JSON object from LLM")
    return parsed


def _extract_message_text(msg: dict[str, Any] | None) -> str:
    """Extract assistant text content, falling back to reasoning_content on thinking models."""
    if not isinstance(msg, dict):
        return ""
    raw = msg.get("content")
    if isinstance(raw, list):
        txt = "".join(
            str(part.get("text", ""))
            for part in raw
            if isinstance(part, dict) and part.get("type", "text") in ("text", "output_text")
        ).strip()
        if txt:
            return txt
    elif isinstance(raw, str) and raw.strip():
        return raw.strip()
    rc = msg.get("reasoning_content")
    if isinstance(rc, str) and rc.strip():
        return rc.strip()
    return ""


def _apply_provider_payload_tuning(payload: dict[str, Any], provider: str, model: str) -> None:
    """Bound internal thinking tokens on NIM reasoning models so structured JSON & tool calls emit cleanly."""
    if provider == "nvidia_nim" and any(
        tok in model.lower() for tok in ("nemotron", "glm", "kimi", "deepseek")
    ):
        payload["chat_template_kwargs"] = {"enable_thinking": False}


def _clamp_temperature(provider: str, model_id: str, temperature: float) -> float:
    low_m = (model_id or "").lower()
    if any(k in low_m for k in ("o1", "o3", "o4", "deepseek-r1")):
        return 1.0 if low_m.startswith(("o1", "o3", "o4")) else max(0.0, min(0.6, float(temperature)))
    if provider == "anthropic":
        return max(0.0, min(1.0, float(temperature)))
    return max(0.0, min(1.5, float(temperature)))


def _resolve_profile_and_endpoint(
    workspace_dir: Path,
    *,
    profile_id: str | None = None,
    role_id: AgentRoleId | str | None = None,
    image_b64: str | None = None,
) -> tuple[LLMProfileConfig, str, str, PinnedEndpoint]:
    store = load_llm_settings(workspace_dir)
    if role_id and not profile_id:
        resolved = resolve_target_for_role(workspace_dir, role_id)
        if resolved is not None:
            prof, resolved_model, key = resolved
            pid = prof.profile_id
        else:
            pid = store.active_profile_id
            prof = store.profiles.get(pid)  # type: ignore[assignment]
            resolved_model = ""
            key = get_profile_api_key(pid, workspace_dir=workspace_dir) if prof else ""
    else:
        pid = profile_id or store.active_profile_id
        prof = store.profiles.get(pid)  # type: ignore[assignment]
        resolved_model = ""
        key = get_profile_api_key(pid, workspace_dir=workspace_dir) if prof else ""

    if not prof:
        raise RuntimeError(f"LLM profile '{pid}' not found")

    is_loopback = _is_loopback_hostname(urlsplit(prof.base_url).hostname or "")
    is_local = prof.provider == "ollama_local" or is_loopback
    ep = validate_and_pin_url(
        prof.base_url,
        allow_lan=prof.allow_lan or is_local,
        has_secret=bool(key and not is_loopback),
        allow_insecure_http_auth=prof.allow_insecure_http_auth or is_local,
    )
    if not key and not ep.is_loopback and not prof.allow_lan:
        raise RuntimeError(f"No API key saved for '{prof.display_name}'")

    model = (prof.vision_model_id or resolved_model or prof.model_id) if image_b64 else (resolved_model or prof.model_id)
    if not model:
        raise RuntimeError(f"No model_id configured for '{prof.display_name}'")
    return prof, model, key, ep


def _sanitize_chat_history(chat_history: list[dict[str, str]] | None, *, max_messages: int = 10) -> list[dict[str, str]]:
    if not chat_history:
        return []
    out: list[dict[str, str]] = []
    for item in chat_history[-max_messages:]:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        content = str(item.get("content") or "").strip()
        if not content:
            continue
        out.append({"role": role, "content": content[:4000]})
    return out


async def invoke_llm_json(
    workspace_dir: Path,
    *,
    system_prompt: str,
    user_prompt: str,
    image_b64: str | None = None,
    profile_id: str | None = None,
    role_id: AgentRoleId | str | None = None,
    response_schema: dict[str, Any] | None = None,
    temperature: float = 0.15,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Call configured LLM using DNS-pinned SSRF guard, schema transpiler & capability downgrade cache."""
    prof, model, key, ep = _resolve_profile_and_endpoint(
        workspace_dir,
        profile_id=profile_id,
        role_id=role_id,
        image_b64=image_b64,
    )

    eff_max_tokens = max(DEFAULT_MAX_TOKENS, int(max_tokens))
    eff_temp = _clamp_temperature(prof.provider, model, temperature)
    sem = _get_endpoint_semaphore(ep.original_url, ep.is_loopback)

    if prof.provider == "anthropic":
        content: Any = (
            [{"type": "text", "text": user_prompt}]
            if not image_b64
            else [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                {"type": "text", "text": user_prompt},
            ]
        )
        anth_sys = system_prompt
        if response_schema:
            transpiled = transpile_schema_for_provider(response_schema, "anthropic")
            anth_sys += f"\nEmit ONLY JSON matching schema: {json.dumps(transpiled)[:1800]}"
        body = {
            "model": model,
            "max_tokens": eff_max_tokens,
            "temperature": eff_temp,
            "system": anth_sys,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        rel_anth = _resolve_endpoint_relpath(ep.base_path, "messages")
        async with sem:
            r = await _pinned_request_with_retry(ep, "POST", rel_anth, headers=headers, json_body=body, timeout_s=45.0)
        r.raise_for_status()
        payload_json = r.json()
        blocks = payload_json.get("content", []) if isinstance(payload_json, dict) else []
        txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type", "text") == "text")
        if not txt.strip():
            txt = str(payload_json.get("text", "") if isinstance(payload_json, dict) else "")
        return _extract_json_block(txt)

    user_msg_content: Any = user_prompt
    if image_b64:
        user_msg_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]

    transpiled_schema = (
        transpile_schema_for_provider(response_schema, prof.provider) if response_schema else None
    )
    modes = ["json_schema", "json_object", "prompt_json"] if transpiled_schema else ["json_object", "prompt_json"]
    cached_mode = _CAPABILITY_DOWNGRADE.get((prof.profile_id, model))
    if cached_mode in modes:
        modes = modes[modes.index(cached_mode) :]

    headers_oa: dict[str, str] = {"Content-Type": "application/json"}
    if key:
        headers_oa["Authorization"] = f"Bearer {key}"
    if prof.provider == "openrouter":
        headers_oa["HTTP-Referer"] = "https://open-architect.local"
        headers_oa["X-Title"] = "Open Architect"

    rel_chat = _resolve_endpoint_relpath(ep.base_path, "chat/completions")
    last_exc: Exception | None = None

    async with sem:
        for mode in modes:
            sys_txt = system_prompt
            payload: dict[str, Any] = {
                "model": model,
                "temperature": eff_temp,
                "max_tokens": eff_max_tokens,
                "messages": [
                    {"role": "system", "content": sys_txt},
                    {"role": "user", "content": user_msg_content},
                ],
            }
            _apply_provider_payload_tuning(payload, prof.provider, model)
            if mode == "json_schema" and transpiled_schema is not None:
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": "structured_output", "strict": True, "schema": transpiled_schema},
                }
            elif mode == "json_object":
                payload["response_format"] = {"type": "json_object"}
            else:
                payload["messages"][0]["content"] = sys_txt + "\nEmit ONLY a single valid JSON object."

            try:
                r = await _pinned_request_with_retry(
                    ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0
                )
                if r.status_code in (400, 422) and "chat_template_kwargs" in payload:
                    payload.pop("chat_template_kwargs", None)
                    r = await _pinned_request_with_retry(
                        ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0
                    )
                if r.status_code in (400, 422) and mode != modes[-1]:
                    next_mode = modes[modes.index(mode) + 1]
                    _CAPABILITY_DOWNGRADE[(prof.profile_id, model)] = next_mode
                    continue
                r.raise_for_status()
                choices = r.json().get("choices", [])
                msg_obj = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
                msg_txt = _extract_message_text(msg_obj) or "{}"
                parsed = _extract_json_block(msg_txt)
                _CAPABILITY_DOWNGRADE[(prof.profile_id, model)] = mode
                return parsed
            except (httpx.HTTPStatusError, json.JSONDecodeError, TypeError, ValueError) as exc:
                last_exc = exc
                if mode != modes[-1]:
                    _CAPABILITY_DOWNGRADE[(prof.profile_id, model)] = modes[modes.index(mode) + 1]
                    continue
                raise

    assert last_exc is not None
    raise last_exc


async def _exec_tool_safely(
    tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]],
    name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    try:
        res = tool_executor(name, arguments)
        if inspect.isawaitable(res):
            res = await res
        return res if isinstance(res, dict) else {"result": res}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": redact_secrets(str(exc))}


async def _run_json_tool_dispatch_loop(
    *,
    ep: PinnedEndpoint,
    prof: LLMProfileConfig,
    model: str,
    key: str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]],
    history_msgs: list[dict[str, str]],
    image_b64: str | None,
    max_turns: int,
    eff_temp: float,
    eff_max_tokens: int,
    tool_calls_log: list[dict[str, Any]],
) -> dict[str, Any]:
    """Structured JSON tool-dispatch fallback for models/endpoints without native tool-calling."""
    tool_catalog = []
    for t in tools:
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        tool_catalog.append(
            {
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "parameters": transpile_schema_for_provider(
                    fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}},
                    prof.provider,
                    strict=False,
                ),
            }
        )

    dispatch_sys = (
        f"{system_prompt}\n\n"
        "You have access to the following architectural tools:\n"
        f"{json.dumps(tool_catalog, ensure_ascii=False)[:6000]}\n\n"
        "To invoke tools, emit ONLY a single valid JSON object in this exact shape:\n"
        '{"tool_calls": [{"name": "<tool_name>", "arguments": {<args>}}], "final_summary": "<concise summary when finished, or empty string while calling tools>"}'
    )
    sem = _get_endpoint_semaphore(ep.original_url, ep.is_loopback)
    turns_used = 0
    last_summary = ""
    extra_fields: dict[str, Any] = {}

    if prof.provider == "anthropic":
        anth_msgs: list[dict[str, Any]] = []
        for h in history_msgs:
            if not anth_msgs or anth_msgs[-1]["role"] != h["role"]:
                anth_msgs.append({"role": h["role"], "content": [{"type": "text", "text": h["content"]}]})
            else:
                anth_msgs[-1]["content"].append({"type": "text", "text": h["content"]})
        user_content: Any = (
            [{"type": "text", "text": user_prompt}]
            if not image_b64
            else [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                {"type": "text", "text": user_prompt},
            ]
        )
        if anth_msgs and anth_msgs[-1]["role"] == "user":
            anth_msgs.append({"role": "assistant", "content": [{"type": "text", "text": "Understood."}]})
        anth_msgs.append({"role": "user", "content": user_content})

        headers_a = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        rel_anth = _resolve_endpoint_relpath(ep.base_path, "messages")
        for _turn in range(max(1, max_turns)):
            turns_used += 1
            body = {
                "model": model,
                "max_tokens": eff_max_tokens,
                "temperature": eff_temp,
                "system": dispatch_sys,
                "messages": anth_msgs,
            }
            async with sem:
                r = await _pinned_request_with_retry(ep, "POST", rel_anth, headers=headers_a, json_body=body, timeout_s=45.0)
            r.raise_for_status()
            blocks = r.json().get("content", [])
            txt = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type", "text") == "text")
            parsed = _extract_json_block(txt)
            tc_list = parsed.get("tool_calls") or []
            last_summary = str(parsed.get("final_summary") or parsed.get("summary") or last_summary)
            extra_fields = {k: v for k, v in parsed.items() if k not in ("tool_calls", "final_summary")}
            if not isinstance(tc_list, list) or not tc_list:
                break
            anth_msgs.append({"role": "assistant", "content": [{"type": "text", "text": txt}]})
            results_batch = []
            for tc in tc_list:
                if not isinstance(tc, dict):
                    continue
                tname = str(tc.get("name") or "").strip()
                targs = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                if not tname:
                    continue
                res = await _exec_tool_safely(tool_executor, tname, targs)
                tool_calls_log.append({"name": tname, "arguments": targs, "result": res})
                results_batch.append({"name": tname, "result": res})
            anth_msgs.append(
                {
                    "role": "user",
                    "content": [{"type": "text", "text": f"Tool execution results: {json.dumps(results_batch, default=str)}"}],
                }
            )
        return {
            "summary": last_summary or f"Executed {len(tool_calls_log)} tool call(s) via json_tool_dispatch.",
            "tool_calls_executed": tool_calls_log,
            "turns_used": turns_used,
            "mode": "json_tool_dispatch",
            **extra_fields,
        }

    headers_oa: dict[str, str] = {"Content-Type": "application/json"}
    if key:
        headers_oa["Authorization"] = f"Bearer {key}"
    if prof.provider == "openrouter":
        headers_oa["HTTP-Referer"] = "https://open-architect.local"
        headers_oa["X-Title"] = "Open Architect"
    rel_chat = _resolve_endpoint_relpath(ep.base_path, "chat/completions")

    user_msg_content: Any = user_prompt
    if image_b64:
        user_msg_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]

    oa_msgs: list[dict[str, Any]] = [{"role": "system", "content": dispatch_sys}]
    oa_msgs.extend(history_msgs)
    oa_msgs.append({"role": "user", "content": user_msg_content})

    use_json_object = True
    for _turn in range(max(1, max_turns)):
        turns_used += 1
        payload: dict[str, Any] = {
            "model": model,
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
            "messages": oa_msgs,
        }
        _apply_provider_payload_tuning(payload, prof.provider, model)
        if use_json_object:
            payload["response_format"] = {"type": "json_object"}
        async with sem:
            r = await _pinned_request_with_retry(ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0)
            if r.status_code in (400, 422) and "chat_template_kwargs" in payload:
                payload.pop("chat_template_kwargs", None)
                r = await _pinned_request_with_retry(ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0)
            if r.status_code in (400, 422) and use_json_object:
                use_json_object = False
                payload.pop("response_format", None)
                r = await _pinned_request_with_retry(ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0)
        r.raise_for_status()
        choices = r.json().get("choices", [])
        msg_obj = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        msg_txt = _extract_message_text(msg_obj) or "{}"
        parsed = _extract_json_block(msg_txt)
        tc_list = parsed.get("tool_calls") or []
        last_summary = str(parsed.get("final_summary") or parsed.get("summary") or last_summary)
        extra_fields = {k: v for k, v in parsed.items() if k not in ("tool_calls", "final_summary")}
        if not isinstance(tc_list, list) or not tc_list:
            break
        oa_msgs.append({"role": "assistant", "content": msg_txt})
        results_batch = []
        for tc in tc_list:
            if not isinstance(tc, dict):
                continue
            tname = str(tc.get("name") or "").strip()
            targs = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
            if not tname:
                continue
            res = await _exec_tool_safely(tool_executor, tname, targs)
            tool_calls_log.append({"name": tname, "arguments": targs, "result": res})
            results_batch.append({"name": tname, "result": res})
        oa_msgs.append({"role": "user", "content": f"Tool execution results: {json.dumps(results_batch, default=str)}"})

    return {
        "summary": last_summary or f"Executed {len(tool_calls_log)} tool call(s) via json_tool_dispatch.",
        "tool_calls_executed": tool_calls_log,
        "turns_used": turns_used,
        "mode": "json_tool_dispatch",
        **extra_fields,
    }


async def invoke_llm_with_tools(
    workspace_dir: Path,
    *,
    role_id: AgentRoleId | str,
    system_prompt: str,
    user_prompt: str,
    tools: list[dict[str, Any]],
    tool_executor: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]],
    chat_history: list[dict[str, str]] | None = None,
    image_b64: str | None = None,
    profile_id: str | None = None,
    max_turns: int = 4,
    temperature: float = 0.15,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Unified multi-turn tool-calling across OpenAI/Gemini/OpenRouter/NIM/Ollama, Anthropic, & JSON-dispatch fallback."""
    prof, model, key, ep = _resolve_profile_and_endpoint(
        workspace_dir,
        profile_id=profile_id,
        role_id=role_id,
        image_b64=image_b64,
    )
    eff_max_tokens = max(DEFAULT_MAX_TOKENS, int(max_tokens))
    eff_temp = _clamp_temperature(prof.provider, model, temperature)
    history_msgs = _sanitize_chat_history(chat_history, max_messages=10)
    tool_calls_log: list[dict[str, Any]] = []
    sem = _get_endpoint_semaphore(ep.original_url, ep.is_loopback)

    if _CAPABILITY_DOWNGRADE.get((prof.profile_id, model)) == "json_tool_dispatch" or not tools:
        return await _run_json_tool_dispatch_loop(
            ep=ep,
            prof=prof,
            model=model,
            key=key,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            tools=tools,
            tool_executor=tool_executor,
            history_msgs=history_msgs,
            image_b64=image_b64,
            max_turns=max_turns,
            eff_temp=eff_temp,
            eff_max_tokens=eff_max_tokens,
            tool_calls_log=tool_calls_log,
        )

    if prof.provider == "anthropic":
        anth_tools = transpile_tools_for_provider(tools, "anthropic", strict=False)
        anth_msgs: list[dict[str, Any]] = []
        for h in history_msgs:
            if not anth_msgs or anth_msgs[-1]["role"] != h["role"]:
                anth_msgs.append({"role": h["role"], "content": [{"type": "text", "text": h["content"]}]})
            else:
                anth_msgs[-1]["content"].append({"type": "text", "text": h["content"]})
        user_content: Any = (
            [{"type": "text", "text": user_prompt}]
            if not image_b64
            else [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
                {"type": "text", "text": user_prompt},
            ]
        )
        if anth_msgs and anth_msgs[-1]["role"] == "user":
            anth_msgs.append({"role": "assistant", "content": [{"type": "text", "text": "Understood."}]})
        anth_msgs.append({"role": "user", "content": user_content})

        headers_a = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        rel_anth = _resolve_endpoint_relpath(ep.base_path, "messages")
        turns_used = 0
        last_txt = ""
        for _turn in range(max(1, max_turns)):
            turns_used += 1
            body = {
                "model": model,
                "max_tokens": eff_max_tokens,
                "temperature": eff_temp,
                "system": system_prompt,
                "tools": anth_tools,
                "messages": anth_msgs,
            }
            async with sem:
                r = await _pinned_request_with_retry(ep, "POST", rel_anth, headers=headers_a, json_body=body, timeout_s=45.0)
            if r.status_code in (400, 422):
                _CAPABILITY_DOWNGRADE[(prof.profile_id, model)] = "json_tool_dispatch"
                return await _run_json_tool_dispatch_loop(
                    ep=ep,
                    prof=prof,
                    model=model,
                    key=key,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    tools=tools,
                    tool_executor=tool_executor,
                    history_msgs=history_msgs,
                    image_b64=image_b64,
                    max_turns=max(1, max_turns - turns_used + 1),
                    eff_temp=eff_temp,
                    eff_max_tokens=eff_max_tokens,
                    tool_calls_log=tool_calls_log,
                )
            r.raise_for_status()
            resp_json = r.json()
            blocks = resp_json.get("content", []) if isinstance(resp_json, dict) else []
            text_parts = [str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
            last_txt = "\n".join(p for p in text_parts if p).strip()
            tool_uses = [b for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use"]

            if tool_uses:
                anth_msgs.append({"role": "assistant", "content": blocks})
                tool_results: list[dict[str, Any]] = []
                for tu in tool_uses:
                    tu_id = str(tu.get("id") or f"toolu_{len(tool_calls_log)}")
                    tname = str(tu.get("name") or "").strip()
                    targs = tu.get("input") if isinstance(tu.get("input"), dict) else {}
                    res = await _exec_tool_safely(tool_executor, tname, targs)
                    tool_calls_log.append({"name": tname, "arguments": targs, "result": res})
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tu_id,
                            "content": json.dumps(res, default=str),
                        }
                    )
                anth_msgs.append({"role": "user", "content": tool_results})
                continue

            with suppress(Exception):
                parsed = _extract_json_block(last_txt)
                return {
                    **parsed,
                    "summary": str(parsed.get("summary") or last_txt),
                    "tool_calls_executed": tool_calls_log,
                    "turns_used": turns_used,
                    "mode": "anthropic_tools",
                }
            return {
                "summary": last_txt or f"Executed {len(tool_calls_log)} tool call(s).",
                "tool_calls_executed": tool_calls_log,
                "turns_used": turns_used,
                "mode": "anthropic_tools",
            }

        return {
            "summary": last_txt or f"Executed {len(tool_calls_log)} tool call(s).",
            "tool_calls_executed": tool_calls_log,
            "turns_used": turns_used,
            "mode": "anthropic_tools",
        }

    # OpenAI / Gemini / OpenRouter / NVIDIA NIM / Ollama / Custom OpenAI-compat
    oa_tools = transpile_tools_for_provider(tools, prof.provider, strict=False)
    headers_oa: dict[str, str] = {"Content-Type": "application/json"}
    if key:
        headers_oa["Authorization"] = f"Bearer {key}"
    if prof.provider == "openrouter":
        headers_oa["HTTP-Referer"] = "https://open-architect.local"
        headers_oa["X-Title"] = "Open Architect"
    rel_chat = _resolve_endpoint_relpath(ep.base_path, "chat/completions")

    user_msg_content: Any = user_prompt
    if image_b64:
        user_msg_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]

    oa_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    oa_msgs.extend(history_msgs)
    oa_msgs.append({"role": "user", "content": user_msg_content})

    turns_used = 0
    last_txt = ""
    for _turn in range(max(1, max_turns)):
        turns_used += 1
        payload = {
            "model": model,
            "temperature": eff_temp,
            "max_tokens": eff_max_tokens,
            "messages": oa_msgs,
            "tools": oa_tools,
            "tool_choice": "auto",
        }
        _apply_provider_payload_tuning(payload, prof.provider, model)
        async with sem:
            r = await _pinned_request_with_retry(ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0)
            if r.status_code in (400, 422) and "chat_template_kwargs" in payload:
                payload.pop("chat_template_kwargs", None)
                r = await _pinned_request_with_retry(ep, "POST", rel_chat, headers=headers_oa, json_body=payload, timeout_s=45.0)
        if r.status_code in (400, 422):
            _CAPABILITY_DOWNGRADE[(prof.profile_id, model)] = "json_tool_dispatch"
            return await _run_json_tool_dispatch_loop(
                ep=ep,
                prof=prof,
                model=model,
                key=key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                tools=tools,
                tool_executor=tool_executor,
                history_msgs=history_msgs,
                image_b64=image_b64,
                max_turns=max(1, max_turns - turns_used + 1),
                eff_temp=eff_temp,
                eff_max_tokens=eff_max_tokens,
                tool_calls_log=tool_calls_log,
            )
        r.raise_for_status()
        choices = r.json().get("choices", [])
        msg = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        last_txt = _extract_message_text(msg)
        tool_calls = msg.get("tool_calls") or []

        if tool_calls and isinstance(tool_calls, list):
            oa_msgs.append(
                {
                    "role": "assistant",
                    "content": msg.get("content") or "",
                    "tool_calls": tool_calls,
                }
            )
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or f"call_{len(tool_calls_log)}")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_dict = dict(raw_args)
                elif isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args or "{}")
                        args_dict = parsed_args if isinstance(parsed_args, dict) else {}
                    except json.JSONDecodeError:
                        args_dict = {}
                else:
                    args_dict = {}
                res = await _exec_tool_safely(tool_executor, fn_name, args_dict)
                tool_calls_log.append({"name": fn_name, "arguments": args_dict, "result": res})
                oa_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": json.dumps(res, default=str),
                    }
                )
            continue

        with suppress(Exception):
            parsed = _extract_json_block(last_txt)
            return {
                **parsed,
                "summary": str(parsed.get("summary") or last_txt),
                "tool_calls_executed": tool_calls_log,
                "turns_used": turns_used,
                "mode": "native_tools",
            }
        return {
            "summary": last_txt or f"Executed {len(tool_calls_log)} tool call(s).",
            "tool_calls_executed": tool_calls_log,
            "turns_used": turns_used,
            "mode": "native_tools",
        }

    return {
        "summary": last_txt or f"Executed {len(tool_calls_log)} tool call(s).",
        "tool_calls_executed": tool_calls_log,
        "turns_used": turns_used,
        "mode": "native_tools",
    }


async def invoke_structured_agent[TModel: BaseModel](
    workspace_dir: Path,
    role_id: AgentRoleId,
    system_prompt: str,
    user_prompt: str,
    response_model: type[TModel],
    *,
    image_b64: str | None = None,
    profile_id: str | None = None,
    temperature: float = 0.15,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> TModel | None:
    """Invoke LLM for a specific agent role and validate response against Pydantic `response_model`."""
    try:
        raw = await invoke_llm_json(
            workspace_dir,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            image_b64=image_b64,
            profile_id=profile_id,
            role_id=role_id,
            response_schema=response_model.model_json_schema(),
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return response_model.model_validate(raw)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Role %s LLM call fell back (%s)", role_id, redact_secrets(str(exc)))
        return None


__all__ = [
    "AGENT_ROLE_IDS",
    "DEFAULT_MAX_TOKENS",
    "KEYRING_SERVICE",
    "LEGACY_KEYRING_SERVICES",
    "PROVIDER_DEFAULTS",
    "AgentRoleId",
    "AgentRouteTarget",
    "AgentRoutingConfig",
    "GatewayProbeResult",
    "LLMProfileConfig",
    "LLMSettingsStore",
    "PinnedEndpoint",
    "ProviderPresetKind",
    "SSRFBlockedError",
    "SecretRedactingFilter",
    "delete_profile_api_key",
    "discover_ollama_models",
    "get_profile_api_key",
    "install_secret_redacting_filter",
    "invoke_llm_json",
    "invoke_llm_with_tools",
    "invoke_structured_agent",
    "load_agent_routing",
    "load_llm_settings",
    "probe_and_discover_models",
    "profile_is_usable",
    "redact_secrets",
    "resolve_endpoint_relpath",
    "resolve_target_for_role",
    "save_agent_routing",
    "save_llm_profile",
    "set_custom_test_transport",
    "set_profile_api_key",
    "validate_and_pin_url",
    "validate_endpoint_url",
]
