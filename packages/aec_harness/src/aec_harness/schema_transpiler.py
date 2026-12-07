"""Per-Provider JSON Schema Transpiler (OpenAI / Anthropic / Gemini strict-mode compatibility)."""
from __future__ import annotations

import copy
from typing import Any, Literal

ProviderKind = Literal["openai", "anthropic", "gemini"]

_PROVIDER_ALIAS_MAP: dict[str, ProviderKind] = {
    "openai": "openai",
    "openai_compat": "openai",
    "nvidia_nim": "openai",
    "openrouter": "openai",
    "ollama": "openai",
    "ollama_local": "openai",
    "lmstudio": "openai",
    "llamacpp": "openai",
    "groq": "openai",
    "deepseek": "openai",
    "custom_openai": "openai",
    "anthropic": "anthropic",
    "gemini": "gemini",
}


def normalize_provider_kind(provider: str) -> ProviderKind:
    return _PROVIDER_ALIAS_MAP.get(str(provider or "openai").strip().lower(), "openai")


_STRIPPED_SCHEMA_KEYS: frozenset[str] = frozenset({"$defs", "definitions", "$schema", "$id", "title", "default", "examples"})


def _inline_refs(node: Any, defs: dict[str, Any], seen: set[str]) -> Any:
    if isinstance(node, list):
        return [_inline_refs(x, defs, seen) for x in node]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = str(node["$ref"])
        name = ref.split("/")[-1]
        if name in seen or name not in defs:
            return {"type": "object", "additionalProperties": False}
        resolved = _inline_refs(copy.deepcopy(defs[name]), defs, seen | {name})
        return resolved

    out: dict[str, Any] = {}
    for k, v in node.items():
        if k in _STRIPPED_SCHEMA_KEYS:
            continue
        out[k] = _inline_refs(v, defs, seen)
    return out


def _normalize_node(node: Any, provider: ProviderKind, *, strict: bool = True) -> Any:
    if isinstance(node, list):
        return [_normalize_node(x, provider, strict=strict) for x in node]
    if not isinstance(node, dict):
        return node

    out = {
        k: _normalize_node(v, provider, strict=strict)
        for k, v in node.items()
        if k not in _STRIPPED_SCHEMA_KEYS
    }

    # Flatten simple anyOf [T, null] for Gemini & OpenAI strict mode
    if "anyOf" in out and isinstance(out["anyOf"], list):
        non_null = [x for x in out["anyOf"] if isinstance(x, dict) and x.get("type") != "null"]
        if len(non_null) == 1:
            chosen = dict(non_null[0])
            if provider in {"openai", "anthropic"}:
                chosen["nullable"] = True
            out.pop("anyOf")
            out.update(chosen)

    if out.get("type") == "object" or "properties" in out:
        props = out.get("properties", {})
        if provider == "openai" and strict:
            out["additionalProperties"] = False
            out["required"] = sorted(props.keys())
        elif provider == "gemini":
            out.pop("additionalProperties", None)
            out.pop("nullable", None)
    return out


def transpile_schema_for_provider(
    schema: dict[str, Any],
    provider: str = "openai",
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Inline $defs/$ref, resolve cycles, flatten nullable anyOf, and enforce provider strictness."""
    norm_provider = normalize_provider_kind(provider)
    raw = copy.deepcopy(schema)
    defs = dict(raw.get("$defs", {}))
    defs.update(raw.get("definitions", {}))
    inlined = _inline_refs(raw, defs, set())
    return _normalize_node(inlined, norm_provider, strict=strict)


def transpile_tool_definition(
    tool: dict[str, Any],
    provider: str = "openai",
    *,
    strict: bool = False,
) -> dict[str, Any]:
    """Normalize a canonical OpenAI-style function tool schema for OpenAI/Gemini/Ollama/Anthropic."""
    norm_provider = normalize_provider_kind(provider)
    fn_block = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = str(fn_block.get("name") or "").strip()
    description = str(fn_block.get("description") or "").strip()
    raw_params = fn_block.get("parameters") or fn_block.get("input_schema") or {"type": "object", "properties": {}}
    params = transpile_schema_for_provider(raw_params, provider=provider, strict=strict)
    if not isinstance(params, dict) or not params.get("type"):
        params = {"type": "object", "properties": {}}

    if norm_provider == "anthropic":
        return {
            "name": name,
            "description": description,
            "input_schema": params,
        }
    fn_out: dict[str, Any] = {
        "name": name,
        "description": description,
        "parameters": params,
    }
    if strict and norm_provider == "openai":
        fn_out["strict"] = True
    return {"type": "function", "function": fn_out}


def transpile_tools_for_provider(
    tools: list[dict[str, Any]],
    provider: str = "openai",
    *,
    strict: bool = False,
) -> list[dict[str, Any]]:
    """Transpile a list of canonical function tool definitions for the target provider."""
    return [transpile_tool_definition(t, provider=provider, strict=strict) for t in tools]
