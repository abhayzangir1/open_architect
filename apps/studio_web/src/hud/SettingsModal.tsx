import React, { useEffect, useMemo, useState } from 'react';
import {
  X,
  KeyRound,
  Check,
  Cpu,
  Wifi,
  RefreshCw,
  Plus,
  Eye,
  Sliders,
  ShieldCheck,
} from 'lucide-react';
import { api } from '../api/client';
import type {
  AgentRoleId,
  AgentRoutingConfig,
  LLMProbeOverrides,
  LLMProbeResponse,
  LLMProfileConfig,
  OllamaModelsResponse,
  ProviderPresetKind,
} from '../types';

const PROVIDER_PRESET_URLS: Record<ProviderPresetKind, string> = {
  nvidia_nim: 'https://integrate.api.nvidia.com/v1',
  openrouter: 'https://openrouter.ai/api/v1',
  openai: 'https://api.openai.com/v1',
  gemini: 'https://generativelanguage.googleapis.com/v1beta/openai',
  anthropic: 'https://api.anthropic.com/v1',
  ollama_local: 'http://127.0.0.1:11434/v1',
  custom_openai: 'http://127.0.0.1:8000/v1',
};

interface Props {
  open: boolean;
  onClose: () => void;
}

const ROLE_META: Record<AgentRoleId, { title: string; subtitle: string; needsVision?: boolean }> = {
  brief_strategist: {
    title: 'Brief & Program Strategist',
    subtitle: 'Interprets lifestyle cues, plot context, and room requirements',
  },
  spatial_architect: {
    title: 'Principal Spatial Architect',
    subtitle: 'Proposes floor typologies, zoning, acoustic buffer, and mid-task edits',
  },
  code_critic: {
    title: 'Code, Vastu & Space Critic',
    subtitle: 'Audits failed engineering verifiers for closed-loop deterministic repair',
  },
  exterior_designer: {
    title: 'Exterior Facade Architect',
    subtitle: 'Composes cladding, chajja shading, louvers, mullions, and gate lighting',
  },
  interior_designer: {
    title: 'Interior & Lighting Designer',
    subtitle: 'Styles room palettes, ceilings, feature walls, cabinetry, and Kelvin warmth',
  },
  vision_analyst: {
    title: 'Vision Sketch & Moodboard Analyst',
    subtitle: 'Reads Set-of-Marks floorplans or uploaded images (Vision model recommended)',
    needsVision: true,
  },
  value_engineer: {
    title: 'Value Engineering & BOQ Auditor',
    subtitle: 'Recommends finish swaps to align facade/interiors with budget & carbon targets',
  },
};

export const SettingsModal: React.FC<Props> = ({ open, onClose }) => {
  const [tab, setTab] = useState<'providers' | 'routing'>('providers');
  const [profiles, setProfiles] = useState<LLMProfileConfig[]>([]);
  const [activeProfileId, setActiveProfileId] = useState<string>('nvidia_nim');
  const [routing, setRouting] = useState<AgentRoutingConfig>({
    global_default: { profile_id: '', model_name: '' },
    role_routes: {},
  });
  const [roles, setRoles] = useState<AgentRoleId[]>([
    'brief_strategist',
    'spatial_architect',
    'code_critic',
    'exterior_designer',
    'interior_designer',
    'vision_analyst',
    'value_engineer',
  ]);
  const [selectedId, setSelectedId] = useState<string>('nvidia_nim');

  const [displayName, setDisplayName] = useState('');
  const [providerKind, setProviderKind] = useState<ProviderPresetKind>('nvidia_nim');
  const [baseUrlInput, setBaseUrlInput] = useState('');
  const [modelInput, setModelInput] = useState('');
  const [visionModelInput, setVisionModelInput] = useState('');
  const [apiKeyInput, setApiKeyInput] = useState('');
  const [allowLanInput, setAllowLanInput] = useState(false);
  const [allowHttpAuth, setAllowHttpAuth] = useState(false);
  const [creatingNew, setCreatingNew] = useState(false);
  const [newIdInput, setNewIdInput] = useState('');
  const [urlCustomized, setUrlCustomized] = useState(false);

  const [discoveredModels, setDiscoveredModels] = useState<
    Array<{ model_id: string; supports_vision?: boolean; parameter_size?: string }>
  >([]);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaModelsResponse | null>(null);
  const [probeBadge, setProbeBadge] = useState<{ ok: boolean; text: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState('');

  const syncEditorFromProfile = (p: LLMProfileConfig) => {
    setCreatingNew(false);
    setSelectedId(p.profile_id);
    setDisplayName(p.display_name);
    setProviderKind(p.provider);
    setBaseUrlInput(p.base_url);
    setModelInput(p.model_id);
    setVisionModelInput(p.vision_model_id || '');
    setApiKeyInput('');
    setAllowLanInput(p.allow_lan);
    setAllowHttpAuth(p.allow_insecure_http_auth);
    setUrlCustomized(
      Boolean(p.base_url.trim()) &&
        !Object.values(PROVIDER_PRESET_URLS).includes(p.base_url.trim())
    );
    setDiscoveredModels([]);
    setProbeBadge(null);
  };

  const loadAll = async () => {
    try {
      const [res, ol] = await Promise.all([
        api.getLlmProfiles(),
        api.discoverOllamaModels().catch(() => null),
      ]);
      setProfiles(res.profiles);
      setActiveProfileId(res.active_profile_id);
      setRouting(res.routing);
      if (res.agent_roles?.length) setRoles(res.agent_roles);
      if (ol) setOllamaStatus(ol);
      const current =
        res.profiles.find((p) => p.profile_id === selectedId) ??
        res.profiles.find((p) => p.profile_id === res.active_profile_id) ??
        res.profiles[0];
      if (current) syncEditorFromProfile(current);
    } catch (err) {
      setMsg((err as Error).message);
    }
  };

  useEffect(() => {
    if (open) {
      setMsg('');
      setProbeBadge(null);
      void loadAll();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open]);

  const selectedProfile = useMemo(
    () => profiles.find((p) => p.profile_id === selectedId) ?? null,
    [profiles, selectedId]
  );

  if (!open) return null;

  const handleSaveProfile = async (setActive = true) => {
    const pid = creatingNew
      ? newIdInput.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_')
      : selectedId;
    if (!pid) {
      setMsg('Enter a valid alphanumeric profile ID.');
      return;
    }
    setBusy(true);
    setMsg('');
    try {
      await api.saveLlmProfile({
        profile_id: pid,
        provider: providerKind,
        display_name: displayName.trim() || pid,
        base_url: baseUrlInput.trim(),
        model_id: modelInput.trim(),
        vision_model_id: visionModelInput.trim(),
        api_key: apiKeyInput.trim() ? apiKeyInput.trim() : undefined,
        set_active: setActive,
        allow_lan: allowLanInput,
        allow_insecure_http_auth: allowHttpAuth,
      });
      setApiKeyInput('');
      setCreatingNew(false);
      setSelectedId(pid);
      await loadAll();
      setMsg(`Saved "${displayName || pid}" securely (keys stored in OS Keyring / DPAPI, never logged).`);
    } catch (err) {
      setMsg((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleProbe = async () => {
    setBusy(true);
    setMsg('');
    try {
      const effectivePid = creatingNew
        ? newIdInput.trim().toLowerCase().replace(/[^a-z0-9_-]/g, '_') || 'custom_probe'
        : selectedId;
      const overrides: LLMProbeOverrides = {
        provider: providerKind,
        base_url: baseUrlInput.trim() || undefined,
        api_key: apiKeyInput.trim() || undefined,
        model_id: modelInput.trim() || undefined,
        allow_lan: allowLanInput,
        allow_insecure_http_auth: allowHttpAuth,
      };
      const pr = await api.probeLlmProfile(effectivePid, overrides);
      const details: LLMProbeResponse['model_details'] = pr.model_details?.length
        ? pr.model_details
        : pr.models.map((m) => ({ model_id: m }));
      setDiscoveredModels(details);

      if (providerKind === 'ollama_local') {
        setOllamaStatus({
          ok: pr.ok,
          online: pr.ok,
          base_url: baseUrlInput.trim() || PROVIDER_PRESET_URLS.ollama_local,
          models: details.map((d) => ({
            name: d.name || d.model_id,
            model_id: d.model_id,
            parameter_size: d.parameter_size,
            quantization: d.quantization,
            size_bytes: d.size_bytes,
            supports_vision: d.supports_vision,
          })),
          error: pr.error,
          pull_disabled: true,
        });
      }

      if (pr.ok) {
        if (!modelInput.trim() && pr.models.length > 0) {
          setModelInput(pr.models[0]);
        }
        setProbeBadge({
          ok: true,
          text:
            providerKind === 'ollama_local'
              ? `Ollama Online (${pr.latency_ms}ms) • ${pr.models.length} installed local model(s) (auto-pull strictly disabled)`
              : `Online (${pr.latency_ms}ms) • ${pr.models.length} model(s) discovered`,
        });
      } else {
        setProbeBadge({ ok: false, text: pr.error || 'Connection probe failed' });
      }
    } catch (err) {
      setProbeBadge({ ok: false, text: (err as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const handleSaveRouting = async () => {
    setBusy(true);
    setMsg('');
    try {
      const res = await api.saveLlmRouting(routing);
      setRouting(res.routing);
      setMsg('Saved 7-Role Multi-Agent Routing Matrix.');
    } catch (err) {
      setMsg((err as Error).message);
    } finally {
      setBusy(false);
    }
  };

  const handleAutoAssignAvailable = () => {
    const configured = profiles.filter(
      (p) => p.enabled && p.base_url && (p.has_api_key || p.provider === 'ollama_local' || p.allow_lan)
    );
    const preferred =
      configured.find((p) => p.profile_id === activeProfileId) ??
      configured.find((p) => p.has_api_key) ??
      configured.find((p) => p.provider === 'ollama_local') ??
      configured.find((p) => p.allow_lan);
    if (!preferred) {
      setMsg('Configure at least one cloud API key, local Ollama, or LAN server first.');
      return;
    }
    const visionCapable =
      configured.find(
        (p) => p.has_api_key && ['gemini', 'openai', 'anthropic', 'openrouter', 'nvidia_nim'].includes(p.profile_id)
      ) ?? preferred;
    const nextRoles: Record<string, { profile_id: string; model_name: string }> = {};
    roles.forEach((r) => {
      const chosen = r === 'vision_analyst' ? visionCapable : preferred;
      nextRoles[r] = {
        profile_id: chosen.profile_id,
        model_name:
          r === 'vision_analyst'
            ? chosen.vision_model_id || chosen.model_id
            : chosen.model_id,
      };
    });
    setRouting({
      global_default: { profile_id: preferred.profile_id, model_name: preferred.model_id },
      role_routes: nextRoles,
    });
    setMsg(`Assigned "${preferred.display_name}" (+ "${visionCapable.display_name}" for vision). Click Save Routing.`);
  };

  const configuredProfiles = profiles.filter(
    (p) => p.enabled && p.base_url && (p.has_api_key || p.provider === 'ollama_local' || p.allow_lan)
  );

  return (
    <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4">
      <div className="bg-slate-900 border border-slate-700 rounded-2xl max-w-3xl w-full max-h-[90vh] flex flex-col shadow-2xl overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between bg-slate-950/60">
          <div className="flex items-center gap-2.5 text-white font-semibold">
            <Cpu className="w-4 h-4 text-sky-400" />
            <span>Hybrid AI Studio — OS Keyring + Local Ollama + 7-Role Router</span>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close AI Studio settings"
            className="text-slate-400 hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="px-5 py-2.5 border-b border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-slate-900/90 text-xs">
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setTab('providers')}
              className={`px-3 py-1.5 rounded-lg font-medium flex items-center gap-1.5 cursor-pointer ${
                tab === 'providers'
                  ? 'bg-sky-500 text-white'
                  : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              <KeyRound className="w-3.5 h-3.5" /> Providers &amp; Local Ollama
            </button>
            <button
              type="button"
              onClick={() => setTab('routing')}
              className={`px-3 py-1.5 rounded-lg font-medium flex items-center gap-1.5 cursor-pointer ${
                tab === 'routing'
                  ? 'bg-sky-500 text-white'
                  : 'bg-slate-800 text-slate-300 hover:bg-slate-700'
              }`}
            >
              <Sliders className="w-3.5 h-3.5" /> 7-Role Agent Routing
            </button>
          </div>
          <div className="text-[11px] text-slate-400 flex items-center gap-1.5">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
            Active:{' '}
            <span className="text-emerald-300 font-medium">{activeProfileId || 'deterministic'}</span>
          </div>
        </div>

        <div className="p-5 overflow-y-auto space-y-4 text-xs flex-1">
          {tab === 'providers' ? (
            <>
              <div className="text-slate-400 flex flex-wrap items-center justify-between gap-2">
                <span>
                  API keys are stored exclusively in OS Keyring / Win32 DPAPI (never echoed back or logged). Local Ollama probes <strong className="text-slate-200">installed models only</strong> (never auto-pulls weights).
                </span>
                {ollamaStatus && (
                  <span
                    className={`px-2 py-0.5 rounded-full border text-[10px] ${
                      ollamaStatus.online
                        ? 'bg-emerald-950 border-emerald-700 text-emerald-300'
                        : 'bg-slate-950 border-slate-700 text-slate-400'
                    }`}
                  >
                    Ollama: {ollamaStatus.online ? `${ollamaStatus.models.length} installed` : 'Offline'}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap gap-1.5">
                {profiles.map((p) => {
                  const active = !creatingNew && selectedId === p.profile_id;
                  const isLocal = p.provider === 'ollama_local';
                  return (
                    <button
                      key={p.profile_id}
                      type="button"
                      onClick={() => syncEditorFromProfile(p)}
                      className={`px-2.5 py-1.5 rounded-lg border flex items-center gap-1.5 cursor-pointer ${
                        active
                          ? 'bg-sky-500/20 border-sky-400 text-sky-200 font-medium'
                          : 'bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      {isLocal ? (
                        <Wifi className="w-3 h-3 text-emerald-400" />
                      ) : p.has_api_key ? (
                        <Check className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <KeyRound className="w-3 h-3 text-slate-500" />
                      )}
                      <span>{p.display_name}</span>
                      {activeProfileId === p.profile_id && (
                        <span className="text-[9px] px-1 py-0.5 rounded bg-emerald-950 text-emerald-300 border border-emerald-700">
                          ACTIVE
                        </span>
                      )}
                    </button>
                  );
                })}
                <button
                  type="button"
                  onClick={() => {
                    setCreatingNew(true);
                    setNewIdInput('');
                    setDisplayName('Custom OpenAI Endpoint');
                    setProviderKind('custom_openai');
                    setBaseUrlInput(PROVIDER_PRESET_URLS.custom_openai);
                    setUrlCustomized(false);
                    setModelInput('');
                    setVisionModelInput('');
                    setApiKeyInput('');
                    setAllowLanInput(true);
                    setAllowHttpAuth(false);
                    setDiscoveredModels([]);
                    setProbeBadge(null);
                  }}
                  className={`px-2.5 py-1.5 rounded-lg border border-dashed flex items-center gap-1 cursor-pointer ${
                    creatingNew
                      ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                      : 'border-slate-700 text-slate-400 hover:text-white'
                  }`}
                >
                  <Plus className="w-3 h-3" /> Add Custom Profile
                </button>
              </div>

              <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-3">
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {creatingNew && (
                    <div>
                      <label className="text-[11px] text-slate-400 block mb-1">Profile ID</label>
                      <input
                        value={newIdInput}
                        onChange={(e) => setNewIdInput(e.target.value)}
                        placeholder="e.g. my_vllm_server"
                        className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                      />
                    </div>
                  )}
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">Display Name</label>
                    <input
                      value={displayName}
                      onChange={(e) => setDisplayName(e.target.value)}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">Provider Preset</label>
                    <select
                      value={providerKind}
                      onChange={(e) => {
                        const nextKind = e.target.value as ProviderPresetKind;
                        setProviderKind(nextKind);
                        const trimmed = baseUrlInput.trim();
                        const isKnownPreset = Object.values(PROVIDER_PRESET_URLS).includes(trimmed);
                        if (!urlCustomized || !trimmed || isKnownPreset) {
                          setBaseUrlInput(PROVIDER_PRESET_URLS[nextKind]);
                          setUrlCustomized(false);
                        }
                      }}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                    >
                      <option value="nvidia_nim">NVIDIA NIM</option>
                      <option value="openrouter">OpenRouter</option>
                      <option value="openai">OpenAI</option>
                      <option value="gemini">Google Gemini</option>
                      <option value="anthropic">Anthropic Claude</option>
                      <option value="ollama_local">Local Ollama (Installed Only)</option>
                      <option value="custom_openai">Custom OpenAI-Compatible</option>
                    </select>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">Endpoint Base URL</label>
                    <input
                      value={baseUrlInput}
                      onChange={(e) => {
                        const val = e.target.value;
                        setBaseUrlInput(val);
                        const trimmed = val.trim();
                        if (!trimmed || Object.values(PROVIDER_PRESET_URLS).includes(trimmed)) {
                          setUrlCustomized(false);
                        } else {
                          setUrlCustomized(true);
                        }
                      }}
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono text-[11px]"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">
                      Default Model ID{' '}
                      {discoveredModels.length > 0 && (
                        <span className="text-sky-400">({discoveredModels.length} found)</span>
                      )}
                    </label>
                    <div className="flex gap-1.5">
                      <input
                        value={modelInput}
                        onChange={(e) => setModelInput(e.target.value)}
                        placeholder="e.g. meta/llama-3.3-70b-instruct"
                        className="flex-1 bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono text-[11px]"
                      />
                      {discoveredModels.length > 0 && (
                        <select
                          value={discoveredModels.some((m) => m.model_id === modelInput) ? modelInput : ''}
                          onChange={(e) => {
                            if (e.target.value) setModelInput(e.target.value);
                          }}
                          className="max-w-[165px] bg-slate-900 border border-sky-700 rounded-lg px-2 py-1.5 text-sky-200 text-[11px]"
                        >
                          <option value="">Pick discovered...</option>
                          {discoveredModels.map((m) => (
                            <option key={m.model_id} value={m.model_id}>
                              {m.model_id} {m.supports_vision ? '[Vision]' : ''}
                            </option>
                          ))}
                        </select>
                      )}
                    </div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">
                      API Key (OS Keyring / DPAPI){' '}
                      {selectedProfile?.has_api_key && (
                        <span className="text-emerald-400">• Configured (leave blank to keep)</span>
                      )}
                    </label>
                    <input
                      type="password"
                      value={apiKeyInput}
                      onChange={(e) => setApiKeyInput(e.target.value)}
                      placeholder={
                        providerKind === 'ollama_local'
                          ? 'Not needed for local Ollama'
                          : 'Paste API key...'
                      }
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-slate-400 block mb-1">
                      Vision Model ID (Optional)
                    </label>
                    <input
                      value={visionModelInput}
                      onChange={(e) => setVisionModelInput(e.target.value)}
                      placeholder="e.g. meta/llama-3.2-90b-vision-instruct"
                      className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white font-mono text-[11px]"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap items-center gap-4 pt-1 text-[11px] text-slate-300">
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={allowLanInput}
                      onChange={(e) => setAllowLanInput(e.target.checked)}
                    />
                    <span>Allow Private LAN IP</span>
                  </label>
                  <label className="flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={allowHttpAuth}
                      onChange={(e) => setAllowHttpAuth(e.target.checked)}
                    />
                    <span>Allow Plaintext HTTP Auth (Local/LAN only)</span>
                  </label>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-800">
                  <button
                    type="button"
                    disabled={busy}
                    onClick={handleProbe}
                    className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 flex items-center gap-1.5 cursor-pointer"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${busy ? 'animate-spin' : ''}`} />
                    {providerKind === 'ollama_local'
                      ? 'Scan Installed Ollama Models'
                      : 'Probe & Discover Models'}
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleSaveProfile(true)}
                    className="px-3.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white font-medium cursor-pointer"
                  >
                    Save &amp; Set Active
                  </button>
                </div>

                {probeBadge && (
                  <div
                    className={`rounded-lg px-3 py-2 flex items-center justify-between text-[11px] border ${
                      probeBadge.ok
                        ? 'bg-emerald-950/60 border-emerald-700 text-emerald-200'
                        : 'bg-rose-950/60 border-rose-800 text-rose-200'
                    }`}
                  >
                    <span>{probeBadge.text}</span>
                    {probeBadge.ok && (
                      <span className="flex items-center gap-1 text-slate-300">
                        <Eye className="w-3 h-3 text-sky-400" /> Verified
                      </span>
                    )}
                  </div>
                )}
              </div>
            </>
          ) : (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-slate-400 max-w-lg">
                  Assign any configured cloud BYOK or installed local Ollama model independently to each of the 7 StudioCrew roles.
                </p>
                <button
                  type="button"
                  onClick={handleAutoAssignAvailable}
                  className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-sky-300 font-medium cursor-pointer"
                >
                  Auto-Assign Available
                </button>
              </div>

              <div className="bg-slate-950 border border-slate-800 rounded-xl divide-y divide-slate-800">
                {roles.map((roleId) => {
                  const meta = ROLE_META[roleId] ?? { title: roleId, subtitle: '' };
                  const route = routing.role_routes[roleId] ?? { profile_id: '', model_name: '' };
                  const boundProf = profiles.find((p) => p.profile_id === route.profile_id);
                  return (
                    <div key={roleId} className="p-3 grid grid-cols-1 md:grid-cols-12 gap-2.5 items-center">
                      <div className="md:col-span-5">
                        <div className="font-medium text-slate-100 flex items-center gap-1.5">
                          <span>{meta.title}</span>
                          {meta.needsVision && (
                            <span className="text-[9px] px-1.5 py-0.5 rounded bg-indigo-950 border border-indigo-700 text-indigo-300">
                              VISION
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-slate-400">{meta.subtitle}</div>
                      </div>
                      <div className="md:col-span-4">
                        <select
                          value={route.profile_id}
                          onChange={(e) =>
                            setRouting((prev) => ({
                              ...prev,
                              role_routes: {
                                ...prev.role_routes,
                                [roleId]: { profile_id: e.target.value, model_name: '' },
                              },
                            }))
                          }
                          className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-white text-[11px]"
                        >
                          <option value="">Use Global Default ({activeProfileId})</option>
                          {configuredProfiles.map((p) => (
                            <option key={p.profile_id} value={p.profile_id}>
                              {p.display_name}
                            </option>
                          ))}
                        </select>
                      </div>
                      <div className="md:col-span-3">
                        <input
                          value={route.model_name}
                          disabled={!route.profile_id}
                          onChange={(e) =>
                            setRouting((prev) => ({
                              ...prev,
                              role_routes: {
                                ...prev.role_routes,
                                [roleId]: { ...route, model_name: e.target.value },
                              },
                            }))
                          }
                          placeholder={boundProf?.model_id || 'Default model'}
                          className="w-full bg-slate-900 border border-slate-700 disabled:opacity-50 rounded-lg px-2.5 py-1.5 text-white font-mono text-[11px]"
                        />
                      </div>
                    </div>
                  );
                })}
              </div>

              <div className="flex justify-end">
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleSaveRouting}
                  className="px-4 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white font-medium cursor-pointer"
                >
                  Save 7-Role Routing
                </button>
              </div>
            </div>
          )}

          {msg && (
            <div className="text-xs rounded-lg px-3 py-2 bg-slate-800/80 border border-slate-700 text-emerald-300">
              {msg}
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
