import type {
  AgentRoutingConfig,
  AuditResponse,
  BcfTopic,
  BranchSummary,
  ChatMessageRow,
  ClientIntakeResult,
  ConceptComparison,
  ConnectorRunResult,
  ConnectorStatus,
  CustomBylawParams,
  IngestResult,
  LLMProbeOverrides,
  LLMProbeResponse,
  LLMProfilesResponse,
  OllamaModelsResponse,
  ProjectSummary,
  ProviderPresetKind,
  RealizedBIM,
  SiteSpec,
  Tier2Job,
  UnitSystem,
  VerifierReport,
} from '../types';

export class ApiError extends Error {
  status: number;
  detail: unknown;

  constructor(message: string, status: number, detail: unknown) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

let _apiBaseUrl = '';
let _apiSessionToken = '';

export function configureBackend(baseUrl: string, token: string): void {
  _apiBaseUrl = baseUrl.replace(/\/+$/, '');
  _apiSessionToken = token;
}

export function buildUrl(path: string): string {
  if (/^https?:\/\//.test(path)) return path;
  return `${_apiBaseUrl}${path}`;
}

function buildHeaders(extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (_apiSessionToken) {
    headers.set('X-Architect-Token', _apiSessionToken);
    headers.set('Authorization', `Bearer ${_apiSessionToken}`);
  }
  return headers;
}

async function rawFetch(url: string, init?: RequestInit): Promise<Response> {
  const resp = await fetch(buildUrl(url), {
    ...init,
    headers: buildHeaders(init?.headers),
  });
  if (!resp.ok) {
    let payload: unknown = null;
    try {
      payload = await resp.json();
    } catch {
      payload = await resp.text();
    }
    const detail = (payload as { detail?: unknown })?.detail ?? payload;
    const msg =
      typeof detail === 'string'
        ? detail
        : (detail as { message?: string; error?: string })?.message ??
          (detail as { error?: string })?.error ??
          (payload as { error?: string })?.error ??
          `HTTP ${resp.status}`;
    throw new ApiError(msg, resp.status, detail);
  }
  return resp;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await rawFetch(url, init);
  return (await resp.json()) as T;
}

export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const s = String(reader.result ?? '');
      resolve(s.includes(',') ? s.split(',')[1] : s);
    };
    reader.onerror = () => reject(reader.error ?? new Error('Failed reading file'));
    reader.readAsDataURL(file);
  });
}

export interface StreamDesignOutcome {
  ok: boolean;
  mode: string;
  reply: string;
  rev_sha256: string;
  verifiers_passed: boolean;
  tier2_jobs?: Array<{ job_id: string; engine: string; status: string; deck_path?: string }>;
  steps?: Array<{ role: string; status: string; message: string; duration_ms: number }>;
}

export const api = {
  getHealth: () =>
    request<{ status: string; version: string; project_id: string; branch_id: string; desktop_auth: boolean }>(
      '/api/health'
    ),

  getState: (branchId?: string) =>
    request<RealizedBIM>(branchId ? `/api/state?branch_id=${encodeURIComponent(branchId)}` : '/api/state'),

  getVerifiers: (branchId?: string) =>
    request<{ branch_id?: string; reports: VerifierReport[] }>(
      branchId ? `/api/verifiers?branch_id=${encodeURIComponent(branchId)}` : '/api/verifiers'
    ),

  getAudit: (branchId?: string) =>
    request<AuditResponse>(
      branchId ? `/api/audit?branch_id=${encodeURIComponent(branchId)}` : '/api/audit'
    ),

  fetchModelGlb: async (branchId?: string): Promise<Uint8Array> => {
    const url = branchId
      ? `/api/model.glb?branch_id=${encodeURIComponent(branchId)}`
      : '/api/model.glb';
    const resp = await rawFetch(url);
    return new Uint8Array(await resp.arrayBuffer());
  },

  getWorkspaceState: () =>
    request<{ state: Record<string, unknown> | null }>('/api/workspace-state'),

  saveWorkspaceState: (state: Record<string, unknown>, keepalive = false) =>
    request<{ ok: boolean; state: Record<string, unknown> }>('/api/workspace-state', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(state),
      keepalive,
    }),

  listProjects: () =>
    request<{ active_project_id: string; active_branch_id: string; projects: ProjectSummary[] }>(
      '/api/projects'
    ),

  switchProject: (projectId: string) =>
    request<{ ok: boolean; project_id: string; branch_id: string; rev_sha256: string }>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'switch', project_id: projectId }),
    }),

  createProject: (payload: {
    name: string;
    site: SiteSpec;
    typology?: string;
    bhk?: number;
    generate?: boolean;
  }) =>
    request<{ ok: boolean; project_id: string; branch_id: string; rev_sha256: string }>('/api/projects', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'create', ...payload }),
    }),

  exportArchproj: async (projectId: string): Promise<Uint8Array> => {
    const resp = await rawFetch(`/api/projects/${encodeURIComponent(projectId)}/export.archproj`);
    return new Uint8Array(await resp.arrayBuffer());
  },

  importArchproj: async (file: File): Promise<{ ok: boolean; project_id: string; branch_id: string }> => {
    const data_b64 = await fileToBase64(file);
    return request<{ ok: boolean; project_id: string; branch_id: string }>('/api/projects/import.archproj', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data_b64, activate: true }),
    });
  },

  parseBrief: (prompt: string, lockPlotGeometry = false) =>
    request<ClientIntakeResult>('/api/parse-brief', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, lock_plot_geometry: lockPlotGeometry }),
    }),

  generate: (payload: {
    plot_width_m: number;
    plot_depth_m: number;
    plot_polygon_mm?: [number, number][];
    frontage_edge_index?: number;
    additional_road_edges?: number[];
    north_angle_deg?: number;
    road_width_m?: number;
    has_stilt_parking?: boolean;
    include_garden?: boolean;
    unit_system?: UnitSystem;
    dcr_pack_id: string;
    custom_bylaws?: CustomBylawParams | null;
    num_floors: number;
    bhk: number;
    typology: string;
    double_height?: boolean;
    curved_bay?: boolean;
    include_courtyard?: boolean;
    include_study?: boolean;
    theme_id?: string;
    vastu_mode?: string;
    finish_tier?: string;
    currency?: string;
    city_index_key?: string;
    soil_type?: string;
    target_budget?: number | null;
    branch_id?: string;
  }) =>
    request<{
      ok: boolean;
      branch_id?: string;
      rev_sha256: string;
      revision_id: number;
      space_count: number;
      wall_count: number;
      slab_voids: number;
    }>('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  ingestFile: async (
    file: File,
    referenceWidthM?: number,
    branchId?: string
  ): Promise<IngestResult> => {
    const data_b64 = await fileToBase64(file);
    return request<IngestResult>('/api/ingest', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        filename: file.name,
        data_b64,
        reference_width_m: referenceWidthM,
        ...(branchId ? { branch_id: branchId } : {}),
      }),
    });
  },

  generateConcepts: (bhk = 3, typology = 'residential') =>
    request<ConceptComparison>('/api/concepts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ bhk, typology }),
    }),

  applyConcept: (conceptId: string, branchId?: string) =>
    request<{ ok: boolean; branch_id?: string; concept_id: string; rev_sha256: string }>(
      '/api/concepts/apply',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          concept_id: conceptId,
          ...(branchId ? { branch_id: branchId } : {}),
        }),
      }
    ),

  getChatHistory: (projectId?: string) =>
    request<{ ok: boolean; project_id: string; messages: ChatMessageRow[] }>(
      projectId ? `/api/chat?project_id=${encodeURIComponent(projectId)}` : '/api/chat'
    ),

  sendChat: (prompt: string, branchId?: string) =>
    request<StreamDesignOutcome>('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        ...(branchId ? { branch_id: branchId } : {}),
      }),
    }),

  streamDesign: async (
    projectId: string,
    branchId: string,
    prompt: string,
    opts: {
      signal?: AbortSignal;
      onStep?: (step: { role: string; status: string; message: string; duration_ms: number }) => void;
    } = {}
  ): Promise<StreamDesignOutcome> => {
    const path = `/api/projects/${encodeURIComponent(projectId)}/branches/${encodeURIComponent(branchId)}/design-stream`;
    const resp = await rawFetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: opts.signal,
      body: JSON.stringify({ prompt }),
    });
    const reader = resp.body?.getReader();
    if (!reader) {
      return await api.sendChat(prompt, branchId);
    }
    const decoder = new TextDecoder();
    let buffer = '';
    let finalOutcome: StreamDesignOutcome | null = null;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split('\n\n');
      buffer = blocks.pop() ?? '';
      for (const blk of blocks) {
        if (!blk.trim() || blk.startsWith(':')) continue;
        let evtName = 'message';
        const dataLines: string[] = [];
        for (const line of blk.split('\n')) {
          if (line.startsWith('event:')) evtName = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
        }
        const rawData = dataLines.join('\n');
        let parsed: unknown = rawData;
        try {
          parsed = rawData ? JSON.parse(rawData) : {};
        } catch {
          // keep text
        }
        if (evtName === 'step' && typeof parsed === 'object' && parsed !== null) {
          opts.onStep?.(
            parsed as { role: string; status: string; message: string; duration_ms: number }
          );
        } else if (evtName === 'cancelled') {
          throw new DOMException('Stream cancelled', 'AbortError');
        } else if (evtName === 'error') {
          const errObj = parsed as { detail?: string };
          throw new ApiError(String(errObj?.detail ?? 'Design stream error'), 500, parsed);
        } else if (evtName === 'complete') {
          finalOutcome = parsed as StreamDesignOutcome;
        }
      }
    }
    if (!finalOutcome) {
      throw new ApiError('Stream ended before completion', 500, {});
    }
    return finalOutcome;
  },

  moveWall: (payload: {
    wall_id: string;
    dx_mm: number;
    dy_mm: number;
    floor_index: number;
    branch_id?: string;
    expected_rev_sha256?: string;
    expected_revision_id?: number;
  }) =>
    request<{ ok: boolean; decision: string; rev_sha256: string; revision_id: number }>(
      '/api/edit/move_wall',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }
    ),

  moveFurniture: (payload: {
    item_id: string;
    dx_mm?: number;
    dy_mm?: number;
    x_mm?: number;
    y_mm?: number;
    branch_id?: string;
  }) =>
    request<{ ok: boolean; decision: string; rev_sha256: string }>('/api/edit/move_furniture', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  togglePin: (payload: {
    target_id: string;
    pinned: boolean;
    branch_id?: string;
    lock_mask?: string[];
  }) =>
    request<{ ok: boolean; rev_sha256: string; revision_id: number }>('/api/edit/pin', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  editOpening: (payload: {
    op: 'upsert_opening' | 'insert_opening' | 'delete_opening' | 'flip_opening_swing';
    opening_id?: string;
    wall_id?: string;
    block_id?: string;
    opening_type?: string;
    u_pos?: number;
    width_mm?: number;
    height_mm?: number;
    sill_mm?: number;
    swing_sign?: number;
    branch_id?: string;
  }) =>
    request<{ ok: boolean; rev_sha256: string; revision_id: number }>('/api/edit/opening', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  editTheme: (theme_id: string, branch_id?: string) =>
    request<{ ok: boolean; branch_id?: string; rev_sha256: string }>('/api/edit/theme', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ theme_id, ...(branch_id ? { branch_id } : {}) }),
    }),

  patchDesign: (payload: {
    op: string;
    target_id?: string;
    level_id?: string;
    branch_id?: string;
    expected_revision_id?: number;
    expected_rev_sha256?: string;
    payload?: Record<string, unknown>;
    reason?: string;
  }) =>
    request<{ ok: boolean; rev_sha256: string; revision_id: number }>('/api/edit/patch', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  undo: (branch_id?: string) =>
    request<{ ok: boolean; rev_sha256: string; revision_id: number }>('/api/edit/undo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(branch_id ? { branch_id } : {}),
    }),

  redo: (branch_id?: string) =>
    request<{ ok: boolean; rev_sha256: string; revision_id: number }>('/api/edit/redo', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(branch_id ? { branch_id } : {}),
    }),

  listBranches: () =>
    request<{ active_branch_id: string; branches: Record<string, BranchSummary> }>('/api/branches'),

  createBranch: (branch_id: string, from_branch?: string, switchToNew = false) =>
    request<{ ok: boolean; branch_id: string; active_branch_id?: string; head_rev_sha256: string }>(
      '/api/branches',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch_id, from_branch, switch: switchToNew }),
      }
    ),

  switchBranch: (branch_id: string) =>
    request<{ ok: boolean; project_id: string; branch_id: string; rev_sha256: string }>(
      '/api/branches/switch',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ branch_id }),
      }
    ),

  mergeBranch: (source_branch: string, target_branch = 'main') =>
    request<{ ok: boolean; rev_sha256: string; conflicts: string[] }>('/api/branches/merge', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source_branch, target_branch, actor_type: 'human' }),
    }),

  fetchExportBytes: async (
    fmt: 'pdf' | 'dxf' | 'ifc' | 'glb' | 'step' | 'xlsx' | 'csv' | 'bcf',
    branchId?: string
  ): Promise<Uint8Array> => {
    const qs = branchId ? `?branch_id=${encodeURIComponent(branchId)}` : '';
    const resp = await rawFetch(`/api/export/${encodeURIComponent(fmt)}${qs}`);
    return new Uint8Array(await resp.arrayBuffer());
  },

  fetchElevationSvg: async (
    view: 'front' | 'right' | 'rear' | 'left' | 'section' = 'front',
    branchId?: string
  ): Promise<string> => {
    const qs = branchId
      ? `?view=${encodeURIComponent(view)}&branch_id=${encodeURIComponent(branchId)}`
      : `?view=${encodeURIComponent(view)}`;
    const resp = await rawFetch(`/api/export/elevations_svg${qs}`);
    return await resp.text();
  },

  importBcf: async (file: File): Promise<{ ok: boolean; topics: BcfTopic[] }> => {
    const data_b64 = await fileToBase64(file);
    return request<{ ok: boolean; topics: BcfTopic[] }>('/api/import/bcf', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data_b64 }),
    });
  },

  generateTier2Decks: (
    engines?: Array<'energyplus' | 'calculix' | 'radiance' | 'contam'>,
    branchId?: string
  ) =>
    request<{ ok: boolean; branch_id?: string; jobs: Tier2Job[] }>('/api/tier2/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        ...(engines ? { engines } : {}),
        ...(branchId ? { branch_id: branchId } : {}),
      }),
    }),

  getConnectors: () =>
    request<{ ok: boolean; connectors: ConnectorStatus[] }>('/api/connectors'),

  runConnector: (
    connectorId: string,
    branchId?: string,
    params?: Record<string, unknown>
  ) =>
    request<ConnectorRunResult>('/api/connectors/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        connector_id: connectorId,
        ...(branchId ? { branch_id: branchId } : {}),
        ...(params ? { params } : {}),
      }),
    }),

  getLlmProfiles: () => request<LLMProfilesResponse>('/api/llm/profiles'),

  saveLlmProfile: (payload: {
    profile_id: string;
    provider: ProviderPresetKind;
    display_name: string;
    base_url: string;
    model_id: string;
    vision_model_id?: string;
    api_key?: string | null;
    set_active?: boolean;
    allow_lan?: boolean;
    allow_insecure_http_auth?: boolean;
  }) =>
    request<{ ok: boolean; settings: { active_profile_id: string } }>('/api/llm/profiles', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  probeLlmProfile: (profile_id: string, overrides?: LLMProbeOverrides) => {
    const body: Record<string, unknown> = { profile_id };
    if (overrides) {
      for (const [k, v] of Object.entries(overrides)) {
        if (v !== undefined) body[k] = v;
      }
    }
    return request<LLMProbeResponse>('/api/llm/probe', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  },

  discoverOllamaModels: (baseUrl?: string) =>
    request<OllamaModelsResponse>(
      baseUrl
        ? `/api/llm/ollama-models?base_url=${encodeURIComponent(baseUrl)}`
        : '/api/llm/ollama-models'
    ),

  saveLlmRouting: (routing: AgentRoutingConfig) =>
    request<{ ok: boolean; routing: AgentRoutingConfig }>('/api/llm/routing', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ routing }),
    }),
};
