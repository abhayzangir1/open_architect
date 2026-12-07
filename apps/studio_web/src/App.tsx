import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Building2,
  Compass,
  FileOutput,
  FolderOpen,
  GitBranch,
  GitMerge,
  Grid,
  KeyRound,
  LayoutGrid,
  MessageSquare,
  Palette,
  Plus,
  Redo2,
  RefreshCw,
  Sliders,
  Sparkles,
  Undo2,
  X,
} from 'lucide-react';
import { api, ApiError, configureBackend } from './api/client';
import { PlanCanvas2D } from './canvas2d/PlanCanvas2D';
import { ArchitectChat } from './chat/ArchitectChat';
import { SettingsModal } from './hud/SettingsModal';
import {
  consumeLaunchFile,
  getBackendStatus,
  isDesktopApp,
  openLogsFolder,
  pickLocalFile,
  readLocalPathAsFile,
  restartDesktopBackend,
  saveExportBytes,
  subscribeDesktopEvents,
} from './platform/desktop';
import { Stage1SiteWizard } from './stages/Stage1SiteWizard';
import { Stage2OptionsRail } from './stages/Stage2OptionsRail';
import { Stage5DesignStudio } from './stages/Stage5DesignStudio';
import { Stage5DocsAndCost } from './stages/Stage5DocsAndCost';
import type {
  AuditResponse,
  BranchSummary,
  ChatMessage,
  DesignConcept,
  ProjectSummary,
  RealizedBIM,
  StudioStage,
  UnitSystem,
  VerifierReport,
} from './types';
import { BuildingViewport3D } from './viewport3d/BuildingViewport3D';

export function App() {
  const [engineStatus, setEngineStatus] = useState<'booting' | 'ready' | 'error'>(() =>
    isDesktopApp() ? 'booting' : 'ready'
  );
  const [engineError, setEngineError] = useState<string | null>(null);
  const [stateHydrated, setStateHydrated] = useState(false);

  const [projects, setProjects] = useState<ProjectSummary[]>([]);
  const [activeProjectId, setActiveProjectId] = useState<string>('studio_default');
  const [activeBranchId, setActiveBranchId] = useState<string>('main');
  const [branches, setBranches] = useState<Record<string, BranchSummary>>({});
  const [bim, setBim] = useState<RealizedBIM | null>(null);
  const [verifiers, setVerifiers] = useState<VerifierReport[]>([]);
  const [audit, setAudit] = useState<AuditResponse | null>(null);

  const [concepts, setConcepts] = useState<DesignConcept[]>([]);
  const [recommendedConceptId, setRecommendedConceptId] = useState<string>('');
  const [appliedConceptId, setAppliedConceptId] = useState<string | null>(null);

  const [stage, setStage] = useState<StudioStage>('plan2d');
  const [studioMode, setStudioMode] = useState(true);
  const [floorIndex, setFloorIndex] = useState(0);
  const [unitSystem, setUnitSystem] = useState<UnitSystem>('metric');
  const [activeTypology, setActiveTypology] = useState<string>('residential');
  const [activeBhk, setActiveBhk] = useState<number>(3);
  const [lastRenderPng, setLastRenderPng] = useState<Uint8Array | null>(null);

  const [chat, setChat] = useState<ChatMessage[]>([]);
  const [draftPrompt, setDraftPrompt] = useState('');
  const [promptStreamStatus, setPromptStreamStatus] = useState<string[]>([]);
  const promptAbortRef = useRef<AbortController | null>(null);

  const [isBusy, setIsBusy] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [chatPinnedOpen, setChatPinnedOpen] = useState(false);
  const [mobileChatOpen, setMobileChatOpen] = useState(false);
  const [errorBanner, setErrorBanner] = useState<{ message: string; suggestions?: string[] } | null>(
    null
  );
  const openFileInputRef = useRef<HTMLInputElement>(null);

  const loadChatHistory = useCallback(async (projectId?: string) => {
    try {
      const res = await api.getChatHistory(projectId);
      const rows = (res.messages ?? []).map((m) => ({
        role: (m.role === 'user' ? 'user' : 'assistant') as 'user' | 'assistant',
        content: m.content,
        created_at: m.created_at,
      }));
      setChat(rows);
    } catch {
      // Preserve existing chat state if endpoint unreachable
    }
  }, []);

  const refreshAllState = useCallback(async (branchOverride?: string) => {
    const [projRes, branchRes, stateRes, verRes, audRes] = await Promise.all([
      api.listProjects(),
      api.listBranches(),
      api.getState(branchOverride),
      api.getVerifiers(branchOverride),
      api.getAudit(branchOverride).catch(() => null),
    ]);
    setProjects(projRes.projects);
    setActiveProjectId(stateRes.project_id ?? projRes.active_project_id);
    setActiveBranchId(stateRes.branch_id ?? branchRes.active_branch_id);
    setBranches(branchRes.branches);
    setBim(stateRes);
    setVerifiers(verRes.reports);
    setAudit(audRes);
    if (stateRes.site?.unit_system) {
      setUnitSystem(stateRes.site.unit_system);
    }
    const spaceList = Object.values(stateRes.spaces ?? {});
    if (spaceList.length > 0) {
      if (spaceList.some((sp) => sp.room_type === 'cafe')) {
        setActiveTypology('cafe');
      } else if (
        spaceList.some((sp) => ['office', 'conference', 'reception'].includes(sp.room_type))
      ) {
        setActiveTypology('office');
      } else {
        setActiveTypology('residential');
        const beds = spaceList.filter(
          (sp) => sp.room_type === 'master_bedroom' || sp.room_type === 'bedroom'
        ).length;
        if (beds >= 1) setActiveBhk(beds);
      }
    }
    return stateRes;
  }, []);

  const handleApiError = useCallback(
    (err: unknown) => {
      if (err instanceof Error && err.name === 'AbortError') return;
      if (err instanceof ApiError) {
        const d = err.detail as { message?: string; suggestions?: string[] } | string;
        if (err.status === 409) {
          setErrorBanner({
            message:
              (typeof d === 'object' && d !== null ? d.message : String(d)) ||
              'Revision conflict (409). Reloaded the latest revision.',
            suggestions: ['Review the updated floor plan before applying your edit again.'],
          });
          void refreshAllState().catch(() => {});
          return;
        }
        if (typeof d === 'object' && d !== null) {
          setErrorBanner({ message: d.message ?? err.message, suggestions: d.suggestions });
        } else {
          setErrorBanner({ message: String(d || err.message) });
        }
      } else {
        setErrorBanner({ message: (err as Error).message });
      }
    },
    [refreshAllState]
  );

  const handleOpenExternalFile = useCallback(
    async (file: File, referenceWidthM?: number) => {
      const lname = file.name.toLowerCase();
      setIsBusy(true);
      setErrorBanner(null);
      try {
        if (lname.endsWith('.archproj')) {
          const imp = await api.importArchproj(file);
          await refreshAllState(imp.branch_id);
          await loadChatHistory(imp.project_id);
          setFloorIndex(0);
          setStage('plan2d');
        } else if (/\.(png|jpe?g|webp|pdf|dxf|ifc|glb|gltf|obj|stl)$/i.test(lname)) {
          const out = await api.ingestFile(file, referenceWidthM, activeBranchId);
          await refreshAllState(activeBranchId);
          setFloorIndex(0);
          setStage('plan2d');
          if (out.warnings.length > 0) {
            setErrorBanner({
              message: `Ingested ${out.source_kind}: ${out.summary}`,
              suggestions: out.warnings,
            });
          }
        } else {
          throw new Error(
            `Unsupported file "${file.name}". Drop .archproj, .png/.jpg/.webp, .pdf, .dxf, .ifc, .glb, .obj, or .stl.`
          );
        }
      } catch (err) {
        handleApiError(err);
      } finally {
        setIsBusy(false);
      }
    },
    [activeBranchId, handleApiError, loadChatHistory, refreshAllState]
  );

  const bootApplication = useCallback(async () => {
    setEngineStatus(isDesktopApp() ? 'booting' : 'ready');
    setEngineError(null);
    try {
      if (isDesktopApp()) {
        const status = await getBackendStatus();
        if (!status || !status.ready) {
          setEngineStatus('error');
          setEngineError(status?.error ?? 'Desktop CAD/BIM engine failed to initialize.');
          return;
        }
        configureBackend(status.baseUrl, status.token);
      }
      setEngineStatus('ready');

      const wsRes = await api.getWorkspaceState().catch(() => ({ state: null }));
      const launchPath = await consumeLaunchFile();
      if (launchPath) {
        const file = await readLocalPathAsFile(launchPath);
        await handleOpenExternalFile(file);
        setStateHydrated(true);
        return;
      }

      const fresh = await refreshAllState();
      await loadChatHistory(fresh.project_id);
      const saved = wsRes.state as {
        stage?: StudioStage;
        floorIndex?: number;
        studioMode?: boolean;
        unitSystem?: UnitSystem;
        activeTypology?: string;
        activeBhk?: number;
        draftPrompt?: string;
      } | null;

      if (typeof saved?.draftPrompt === 'string') setDraftPrompt(saved.draftPrompt);
      if (typeof saved?.studioMode === 'boolean') setStudioMode(saved.studioMode);
      if (saved?.unitSystem === 'metric' || saved?.unitSystem === 'imperial') {
        setUnitSystem(saved.unitSystem);
      }
      if (typeof saved?.activeTypology === 'string' && saved.activeTypology) {
        setActiveTypology(saved.activeTypology);
      }
      if (typeof saved?.activeBhk === 'number' && saved.activeBhk >= 0) {
        setActiveBhk(saved.activeBhk);
      }
      if (typeof saved?.floorIndex === 'number') setFloorIndex(saved.floorIndex);
      if (saved?.stage) {
        setStage(saved.stage);
      } else if (Object.keys(fresh.spaces ?? {}).length === 0) {
        setStage('site');
      } else {
        setStage('plan2d');
      }
    } catch (err) {
      if (isDesktopApp()) {
        setEngineStatus('error');
        setEngineError((err as Error).message);
      } else {
        handleApiError(err);
      }
    } finally {
      setStateHydrated(true);
    }
  }, [handleApiError, handleOpenExternalFile, loadChatHistory, refreshAllState]);

  useEffect(() => {
    void bootApplication();
  }, [bootApplication]);

  useEffect(() => {
    if (!stateHydrated || engineStatus !== 'ready') return;
    const payload = {
      active_project_id: activeProjectId,
      active_branch_id: activeBranchId,
      stage,
      floorIndex,
      studioMode,
      unitSystem,
      activeTypology,
      activeBhk,
      draftPrompt,
    };
    const timer = window.setTimeout(() => {
      void api.saveWorkspaceState(payload).catch(() => {});
    }, 300);
    const flushState = () => {
      void api.saveWorkspaceState(payload, true).catch(() => {});
    };
    window.addEventListener('pagehide', flushState);
    window.addEventListener('beforeunload', flushState);
    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('pagehide', flushState);
      window.removeEventListener('beforeunload', flushState);
    };
  }, [
    stateHydrated,
    engineStatus,
    activeProjectId,
    activeBranchId,
    stage,
    floorIndex,
    studioMode,
    unitSystem,
    activeTypology,
    activeBhk,
    draftPrompt,
  ]);

  const activeProjectMeta = useMemo(
    () => projects.find((p) => p.project_id === activeProjectId),
    [projects, activeProjectId]
  );

  const activeProjectName = activeProjectMeta?.name ?? activeProjectId;

  const handleOpenProjectFile = useCallback(async () => {
    if (isDesktopApp()) {
      const f = await pickLocalFile(
        'Open Project Archive or Architectural File',
        'AEC Studio / CAD / BIM / Sketch',
        ['archproj', 'dxf', 'png', 'jpg', 'jpeg', 'webp', 'pdf', 'ifc', 'glb', 'obj', 'stl']
      );
      if (f) await handleOpenExternalFile(f);
      return;
    }
    openFileInputRef.current?.click();
  }, [handleOpenExternalFile]);

  const handleSaveArchproj = useCallback(async () => {
    const slug =
      activeProjectName.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') ||
      activeProjectId;
    await saveExportBytes(`${slug}.archproj`, 'Agentic AEC Project Archive', 'archproj', () =>
      api.exportArchproj(activeProjectId)
    );
  }, [activeProjectId, activeProjectName]);

  const handleUndo = useCallback(async () => {
    if (isBusy) return;
    setIsBusy(true);
    setErrorBanner(null);
    try {
      await api.undo(activeBranchId);
      await refreshAllState();
    } catch (err) {
      handleApiError(err);
    } finally {
      setIsBusy(false);
    }
  }, [activeBranchId, handleApiError, isBusy, refreshAllState]);

  const handleRedo = useCallback(async () => {
    if (isBusy) return;
    setIsBusy(true);
    setErrorBanner(null);
    try {
      await api.redo(activeBranchId);
      await refreshAllState();
    } catch (err) {
      handleApiError(err);
    } finally {
      setIsBusy(false);
    }
  }, [activeBranchId, handleApiError, isBusy, refreshAllState]);

  useEffect(() => {
    if (!isDesktopApp()) return;
    let unsub = () => {};
    void subscribeDesktopEvents({
      onMenuAction: (id) => {
        if (id === 'menu-new-project') {
          setStage('site');
        } else if (id === 'menu-open-project') {
          void handleOpenProjectFile();
        } else if (id === 'menu-save-project') {
          void handleSaveArchproj();
        } else if (id === 'menu-undo') {
          void handleUndo();
        } else if (id === 'menu-toggle-studio') {
          setStudioMode((s) => !s);
        } else if (id === 'menu-stage-2d') {
          setStage('plan2d');
        } else if (id === 'menu-stage-3d') {
          setStage('view3d');
        } else if (id === 'menu-stage-design') {
          setStage('design');
        } else if (id === 'menu-stage-docs') {
          setStage('docs');
        } else if (id === 'menu-restart-engine' || id === 'restart-engine') {
          setEngineStatus('booting');
          void restartDesktopBackend().then((st) => {
            if (st?.ready) {
              configureBackend(st.baseUrl, st.token);
              setEngineStatus('ready');
              void refreshAllState();
            } else {
              setEngineStatus('error');
              setEngineError(st?.error ?? 'Engine restart failed.');
            }
          });
        }
      },
      onOpenFile: async (path) => {
        const f = await readLocalPathAsFile(path);
        await handleOpenExternalFile(f);
      },
      onFileDrop: async (paths) => {
        const f = await readLocalPathAsFile(paths[0]);
        await handleOpenExternalFile(f);
      },
    }).then((fn) => {
      unsub = fn;
    });
    return () => unsub();
  }, [handleOpenExternalFile, handleOpenProjectFile, handleSaveArchproj, handleUndo, refreshAllState]);

  const handleRunCrewPrompt = useCallback(
    async (prompt: string) => {
      promptAbortRef.current?.abort();
      const controller = new AbortController();
      promptAbortRef.current = controller;
      setIsBusy(true);
      setErrorBanner(null);
      setChat((prev) => [
        ...prev,
        { role: 'user', content: prompt, created_at: new Date().toISOString() },
      ]);
      setPromptStreamStatus(['Dispatching prompt to 7-role StudioCrew SSE stream...']);
      try {
        let outcome;
        try {
          outcome = await api.streamDesign(activeProjectId, activeBranchId, prompt, {
            signal: controller.signal,
            onStep: (step) => {
              setPromptStreamStatus((prev) => [
                ...prev.slice(-5),
                `[${step.role}] ${step.message}`,
              ]);
            },
          });
        } catch (streamErr) {
          if ((streamErr as Error)?.name === 'AbortError') throw streamErr;
          outcome = await api.sendChat(prompt, activeBranchId);
        }
        setChat((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: outcome.reply,
            created_at: new Date().toISOString(),
            steps: outcome.steps,
          },
        ]);
        await refreshAllState(activeBranchId);
      } catch (err) {
        handleApiError(err);
      } finally {
        setPromptStreamStatus([]);
        if (promptAbortRef.current === controller) {
          promptAbortRef.current = null;
        }
        setIsBusy(false);
      }
    },
    [activeBranchId, activeProjectId, handleApiError, refreshAllState]
  );

  const fetchElevationSvg = useCallback(
    async (view: 'front' | 'right' | 'rear' | 'left' | 'section') => {
      return await api.fetchElevationSvg(view, activeBranchId);
    },
    [activeBranchId]
  );

  const codeBlockingTotal = useMemo(
    () => verifiers.reduce((acc, v) => acc + (v.blocking_count || 0), 0),
    [verifiers]
  );
  const vastuReport = verifiers.find((v) => v.verifier_name === 'vastu_daylight');
  const vastuScore = Number(vastuReport?.metrics?.vastu_score_pct ?? 85);
  const boqReport = verifiers.find((v) => v.verifier_name === 'boq_carbon_tier1');
  const romLow = Number(boqReport?.metrics?.rom_low ?? 0);
  const romHigh = Number(boqReport?.metrics?.rom_high ?? 0);
  const boqSymbol = String(boqReport?.metrics?.symbol ?? '₹');
  const boqCurrency = String(boqReport?.metrics?.currency ?? 'INR');

  if (engineStatus === 'booting') {
    return (
      <div className="h-screen w-screen flex flex-col items-center justify-center bg-slate-950 text-slate-200 gap-3">
        <Building2 className="w-10 h-10 text-sky-400 animate-pulse" />
        <div className="text-base font-semibold">Starting Open Architect Engine...</div>
        <div className="text-xs text-slate-400">
          Initializing constraint solver, physics verifiers, OpenBIM kernel &amp; SQLite CAS vault
        </div>
      </div>
    );
  }

  if (engineStatus === 'error') {
    return (
      <div className="h-screen w-screen flex flex-col items-center justify-center bg-slate-950 text-slate-200 p-6">
        <div className="max-w-lg w-full bg-slate-900 border border-rose-800 rounded-2xl p-6 space-y-4 shadow-2xl">
          <div className="flex items-center gap-3 text-rose-400">
            <AlertTriangle className="w-6 h-6 shrink-0" />
            <h1 className="text-base font-bold">Desktop CAD/BIM Engine Failed to Start</h1>
          </div>
          <pre className="text-xs bg-slate-950 border border-slate-800 rounded-lg p-3 text-rose-200 overflow-x-auto max-h-48 whitespace-pre-wrap">
            {engineError || 'Unknown startup error.'}
          </pre>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={async () => {
                setEngineStatus('booting');
                const st = await restartDesktopBackend();
                if (st?.ready) {
                  await bootApplication();
                } else {
                  setEngineStatus('error');
                  setEngineError(st?.error ?? 'Engine restart failed.');
                }
              }}
              className="px-4 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Retry Engine
            </button>
            <button
              type="button"
              onClick={() => void openLogsFolder()}
              className="px-4 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium flex items-center gap-1.5 cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" /> Open Logs Folder
            </button>
          </div>
        </div>
      </div>
    );
  }

  const levelsSorted = Object.values(bim?.levels ?? {}).sort(
    (a, b) => a.floor_index - b.floor_index
  );
  const siteSpec = bim?.site ?? {
    plot_polygon_mm: [
      [0, 0],
      [15000, 0],
      [15000, 12000],
      [0, 12000],
    ],
    frontage_edge_index: 0,
    additional_road_edges: [],
    north_angle_deg: 0,
    road_width_m: 9,
    dcr_pack_id: 'in_bbmp_res',
    num_floors: 2,
    floor_to_floor_mm: 3150,
    vastu_mode: 'advisory',
    diagonal_vastu_policy: 'align_plot',
    soil_type: 'normal',
    finish_tier: 'standard',
    currency: 'INR',
    city_index_key: 'bengaluru',
    unit_system: 'metric',
    has_stilt_parking: false,
    include_garden: true,
  };

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      <input
        ref={openFileInputRef}
        type="file"
        accept=".archproj,.dxf,.png,.jpg,.jpeg,.webp,.pdf,.ifc,.glb,.gltf,.obj,.stl"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void handleOpenExternalFile(f);
          e.target.value = '';
        }}
      />

      {/* Top Studio HUD */}
      <header className="shrink-0 bg-slate-900 border-b border-slate-800 px-3 py-1.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 shrink-0 whitespace-nowrap">
          <div className="flex items-center gap-1.5 font-bold text-sm text-white">
            <Building2 className="w-4 h-4 text-sky-400 shrink-0" />
            <span>Open Architect</span>
          </div>

          <select
            value={activeProjectId}
            onChange={async (e) => {
              const pid = e.target.value;
              if (!pid) return;
              setIsBusy(true);
              try {
                const sw = await api.switchProject(pid);
                await refreshAllState(sw.branch_id);
                await loadChatHistory(sw.project_id);
                setFloorIndex(0);
              } catch (err) {
                handleApiError(err);
              } finally {
                setIsBusy(false);
              }
            }}
            className="bg-slate-950 border border-slate-700 rounded-lg px-2 py-1 text-xs max-w-40"
            title="Switch Project"
          >
            {projects.map((p) => (
              <option key={p.project_id} value={p.project_id}>
                {p.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => setStage('site')}
            className="px-2 py-1 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-sky-300 text-xs flex items-center gap-1 cursor-pointer"
          >
            <Plus className="w-3.5 h-3.5" /> New
          </button>

          <button
            type="button"
            onClick={() => void handleOpenProjectFile()}
            className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 text-xs flex items-center gap-1 cursor-pointer"
            title="Open .archproj / .DXF / .PDF / .IFC / .GLB / Sketch"
          >
            <FolderOpen className="w-3.5 h-3.5" /> Open
          </button>

          {/* Branch Switcher + Fork + 3-Way Merge */}
          <div className="hidden md:flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg px-1.5 py-0.5 text-[11px]">
            <GitBranch className="w-3 h-3 text-emerald-400" />
            <select
              value={activeBranchId}
              onChange={async (e) => {
                const bid = e.target.value;
                setIsBusy(true);
                try {
                  await api.switchBranch(bid);
                  setActiveBranchId(bid);
                  await refreshAllState(bid);
                } catch (err) {
                  handleApiError(err);
                } finally {
                  setIsBusy(false);
                }
              }}
              className="bg-transparent text-slate-200 focus:outline-none"
              title="Active SceneDAG Branch"
            >
              {Object.keys(branches).length > 0 ? (
                Object.keys(branches).map((bid) => (
                  <option key={bid} value={bid} className="bg-slate-900">
                    {bid}
                  </option>
                ))
              ) : (
                <option value={activeBranchId}>{activeBranchId}</option>
              )}
            </select>
            <button
              type="button"
              onClick={async () => {
                const newBid = `opt_${Math.random().toString(36).slice(2, 6)}`;
                setIsBusy(true);
                try {
                  await api.createBranch(newBid, activeBranchId, true);
                  await api.switchBranch(newBid);
                  setActiveBranchId(newBid);
                  await refreshAllState(newBid);
                } catch (err) {
                  handleApiError(err);
                } finally {
                  setIsBusy(false);
                }
              }}
              className="px-1.5 py-0.5 rounded hover:bg-slate-800 text-sky-300 cursor-pointer"
              title="Fork New Branch"
            >
              +Fork
            </button>
            {activeBranchId !== 'main' && (
              <button
                type="button"
                onClick={async () => {
                  setIsBusy(true);
                  try {
                    await api.mergeBranch(activeBranchId, 'main');
                    await api.switchBranch('main');
                    setActiveBranchId('main');
                    await refreshAllState('main');
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                className="px-1.5 py-0.5 rounded hover:bg-slate-800 text-emerald-300 flex items-center gap-0.5 cursor-pointer"
                title="3-Way Merge into main"
              >
                <GitMerge className="w-3 h-3" /> Merge
              </button>
            )}
          </div>
        </div>

        {/* 6-Stage Non-Linear Tabs */}
        <nav className="flex items-center gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800 text-[11px] whitespace-nowrap">
          {(
            [
              ['site', '1. Site & Ingest', Compass],
              ['options', '2. Concepts', LayoutGrid],
              ['plan2d', '3. 2D CAD', Grid],
              ['view3d', '4. 3D BIM', Building2],
              ['design', '5. Style', Palette],
              ['docs', '6. Docs & BOQ', FileOutput],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setStage(id)}
              className={`px-2 py-1 rounded-lg flex items-center gap-1 transition cursor-pointer ${
                stage === id
                  ? 'bg-sky-500 text-white font-semibold'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              <Icon className="w-3.5 h-3.5 shrink-0" />
              {label}
            </button>
          ))}
        </nav>

        {/* Right Telemetry + Undo/Redo + Mode + Settings */}
        <div className="flex items-center gap-1.5 shrink-0 whitespace-nowrap">
          {bim && (
            <div className="hidden xl:flex items-center gap-1.5 text-[11px]">
              <span
                className={`px-2 py-0.5 rounded-full border font-medium ${
                  codeBlockingTotal === 0
                    ? 'bg-emerald-950 border-emerald-700 text-emerald-300'
                    : 'bg-rose-950 border-rose-700 text-rose-300'
                }`}
              >
                Verifiers: {codeBlockingTotal === 0 ? 'PASS' : `${codeBlockingTotal} FAIL`}
              </span>
              <span className="px-2 py-0.5 rounded-full border bg-amber-950/60 border-amber-800 text-amber-300 font-medium">
                Vastu: {vastuScore.toFixed(0)}%
              </span>
              {romHigh > 0 && (
                <span className="px-2 py-0.5 rounded-full border bg-slate-800 border-slate-700 text-emerald-300 font-mono">
                  {boqCurrency === 'INR'
                    ? `${boqSymbol}${(romLow / 100000).toFixed(1)}–${(romHigh / 100000).toFixed(1)}L`
                    : `${boqSymbol}${Math.round(romLow / 1000)}k–${boqSymbol}${Math.round(romHigh / 1000)}k`}
                </span>
              )}
            </div>
          )}

          <button
            type="button"
            disabled={isBusy}
            onClick={() => void handleUndo()}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer disabled:opacity-40"
            title="Undo"
          >
            <Undo2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            disabled={isBusy}
            onClick={() => void handleRedo()}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer disabled:opacity-40"
            title="Redo"
          >
            <Redo2 className="w-3.5 h-3.5" />
          </button>

          <button
            type="button"
            onClick={() => setUnitSystem(unitSystem === 'metric' ? 'imperial' : 'metric')}
            className="px-2 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] font-mono text-slate-300 cursor-pointer"
          >
            {unitSystem === 'metric' ? 'm / m²' : 'ft / sq.ft'}
          </button>

          <button
            type="button"
            onClick={() => setStudioMode(!studioMode)}
            className={`px-2 py-1 rounded-lg border text-xs font-medium flex items-center gap-1 cursor-pointer ${
              studioMode
                ? 'bg-amber-500/20 border-amber-400 text-amber-300'
                : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            {studioMode ? 'Studio Pro' : 'Client'}
          </button>

          {isDesktopApp() && (
            <button
              type="button"
              onClick={() => void openLogsFolder()}
              className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              title="Open Desktop Engine Logs"
            >
              <FolderOpen className="w-3.5 h-3.5" />
            </button>
          )}

          <button
            type="button"
            onClick={() => setMobileChatOpen((v) => !v)}
            className="lg:hidden px-2 py-1 rounded-lg bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-sky-300 text-xs flex items-center gap-1 cursor-pointer"
            title="Toggle StudioCrew AI Chat"
            aria-label="Toggle AI Chat Drawer"
          >
            <MessageSquare className="w-3.5 h-3.5" />
            <span>Chat</span>
          </button>

          <button
            type="button"
            onClick={() => setSettingsOpen(true)}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
            title="AI Providers, Ollama & 7-Role Routing"
          >
            <KeyRound className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Split Workspace */}
      <div className="flex-1 min-h-0 flex">
        <div className="flex-1 min-w-0 flex flex-col">
          {errorBanner && (
            <div
              role="alert"
              className="mx-3 mt-2 bg-rose-950/70 border border-rose-700/80 rounded-xl px-3.5 py-2.5 text-xs text-rose-100 flex items-start justify-between gap-3 shrink-0"
            >
              <div className="flex items-start gap-2 min-w-0">
                <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                <div className="space-y-1 min-w-0">
                  <div className="font-semibold text-rose-200">{errorBanner.message}</div>
                  {errorBanner.suggestions && errorBanner.suggestions.length > 0 && (
                    <ul className="list-disc list-inside text-[11px] text-rose-200/90 space-y-0.5">
                      {errorBanner.suggestions.map((s, i) => (
                        <li key={i}>{s}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
              <button
                type="button"
                onClick={() => setErrorBanner(null)}
                aria-label="Dismiss alert"
                className="p-1 rounded hover:bg-rose-900/70 text-rose-300 hover:text-white cursor-pointer shrink-0"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          )}

          {/* Floor Level Tabs */}
          {bim && (stage === 'plan2d' || stage === 'view3d' || stage === 'design') && (
            <div className="h-9 bg-slate-900/70 border-b border-slate-800 px-3 flex items-center justify-between text-xs gap-2">
              <div className="flex items-center gap-1.5">
                {levelsSorted.map((fl) => (
                  <button
                    key={fl.level_id}
                    type="button"
                    onClick={() => setFloorIndex(fl.floor_index)}
                    className={`px-2.5 py-0.5 rounded-md cursor-pointer ${
                      floorIndex === fl.floor_index
                        ? 'bg-sky-500/25 text-sky-300 border border-sky-500/40 font-medium'
                        : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    {fl.label} ({fl.level_id})
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2 text-[11px] text-slate-400">
                <span>
                  Branch <span className="text-slate-200 font-medium">{activeBranchId}</span> • Rev{' '}
                  {bim.revision_id}
                </span>
                {stage === 'design' && !chatPinnedOpen && (
                  <button
                    type="button"
                    onClick={() => setChatPinnedOpen(true)}
                    className="hidden lg:inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-sky-300 border border-slate-700 cursor-pointer"
                  >
                    <Sparkles className="w-3 h-3" /> Open AI Chat
                  </button>
                )}
              </div>
            </div>
          )}

          <div className="flex-1 min-h-0">
            {stage === 'site' && (
              <Stage1SiteWizard
                key={`${activeProjectId}_${activeBranchId}`}
                initialSite={siteSpec}
                initialName={activeProjectName}
                initialTypology={activeTypology}
                initialBhk={activeBhk}
                isBusy={isBusy}
                onIngestFile={handleOpenExternalFile}
                onError={handleApiError}
                onGenerate={async (payload) => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    setActiveTypology(payload.typology);
                    setActiveBhk(payload.bhk);
                    let targetBid = activeBranchId;
                    if (payload.name && payload.name !== activeProjectName) {
                      const created = await api.createProject({
                        name: payload.name,
                        typology: payload.typology,
                        bhk: payload.bhk,
                        generate: false,
                        site: {
                          ...siteSpec,
                          plot_polygon_mm: payload.plot_polygon_mm,
                          frontage_edge_index: payload.frontage_edge_index,
                          additional_road_edges: payload.additional_road_edges,
                          north_angle_deg: payload.north_angle_deg,
                          road_width_m: payload.road_width_m,
                          has_stilt_parking: payload.has_stilt_parking,
                          dcr_pack_id: payload.dcr_pack_id,
                          custom_bylaws: payload.custom_bylaws,
                          num_floors: payload.num_floors,
                          vastu_mode: payload.vastu_mode,
                          finish_tier: payload.finish_tier,
                          currency: payload.currency,
                          city_index_key: payload.city_index_key,
                          soil_type: payload.soil_type,
                          target_budget: payload.target_budget,
                          include_garden: payload.include_garden,
                          unit_system: payload.unit_system,
                        },
                      });
                      targetBid = created.branch_id;
                      setChat([]);
                    }
                    await api.generate({ ...payload, branch_id: targetBid });
                    await refreshAllState(targetBid);
                    setFloorIndex(0);
                    setStage('plan2d');
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
              />
            )}

            {stage === 'options' && (
              <Stage2OptionsRail
                concepts={concepts}
                recommendedId={recommendedConceptId}
                appliedConceptId={appliedConceptId}
                site={siteSpec}
                bim={bim}
                isBusy={isBusy}
                onGenerateConcepts={async () => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    const comp = await api.generateConcepts(activeBhk, activeTypology);
                    setConcepts(comp.concepts);
                    setRecommendedConceptId(comp.recommended_id);
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onApplyConcept={async (cid) => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    await api.applyConcept(cid, activeBranchId);
                    setAppliedConceptId(cid);
                    await refreshAllState(activeBranchId);
                    setFloorIndex(0);
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onProceedTo2D={() => setStage('plan2d')}
              />
            )}

            {stage === 'plan2d' && bim && (
              <PlanCanvas2D
                site={siteSpec}
                bim={bim}
                floorIndex={floorIndex}
                studioMode={studioMode}
                unitSystem={unitSystem}
                fetchElevationSvg={fetchElevationSvg}
                onWallDrag={async (wallId, dxMm, dyMm) => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    await api.moveWall({
                      wall_id: wallId,
                      dx_mm: dxMm,
                      dy_mm: dyMm,
                      floor_index: floorIndex,
                      branch_id: activeBranchId,
                      expected_rev_sha256: bim.rev_sha256,
                      expected_revision_id: bim.revision_id,
                    });
                    await refreshAllState();
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onTogglePinRoom={async (roomId, pinned) => {
                  setIsBusy(true);
                  try {
                    await api.togglePin({
                      target_id: roomId,
                      pinned,
                      branch_id: activeBranchId,
                    });
                    await refreshAllState();
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onOpeningAction={async (payload) => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    await api.editOpening({ ...payload, branch_id: activeBranchId });
                    await refreshAllState();
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onInsertRoom={async (roomType, label, areaSqm) => {
                  setIsBusy(true);
                  setErrorBanner(null);
                  try {
                    await api.patchDesign({
                      op: 'insert_room',
                      level_id: levelsSorted.find((l) => l.floor_index === floorIndex)?.level_id ?? 'L0',
                      branch_id: activeBranchId,
                      expected_rev_sha256: bim.rev_sha256,
                      payload: {
                        room_type: roomType,
                        label,
                        floor_index: floorIndex,
                        target_area_sqm: areaSqm,
                      },
                    });
                    await refreshAllState();
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onMoveFurniture={async (itemId, dxMm, dyMm) => {
                  setIsBusy(true);
                  try {
                    await api.moveFurniture({
                      item_id: itemId,
                      dx_mm: dxMm,
                      dy_mm: dyMm,
                      branch_id: activeBranchId,
                    });
                    await refreshAllState(activeBranchId);
                  } catch (err) {
                    handleApiError(err);
                  } finally {
                    setIsBusy(false);
                  }
                }}
                onConvertSketch={async (file) => {
                  await handleOpenExternalFile(file);
                }}
              />
            )}

            {(stage === 'view3d' || stage === 'design') && bim && (
              <div className="h-full w-full flex min-h-0">
                <div className="flex-1 min-w-0 h-full">
                  <BuildingViewport3D
                    projectId={activeProjectId}
                    branchId={activeBranchId}
                    site={siteSpec}
                    bim={bim}
                    activeFloorIndex={floorIndex}
                    onExportGlb={() => {
                      const slug =
                        activeProjectName
                          .toLowerCase()
                          .replace(/[^a-z0-9]+/g, '_')
                          .replace(/^_|_$/g, '') || activeProjectId;
                      void saveExportBytes(
                        `${slug}_${activeBranchId}.glb`,
                        'Rich Architectural glTF Binary',
                        'glb',
                        () => api.fetchExportBytes('glb', activeBranchId)
                      );
                    }}
                    onExportPng={(pngBytes) => {
                      setLastRenderPng(pngBytes);
                      const slug =
                        activeProjectName
                          .toLowerCase()
                          .replace(/[^a-z0-9]+/g, '_')
                          .replace(/^_|_$/g, '') || activeProjectId;
                      void saveExportBytes(
                        `${slug}_${activeBranchId}_render.png`,
                        'High-Res 3D Architectural Render',
                        'png',
                        async () => pngBytes
                      );
                    }}
                  />
                </div>
                {stage === 'design' && (
                  <Stage5DesignStudio
                    projectId={activeProjectId}
                    branchId={activeBranchId}
                    bim={bim}
                    studioMode={studioMode}
                    onRefreshState={async () => {
                      await refreshAllState();
                    }}
                    onRunCrewPrompt={handleRunCrewPrompt}
                    onError={handleApiError}
                    onBusyChange={setIsBusy}
                  />
                )}
              </div>
            )}

            {stage === 'docs' && bim && (
              <Stage5DocsAndCost
                projectId={activeProjectId}
                projectName={activeProjectName}
                branchId={activeBranchId}
                bim={bim}
                verifiers={verifiers}
                audit={audit}
                studioMode={studioMode}
                lastRenderPng={lastRenderPng}
                onRefreshVerifiers={async () => {
                  await refreshAllState();
                }}
                onJumpTo3D={() => setStage('view3d')}
              />
            )}
          </div>
        </div>

        {(stage !== 'design' || chatPinnedOpen) && (
          <aside className="w-80 shrink-0 hidden lg:flex flex-col relative">
            {stage === 'design' && (
              <button
                type="button"
                onClick={() => setChatPinnedOpen(false)}
                className="absolute top-2.5 right-10 z-20 text-[10px] px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 cursor-pointer"
              >
                Collapse
              </button>
            )}
            <ArchitectChat
              chat={chat}
              bim={bim}
              isBusy={isBusy}
              streamStatus={promptStreamStatus}
              draftInput={draftPrompt}
              onDraftInputChange={setDraftPrompt}
              errorBanner={errorBanner}
              onCancelPrompt={() => promptAbortRef.current?.abort()}
              onSendPrompt={handleRunCrewPrompt}
            />
          </aside>
        )}

        {mobileChatOpen && (
          <div className="fixed inset-0 z-40 lg:hidden flex justify-end bg-black/60">
            <div className="w-full max-w-sm h-full flex flex-col shadow-2xl">
              <ArchitectChat
                chat={chat}
                bim={bim}
                isBusy={isBusy}
                streamStatus={promptStreamStatus}
                draftInput={draftPrompt}
                onDraftInputChange={setDraftPrompt}
                errorBanner={errorBanner}
                onCancelPrompt={() => promptAbortRef.current?.abort()}
                onSendPrompt={handleRunCrewPrompt}
                onClose={() => setMobileChatOpen(false)}
              />
            </div>
          </div>
        )}
      </div>

      <SettingsModal open={settingsOpen} onClose={() => setSettingsOpen(false)} />
    </div>
  );
}

export default App;
