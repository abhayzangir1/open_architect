import React, { useCallback, useEffect, useState } from 'react';
import {
  Download,
  AlertTriangle,
  CheckCircle2,
  FileCode2,
  FileText,
  FileSpreadsheet,
  Box,
  Archive,
  Camera,
  Cpu,
  ShieldCheck,
  RefreshCw,
  Upload,
  Plug,
  Play,
} from 'lucide-react';
import { api } from '../api/client';
import { saveExportBytes } from '../platform/desktop';
import type {
  AuditResponse,
  BcfTopic,
  BoQLineItem,
  ConnectorRunResult,
  ConnectorStatus,
  RealizedBIM,
  Tier2Job,
  VerifierReport,
} from '../types';

interface Props {
  projectId: string;
  projectName: string;
  branchId: string;
  bim: RealizedBIM;
  verifiers: VerifierReport[];
  audit: AuditResponse | null;
  studioMode: boolean;
  lastRenderPng?: Uint8Array | null;
  onRefreshVerifiers: () => Promise<void>;
  onJumpTo3D?: () => void;
}

export const Stage5DocsAndCost: React.FC<Props> = ({
  projectId,
  projectName,
  branchId,
  bim,
  verifiers,
  audit,
  studioMode,
  lastRenderPng,
  onRefreshVerifiers,
  onJumpTo3D,
}) => {
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [tier2Jobs, setTier2Jobs] = useState<Tier2Job[]>([]);
  const [tier2Busy, setTier2Busy] = useState(false);
  const [importedBcf, setImportedBcf] = useState<BcfTopic[]>([]);
  const [connectors, setConnectors] = useState<ConnectorStatus[]>([]);
  const [connectorsLoading, setConnectorsLoading] = useState(false);
  const [connectorBusyId, setConnectorBusyId] = useState<string | null>(null);
  const [connectorResults, setConnectorResults] = useState<Record<string, ConnectorRunResult>>({});

  const loadConnectors = useCallback(async () => {
    setConnectorsLoading(true);
    try {
      const res = await api.getConnectors();
      setConnectors(res.connectors ?? []);
    } catch (err) {
      setExportStatus(`Connector discovery failed: ${(err as Error).message}`);
    } finally {
      setConnectorsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadConnectors();
  }, [loadConnectors]);

  const handleRunConnector = async (connectorId: string) => {
    setConnectorBusyId(connectorId);
    try {
      const res = await api.runConnector(connectorId, branchId);
      setConnectorResults((prev) => ({ ...prev, [connectorId]: res }));
    } catch (err) {
      setExportStatus(`Connector '${connectorId}' failed: ${(err as Error).message}`);
    } finally {
      setConnectorBusyId(null);
    }
  };

  const safeSlug =
    projectName.toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '') || projectId;

  const boqReport = verifiers.find((v) => v.verifier_name === 'boq_carbon_tier1');
  const boqMetrics = (boqReport?.metrics ?? audit?.boq_metrics ?? bim.boq_summary ?? {}) as Record<
    string,
    unknown
  >;
  const symbol = String(boqMetrics.symbol ?? '₹');
  const currency = String(boqMetrics.currency ?? bim.site?.currency ?? 'INR');
  const finishTier = String(boqMetrics.finish_tier ?? bim.site?.finish_tier ?? 'standard');
  const builtUpSqm = Number(boqMetrics.built_up_sqm ?? 0);
  const romLow = Number(boqMetrics.rom_low ?? 0);
  const romHigh = Number(boqMetrics.rom_high ?? 0);
  const totalCost = Number(boqMetrics.estimated_cost ?? 0);
  const overheadsAmt = Number(boqMetrics.overheads_gst_contingency ?? 0);
  const embodiedCarbon = Number(boqMetrics.embodied_carbon_tco2e ?? 0);
  const lineItems = (boqMetrics.line_items as BoQLineItem[] | undefined) ?? [];
  const exclusions = (boqMetrics.exclusions as string[] | undefined) ?? [];

  const handleExport = async (
    kind: 'dxf' | 'pdf' | 'glb' | 'ifc' | 'step' | 'xlsx' | 'csv' | 'bcf',
    filterName: string,
    ext: string
  ) => {
    setExportStatus(`Preparing ${ext.toUpperCase()}...`);
    try {
      const ok = await saveExportBytes(
        `${safeSlug}_${branchId}.${ext}`,
        filterName,
        ext,
        () => api.fetchExportBytes(kind, branchId)
      );
      setExportStatus(ok ? `Saved ${ext.toUpperCase()} export.` : null);
    } catch (err) {
      setExportStatus(`Export failed: ${(err as Error).message}`);
    }
  };

  const handleExportElevationSvg = async () => {
    setExportStatus('Generating Elevation & Section SVGs...');
    try {
      const svgText = await api.fetchElevationSvg('front', branchId);
      const bytes = new TextEncoder().encode(svgText);
      const ok = await saveExportBytes(
        `${safeSlug}_${branchId}_front_elevation.svg`,
        'Architectural Elevation SVG',
        'svg',
        async () => bytes
      );
      setExportStatus(ok ? 'Saved Front Elevation SVG.' : null);
    } catch (err) {
      setExportStatus(`SVG export failed: ${(err as Error).message}`);
    }
  };

  const handleSaveArchive = async () => {
    setExportStatus('Archiving .archproj project...');
    try {
      const ok = await saveExportBytes(
        `${safeSlug}.archproj`,
        'Agentic AEC Project Archive',
        'archproj',
        () => api.exportArchproj(projectId)
      );
      setExportStatus(ok ? 'Saved portable .archproj archive.' : null);
    } catch (err) {
      setExportStatus(`Archive failed: ${(err as Error).message}`);
    }
  };

  const handleRunTier2 = async () => {
    setTier2Busy(true);
    try {
      const res = await api.generateTier2Decks(
        ['energyplus', 'calculix', 'radiance', 'contam'],
        branchId
      );
      setTier2Jobs(res.jobs);
    } catch (err) {
      setExportStatus(`Tier-2 generation failed: ${(err as Error).message}`);
    } finally {
      setTier2Busy(false);
    }
  };

  const handleImportBcf = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    try {
      const res = await api.importBcf(f);
      setImportedBcf(res.topics);
      setExportStatus(`Imported ${res.topics.length} BCF review topic(s).`);
    } catch (err) {
      setExportStatus(`BCF import failed: ${(err as Error).message}`);
    }
  };

  const eng = bim.engineering_package;

  return (
    <div className="h-full overflow-y-auto p-5 bg-slate-950 text-slate-100">
      <div className="max-w-6xl mx-auto space-y-5">
        {/* Legal Stamp + Audit Ledger + Portable Project Archive */}
        <div className="bg-rose-950/35 border border-rose-800/70 rounded-xl p-3.5 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-3 flex-1 min-w-64">
            <AlertTriangle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
            <div>
              <div className="text-xs font-bold text-rose-200 uppercase tracking-wide">
                SCHEMATIC CONCEPT ONLY — NOT FOR CONSTRUCTION OR STATUTORY SUBMISSION
              </div>
              <div className="text-xs text-rose-200/80 mt-0.5">
                Municipal sanctions, structural RCC detailing, and geotechnical foundations must be verified and stamped by a licensed Architect &amp; Structural Engineer.
              </div>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {audit && (
              <span
                className={`px-2.5 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1.5 ${
                  audit.audit_chain_valid
                    ? 'bg-emerald-950/70 border-emerald-700 text-emerald-300'
                    : 'bg-rose-950/70 border-rose-700 text-rose-300'
                }`}
              >
                <ShieldCheck className="w-3.5 h-3.5" />
                Ed25519 Ledger: {audit.audit_chain_valid ? 'VERIFIED' : 'INVALID'} ({audit.event_count} events)
              </span>
            )}
            <button
              type="button"
              onClick={handleSaveArchive}
              className="px-3 py-2 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-sky-300 flex items-center gap-1.5 cursor-pointer"
            >
              <Archive className="w-4 h-4" /> Save .archproj
            </button>
          </div>
        </div>

        {exportStatus && (
          <div className="text-xs text-sky-300 bg-sky-950/40 border border-sky-800/60 rounded-lg px-3 py-2">
            {exportStatus}
          </div>
        )}

        {/* Construction-Ready Exports Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          <button
            type="button"
            onClick={() => void handleExport('pdf', 'A3 GFC Vector PDF Set', 'pdf')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileText className="w-5 h-5 text-amber-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">A3 GFC .PDF</div>
                <div className="text-[11px] text-slate-400">Multi-sheet plates</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('dxf', '21-Layer ISO/AIA DXF', 'dxf')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileCode2 className="w-5 h-5 text-sky-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">21-Layer .DXF</div>
                <div className="text-[11px] text-slate-400">Arch + Struct + MEP</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('ifc', 'OpenBIM IFC4X3', 'ifc')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileCode2 className="w-5 h-5 text-indigo-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">OpenBIM .IFC4X3</div>
                <div className="text-[11px] text-slate-400">True voids + MEP</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('glb', 'Rich Architectural GLB', 'glb')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <Box className="w-5 h-5 text-emerald-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">Rich 3D .GLB</div>
                <div className="text-[11px] text-slate-400">Roof + furniture</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('step', 'B-Rep STEP Solid', 'step')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <Box className="w-5 h-5 text-purple-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">B-Rep .STEP</div>
                <div className="text-[11px] text-slate-400">OCCT solid kernel</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('xlsx', '6-Sheet Formula XLSX', 'xlsx')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileSpreadsheet className="w-5 h-5 text-emerald-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">Excel .XLSX</div>
                <div className="text-[11px] text-slate-400">6-sheet live BOQ</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('csv', 'Hardened BOQ CSV', 'csv')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileText className="w-5 h-5 text-teal-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">Schedule .CSV</div>
                <div className="text-[11px] text-slate-400">SoQ + Joinery</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExportElevationSvg()}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <FileCode2 className="w-5 h-5 text-cyan-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">Elevation .SVG</div>
                <div className="text-[11px] text-slate-400">Orthographic plate</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={() => void handleExport('bcf', 'BCF 3.0 Issues Archive', 'bcfzip')}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <Archive className="w-5 h-5 text-orange-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">BCF 3.0 .BCFZIP</div>
                <div className="text-[11px] text-slate-400">Review issues</div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>

          <button
            type="button"
            onClick={async () => {
              if (!lastRenderPng) {
                onJumpTo3D?.();
                return;
              }
              setExportStatus('Saving 3D Studio Render (.PNG)...');
              const ok = await saveExportBytes(
                `${safeSlug}_${branchId}_render.png`,
                'High-Res 3D Architectural Render',
                'png',
                async () => lastRenderPng
              );
              setExportStatus(ok ? 'Saved High-Res 3D .PNG Render.' : null);
            }}
            className="bg-slate-900 hover:bg-slate-800/80 border border-slate-800 rounded-xl p-3.5 flex items-center justify-between transition text-left cursor-pointer"
          >
            <div className="flex items-center gap-2.5">
              <Camera className="w-5 h-5 text-rose-400 shrink-0" />
              <div>
                <div className="text-xs font-semibold text-white">Render .PNG</div>
                <div className="text-[11px] text-slate-400">
                  {lastRenderPng ? 'Save 2× frame' : 'Open 3D view'}
                </div>
              </div>
            </div>
            <Download className="w-4 h-4 text-slate-400" />
          </button>
        </div>

        {/* Two-Tier BOQ & Carbon Summary */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white">
                Two-Tier Elemental BOQ &amp; A1–A3 Embodied Carbon ({finishTier.toUpperCase()} • {currency})
              </h3>
              <p className="text-xs text-slate-400">
                Built-Up Area: {builtUpSqm.toFixed(1)} m² ({(builtUpSqm * 10.7639).toFixed(0)} sq.ft) • Carbon: {embodiedCarbon.toFixed(2)} tCO₂e
              </p>
            </div>
            <div className="flex gap-5 text-right">
              <div>
                <div className="text-[11px] text-slate-400">Tier 1 — ROM Range</div>
                <div className="text-sm font-mono font-bold text-amber-300">
                  {symbol}
                  {romLow.toLocaleString()} – {symbol}
                  {romHigh.toLocaleString()}
                </div>
              </div>
              <div>
                <div className="text-[11px] text-slate-400">Tier 2 — SoQ Total</div>
                <div className="text-sm font-mono font-bold text-emerald-300">
                  {symbol}
                  {totalCost.toLocaleString()}
                </div>
              </div>
            </div>
          </div>

          {lineItems.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400">
                    <th className="py-2 pr-3">Code</th>
                    <th className="py-2 pr-3">Elemental Item</th>
                    <th className="py-2 pr-3 text-right">Quantity</th>
                    <th className="py-2 text-right">Amount ({currency})</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {lineItems.map((li) => (
                    <tr key={li.code}>
                      <td className="py-1.5 pr-3 font-mono text-slate-400">{li.code}</td>
                      <td className="py-1.5 pr-3 text-slate-200">{li.item}</td>
                      <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                        {Number(li.qty).toFixed(1)} {li.unit}
                      </td>
                      <td className="py-1.5 text-right font-mono text-slate-100">
                        {symbol}
                        {Number(li.amount).toLocaleString()}
                      </td>
                    </tr>
                  ))}
                  {overheadsAmt > 0 && (
                    <tr className="bg-slate-950/60 font-semibold">
                      <td colSpan={3} className="py-2 pr-3 text-slate-300">
                        Wastage + Contractor Profit/OH + GST + Contingency
                      </td>
                      <td className="py-2 text-right font-mono text-slate-200">
                        {symbol}
                        {overheadsAmt.toLocaleString()}
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}

          {exclusions.length > 0 && (
            <div className="bg-slate-950 border border-slate-800 rounded-lg p-3">
              <div className="text-xs font-semibold text-amber-300 mb-1">
                Explicit Site &amp; Scope Exclusions
              </div>
              <ul className="list-disc list-inside text-xs text-slate-400 space-y-0.5">
                {exclusions.map((ex, i) => (
                  <li key={i}>{ex}</li>
                ))}
              </ul>
            </div>
          )}
        </div>

        {/* All Engineering Verifiers Report Table */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-white">
              Engineering &amp; Code Verifiers ({verifiers.length} Disciplines)
            </h3>
            <button
              type="button"
              onClick={() => void onRefreshVerifiers()}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-3.5 h-3.5" /> Re-Verify All
            </button>
          </div>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
            {verifiers.map((rep) => (
              <div
                key={rep.verifier_name}
                className="bg-slate-950 border border-slate-800 rounded-lg p-3 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <CheckCircle2
                      className={`w-4 h-4 shrink-0 ${
                        rep.passed ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    />
                    <span className="text-xs font-semibold text-white">{rep.verifier_name}</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-[10px]">
                    <span className="font-mono text-slate-400">{rep.elapsed_ms.toFixed(1)}ms</span>
                    <span
                      className={`px-1.5 py-0.5 rounded font-semibold ${
                        rep.passed
                          ? 'bg-emerald-950 text-emerald-300 border border-emerald-800'
                          : 'bg-rose-950 text-rose-300 border border-rose-800'
                      }`}
                    >
                      {rep.passed ? 'PASS' : `${rep.blocking_count} FAIL`}
                    </span>
                  </div>
                </div>
                {rep.errors.length > 0 && (
                  <div className="space-y-1 pt-1 border-t border-slate-800/80">
                    {rep.errors.slice(0, studioMode ? 6 : 3).map((err, i) => (
                      <div
                        key={i}
                        className={`text-[11px] ${
                          err.blocking ? 'text-rose-300' : 'text-amber-300'
                        }`}
                      >
                        • <strong>{err.code}</strong> ({err.element_id}): {err.recovery_hint}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Tier-2 Physics Decks & BCF Review */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-sky-400" /> Tier-2 Physics Decks
                </h3>
                <p className="text-[11px] text-slate-400">
                  Compile real BIM-derived EnergyPlus (.idf), CalculiX (.inp), Radiance &amp; CONTAM (.prj) decks.
                </p>
              </div>
              <button
                type="button"
                disabled={tier2Busy}
                onClick={handleRunTier2}
                className="px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white text-xs font-semibold cursor-pointer"
              >
                {tier2Busy ? 'Compiling...' : 'Generate Tier-2 Decks'}
              </button>
            </div>
            {tier2Jobs.length > 0 && (
              <div className="space-y-1.5 text-xs">
                {tier2Jobs.map((j) => (
                  <div
                    key={j.job_id}
                    className="bg-slate-950 border border-slate-800 rounded-lg p-2 flex items-center justify-between gap-2"
                  >
                    <div>
                      <span className="font-semibold text-white uppercase">{j.engine}</span>
                      <div className="text-[10px] text-slate-400 truncate max-w-xs">{j.work_dir}</div>
                    </div>
                    <span className="px-2 py-0.5 rounded bg-slate-800 text-amber-300 text-[10px] font-mono">
                      {j.status}
                    </span>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-white">BCF 3.0 Issue Coordination</h3>
                <p className="text-[11px] text-slate-400">
                  Import a .bcfzip from external BIM reviewers or export current verifier topics.
                </p>
              </div>
              <label className="cursor-pointer inline-flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-600 px-3 py-1.5 rounded-lg text-xs text-white">
                <Upload className="w-3.5 h-3.5 text-amber-400" /> Import .BCFZIP
                <input type="file" accept=".bcf,.bcfzip" onChange={handleImportBcf} className="hidden" />
              </label>
            </div>
            {importedBcf.length > 0 && (
              <div className="space-y-1.5 max-h-40 overflow-y-auto">
                {importedBcf.map((t) => (
                  <div key={t.guid} className="bg-slate-950 border border-slate-800 rounded-lg p-2 text-xs">
                    <div className="font-semibold text-amber-300">
                      [{t.topic_type}] {t.title}
                    </div>
                    <div className="text-[11px] text-slate-400">{t.description}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* External CAD / Render / Physics Connectors */}
        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold text-white flex items-center gap-1.5">
                <Plug className="w-4 h-4 text-emerald-400" /> External Tool Connectors &amp; Built-In Engines
              </h3>
              <p className="text-[11px] text-slate-400">
                Execute installed native binaries (Blender, FreeCAD, LibreCAD, EnergyPlus, CalculiX, Radiance, CONTAM) or verified built-in fallback engines.
              </p>
            </div>
            <button
              type="button"
              disabled={connectorsLoading}
              onClick={() => void loadConnectors()}
              className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs text-slate-200 flex items-center gap-1 cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${connectorsLoading ? 'animate-spin' : ''}`} />
              Refresh Status
            </button>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5">
            {connectors.map((c) => {
              const runRes = connectorResults[c.id];
              const isRunning = connectorBusyId === c.id;
              return (
                <div
                  key={c.id}
                  className="bg-slate-950 border border-slate-800 rounded-lg p-3 flex flex-col gap-2 text-xs"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="font-semibold text-white">{c.name}</span>
                        <span className="text-[9px] uppercase px-1.5 py-0.5 rounded bg-slate-800 text-slate-300">
                          {c.category.replace('_', '/')}
                        </span>
                      </div>
                      <div className="text-[10px] text-slate-400 truncate mt-0.5">
                        Fallback: {c.builtin_fallback}
                      </div>
                    </div>
                    <span
                      className={`shrink-0 text-[10px] px-2 py-0.5 rounded-full border font-medium ${
                        c.available
                          ? 'bg-emerald-950 border-emerald-700 text-emerald-300'
                          : 'bg-amber-950/60 border-amber-700/80 text-amber-300'
                      }`}
                    >
                      {c.available ? 'Native Installed' : 'Built-in Fallback'}
                    </span>
                  </div>

                  {c.executable && (
                    <div className="text-[10px] font-mono text-slate-400 truncate" title={c.executable}>
                      Bin: {c.executable}
                    </div>
                  )}

                  <div className="flex items-center justify-between gap-2 pt-1">
                    <div className="flex flex-wrap gap-1 min-w-0">
                      {c.capabilities.slice(0, 2).map((cap) => (
                        <span
                          key={cap}
                          className="text-[9px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400"
                        >
                          {cap}
                        </span>
                      ))}
                    </div>
                    <button
                      type="button"
                      disabled={isRunning || connectorBusyId !== null}
                      onClick={() => void handleRunConnector(c.id)}
                      className="shrink-0 px-2.5 py-1 rounded-md bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white text-[11px] font-semibold flex items-center gap-1 cursor-pointer"
                    >
                      <Play className="w-3 h-3" />
                      {isRunning ? 'Running...' : 'Run'}
                    </button>
                  </div>

                  {runRes && (
                    <div className="mt-1 pt-2 border-t border-slate-800 space-y-1.5 text-[11px]">
                      <div className="flex items-center justify-between gap-1">
                        <span
                          className={`font-semibold ${
                            runRes.ok ? 'text-emerald-300' : 'text-rose-300'
                          }`}
                        >
                          {runRes.ok ? 'Completed' : 'Failed'}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 font-mono text-sky-300">
                          {runRes.mode}
                        </span>
                      </div>
                      {runRes.summary && (
                        <div className="text-slate-300 leading-snug">{runRes.summary}</div>
                      )}
                      {Object.keys(runRes.output_metrics ?? {}).length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {Object.entries(runRes.output_metrics)
                            .slice(0, 4)
                            .map(([k, v]) => (
                              <span
                                key={k}
                                className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-300"
                              >
                                {k}: {typeof v === 'number' ? Number(v).toFixed(2) : String(v)}
                              </span>
                            ))}
                        </div>
                      )}
                      {(runRes.artifact_path || runRes.deck_path) && (
                        <div
                          className="text-[10px] font-mono text-slate-400 truncate"
                          title={runRes.artifact_path || runRes.deck_path || ''}
                        >
                          Output: {runRes.artifact_path || runRes.deck_path}
                        </div>
                      )}
                      {runRes.warnings?.length > 0 && (
                        <div className="text-[10px] text-amber-300 space-y-0.5">
                          {runRes.warnings.map((w, wi) => (
                            <div key={wi}>• {w}</div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>

        {/* Joinery Schedule & Engineering Summary */}
        {eng && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            <div className="lg:col-span-2 bg-slate-900/90 border border-slate-800 rounded-xl p-4">
              <h3 className="text-sm font-semibold text-white mb-2">
                Door &amp; Window Joinery Schedule ({eng.joinery_schedule.length} types)
              </h3>
              <div className="overflow-x-auto">
                <table className="w-full text-xs text-left border-collapse">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-1.5 pr-3">Tag</th>
                      <th className="py-1.5 pr-3">Type</th>
                      <th className="py-1.5 pr-3">Size (mm)</th>
                      <th className="py-1.5 pr-3 text-right">Qty</th>
                      <th className="py-1.5 pr-3 text-right">Area (m²)</th>
                      <th className="py-1.5">Specification</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {eng.joinery_schedule.map((row) => (
                      <tr key={row.tag}>
                        <td className="py-1.5 pr-3 font-mono font-bold text-amber-300">{row.tag}</td>
                        <td className="py-1.5 pr-3 text-slate-300 capitalize">
                          {row.opening_type.replace(/_/g, ' ')}
                        </td>
                        <td className="py-1.5 pr-3 font-mono text-slate-300 whitespace-nowrap">
                          {row.width_mm}×{row.height_mm}
                        </td>
                        <td className="py-1.5 pr-3 text-right font-mono text-white">{row.total_count}</td>
                        <td className="py-1.5 pr-3 text-right font-mono text-slate-300">
                          {row.total_area_sqm.toFixed(2)}
                        </td>
                        <td className="py-1.5 text-slate-400">{row.material_spec}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-2.5 text-xs">
              <h3 className="text-sm font-semibold text-white">Structural &amp; MEP Coordination</h3>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                <div className="font-semibold text-rose-300">Structural Frame &amp; Footings</div>
                <div className="text-slate-400 mt-1">
                  {eng.structural_grids.filter((g) => g.axis === 'X').length}×
                  {eng.structural_grids.filter((g) => g.axis === 'Y').length} Grids •{' '}
                  {eng.beams.length} Beams • {eng.footings.length} Footings
                </div>
                {eng.soil_advisory && (
                  <div className="text-[11px] text-slate-500 mt-1">{eng.soil_advisory}</div>
                )}
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                <div className="font-semibold text-amber-300">Electrical (IS-732)</div>
                <div className="text-slate-400 mt-1">
                  {eng.electrical_summary.db_count} DB(s) •{' '}
                  {eng.electrical_summary.total_switchboards} Switchboards •{' '}
                  {eng.electrical_summary.total_light_points} Lights •{' '}
                  {eng.electrical_summary.total_ac_20a}× AC •{' '}
                  {eng.electrical_summary.total_circuits} Circuits
                </div>
              </div>
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-2.5">
                <div className="font-semibold text-emerald-300">Plumbing (IS-2470)</div>
                <div className="text-slate-400 mt-1">
                  {eng.plumbing_nodes.filter((n) => n.kind === 'soil_stack').length} Soil Stacks •{' '}
                  {eng.plumbing_nodes.filter((n) => n.kind === 'inspection_chamber').length} ICs •{' '}
                  {eng.sunken_transfer_rooms.length} Sunken Transfer(s)
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
