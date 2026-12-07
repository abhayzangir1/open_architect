import React from 'react';
import { CheckCircle2, Sparkles, RefreshCw, AlertTriangle } from 'lucide-react';
import { THEME_PRESET_OPTIONS } from '../packsData';
import type { DesignConcept, RealizedBIM, SiteSpec, SpaceVolume } from '../types';

interface Props {
  concepts: DesignConcept[];
  recommendedId: string;
  appliedConceptId: string | null;
  site?: SiteSpec;
  bim?: RealizedBIM | null;
  isBusy: boolean;
  onGenerateConcepts: () => Promise<void>;
  onApplyConcept: (conceptId: string) => Promise<void>;
  onProceedTo2D: () => void;
}

const ROOM_COLOR_MAP: Record<string, string> = {
  living: '#1d3557',
  dining: '#264653',
  kitchen: '#4a3022',
  master_bedroom: '#31255a',
  bedroom: '#26294a',
  study: '#243b4a',
  bathroom: '#173e47',
  ots: '#134e4a',
  staircase: '#3d2c42',
  cafe: '#432818',
  office: '#1e3a5f',
};

interface DynamicZoneBox {
  x: number;
  y: number;
  w: number;
  h: number;
  label: string;
  sub: string;
  fill: string;
  dashed?: boolean;
}

function buildDynamicPreview(
  concept: DesignConcept,
  site?: SiteSpec,
  bim?: RealizedBIM | null,
  isApplied?: boolean
): {
  plotPoints: string;
  frontLine: [number, number, number, number] | null;
  zones: DynamicZoneBox[];
  hasCurvedBay: boolean;
  floorBuaSqm: number;
  netCarpetSqm: number;
} {
  const vw = 160;
  const vh = 112;
  const pad = 10;

  const rawPoly: [number, number][] =
    site?.plot_polygon_mm && site.plot_polygon_mm.length >= 3
      ? site.plot_polygon_mm
      : [
          [0, 0],
          [15000, 0],
          [15000, 12000],
          [0, 12000],
        ];
  const xs = rawPoly.map((p) => p[0]);
  const ys = rawPoly.map((p) => p[1]);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  const spanX = Math.max(1000, maxX - minX);
  const spanY = Math.max(1000, maxY - minY);
  const fitScale = Math.min((vw - pad * 2) / spanX, (vh - pad * 2) / spanY);
  const offX = (vw - spanX * fitScale) * 0.5;
  const offY = (vh - spanY * fitScale) * 0.5;

  const toSvg = (wx: number, wy: number): [number, number] => [
    Number((offX + (wx - minX) * fitScale).toFixed(1)),
    Number((vh - offY - (wy - minY) * fitScale).toFixed(1)),
  ];

  const svgPolyPts = rawPoly.map(([x, y]) => toSvg(x, y));
  const plotPoints = svgPolyPts.map(([x, y]) => `${x},${y}`).join(' ');
  const fIdx = Math.max(0, Math.min(svgPolyPts.length - 1, site?.frontage_edge_index ?? 0));
  const pA = svgPolyPts[fIdx];
  const pB = svgPolyPts[(fIdx + 1) % svgPolyPts.length];
  const frontLine: [number, number, number, number] | null =
    pA && pB ? [pA[0], pA[1], pB[0], pB[1]] : null;

  const floors = Math.max(1, site?.num_floors ?? 1);
  const floorBuaSqm = concept.built_up_sqm / floors;
  const netCarpetSqm = (concept.built_up_sqm * concept.carpet_efficiency_pct) / 100;

  // If this concept is currently applied (or BIM has matching rooms), project real SpaceVolumes
  const groundSpaces: SpaceVolume[] = isApplied && bim
    ? Object.values(bim.spaces ?? {}).filter((s) => s.floor_index === 0 && s.polygon_mm?.length >= 3)
    : [];

  if (groundSpaces.length >= 2) {
    const zones: DynamicZoneBox[] = groundSpaces.slice(0, 8).map((sp) => {
      const sxs = sp.polygon_mm.map((p) => p[0]);
      const sys = sp.polygon_mm.map((p) => p[1]);
      const [x0, yTop] = toSvg(Math.min(...sxs), Math.max(...sys));
      const [x1, yBot] = toSvg(Math.max(...sxs), Math.min(...sys));
      return {
        x: x0,
        y: yTop,
        w: Math.max(8, x1 - x0),
        h: Math.max(8, yBot - yTop),
        label: sp.label.slice(0, 10),
        sub: `${sp.area_sqm.toFixed(0)}m²`,
        fill: ROOM_COLOR_MAP[sp.room_type] ?? '#1e293b',
        dashed: sp.room_type === 'ots',
      };
    });
    return {
      plotPoints,
      frontLine,
      zones,
      hasCurvedBay: concept.concept_id === 'luxury_articulated',
      floorBuaSqm,
      netCarpetSqm,
    };
  }

  // Otherwise construct a proportional footprint schematic from the concept's actual KPIs & strategy
  const plotW = spanX * fitScale;
  const plotH = spanY * fitScale;
  const insetX = Math.max(5, plotW * 0.1);
  const insetY = Math.max(5, plotH * 0.12);
  const bx = offX + insetX;
  const by = offY + insetY;
  const bw = Math.max(36, plotW - insetX * 2);
  const bh = Math.max(30, plotH - insetY * 2);
  const gap = 2;

  const isCourtyard =
    concept.concept_id === 'courtyard_passive' ||
    concept.strategy.toLowerCase().includes('courtyard') ||
    concept.strategy.toLowerCase().includes('ots');
  const isLuxury =
    concept.concept_id === 'luxury_articulated' ||
    concept.strategy.toLowerCase().includes('double-height');

  const zones: DynamicZoneBox[] = [];
  if (isCourtyard) {
    const leftW = bw * 0.56 - gap;
    const rightW = bw * 0.44 - gap;
    const topH = bh * 0.46 - gap;
    const botH = bh * 0.54;
    const otsW = Math.max(14, bw * 0.26);
    const otsH = Math.max(12, botH * 0.54);
    zones.push(
      { x: bx, y: by, w: leftW, h: topH, label: 'Living', sub: `${(floorBuaSqm * 0.28).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.living },
      { x: bx + leftW + gap, y: by, w: rightW, h: topH, label: 'Kitchen', sub: `${(floorBuaSqm * 0.16).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.kitchen },
      { x: bx + (bw - otsW) * 0.5, y: by + topH + gap, w: otsW, h: otsH, label: 'OTS', sub: 'Vent', fill: ROOM_COLOR_MAP.ots, dashed: true },
      { x: bx, y: by + topH + gap, w: (bw - otsW) * 0.5 - gap, h: botH, label: 'Suite', sub: `${(floorBuaSqm * 0.24).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.master_bedroom },
      { x: bx + (bw + otsW) * 0.5 + gap, y: by + topH + gap, w: (bw - otsW) * 0.5 - gap, h: botH, label: 'Dining', sub: `${(floorBuaSqm * 0.18).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.dining }
    );
  } else if (isLuxury) {
    const leftW = bw * 0.54 - gap;
    const rightW = bw * 0.46 - gap;
    const topH = bh * 0.5 - gap;
    const botH = bh * 0.5;
    zones.push(
      { x: bx, y: by, w: leftW, h: topH, label: '2H Living', sub: `${(floorBuaSqm * 0.32).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.living, dashed: true },
      { x: bx + leftW + gap, y: by, w: rightW, h: topH * 0.9, label: 'Kitchen', sub: `${(floorBuaSqm * 0.18).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.kitchen },
      { x: bx, y: by + topH + gap, w: leftW, h: botH, label: 'Master', sub: `${(floorBuaSqm * 0.26).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.master_bedroom },
      { x: bx + leftW + gap, y: by + topH + gap, w: rightW, h: botH, label: 'Dining', sub: `${(floorBuaSqm * 0.24).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.dining }
    );
  } else {
    // Compact high-efficiency core
    const cW = bw * 0.88;
    const cH = bh * 0.88;
    const cx = bx + (bw - cW) * 0.5;
    const cy = by + (bh - cH) * 0.5;
    const halfW = cW * 0.5 - gap * 0.5;
    const halfH = cH * 0.5 - gap * 0.5;
    zones.push(
      { x: cx, y: cy, w: halfW + 4, h: halfH, label: 'Living', sub: `${(floorBuaSqm * 0.30).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.living },
      { x: cx + halfW + 4 + gap, y: cy, w: halfW - 4, h: halfH, label: 'Kitchen', sub: `${(floorBuaSqm * 0.18).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.kitchen },
      { x: cx, y: cy + halfH + gap, w: halfW, h: halfH, label: 'Master', sub: `${(floorBuaSqm * 0.28).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.master_bedroom },
      { x: cx + halfW + gap, y: cy + halfH + gap, w: halfW, h: halfH, label: 'Core/Bed', sub: `${(floorBuaSqm * 0.24).toFixed(0)}m²`, fill: ROOM_COLOR_MAP.bedroom }
    );
  }

  return {
    plotPoints,
    frontLine,
    zones,
    hasCurvedBay: isLuxury,
    floorBuaSqm,
    netCarpetSqm,
  };
}

export const Stage2OptionsRail: React.FC<Props> = ({
  concepts,
  recommendedId,
  appliedConceptId,
  site,
  bim,
  isBusy,
  onGenerateConcepts,
  onApplyConcept,
  onProceedTo2D,
}) => {
  return (
    <div className="h-full overflow-y-auto p-5 bg-slate-950 text-slate-100">
      <div className="max-w-6xl mx-auto space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-white flex items-center gap-2">
              <Sparkles className="w-4 h-4 text-amber-400" />
              Stage 2 — Conceptual Typologies & Optioneering (0 Extra LLM Tokens)
            </h2>
            <p className="text-xs text-slate-400">
              Compare 3 verified schemes compiled deterministically from your site & program: Courtyard Passive, Compact Value, and Luxury Pavilion.
            </p>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={isBusy}
              onClick={onGenerateConcepts}
              className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${isBusy ? 'animate-spin' : ''}`} />
              {concepts.length ? 'Refresh 3 Concepts' : 'Generate 3 Concepts'}
            </button>
            <button
              type="button"
              onClick={onProceedTo2D}
              className="px-3.5 py-1.5 rounded-lg bg-sky-500 hover:bg-sky-400 text-white text-xs font-semibold cursor-pointer"
            >
              Open 2D Plan →
            </button>
          </div>
        </div>

        {concepts.length === 0 ? (
          <div className="bg-slate-900/80 border border-slate-800 rounded-xl p-8 text-center space-y-3">
            <div className="text-sm text-slate-300">
              Generate 3 architectural typologies tailored to your current site & bylaws to compare sDA daylight, Vastu, built-up area, and carbon tradeoffs.
            </div>
            <button
              type="button"
              disabled={isBusy}
              onClick={onGenerateConcepts}
              className="px-4 py-2 rounded-lg bg-sky-500 hover:bg-sky-400 text-white text-xs font-semibold cursor-pointer"
            >
              {isBusy ? 'Compiling Concepts...' : 'Generate 3 Architectural Concepts'}
            </button>
          </div>
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {concepts.map((c) => {
              const isApplied = appliedConceptId === c.concept_id;
              const isRec = recommendedId === c.concept_id;
              const preview = buildDynamicPreview(c, site, bim, isApplied);
              const themePreset = THEME_PRESET_OPTIONS.find((t) => t.id === c.theme_id);

              return (
                <div
                  key={c.concept_id}
                  className={`rounded-xl border p-4 flex flex-col gap-3 transition ${
                    isApplied
                      ? 'bg-slate-900 border-sky-400 ring-1 ring-sky-400/50 shadow-lg'
                      : 'bg-slate-900/70 border-slate-800 hover:border-slate-600'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div>
                      <div className="text-sm font-semibold text-white">{c.title}</div>
                      <div className="text-[11px] text-sky-300 capitalize flex items-center gap-1.5">
                        <span>{c.theme_id.replace(/_/g, ' ')}</span>
                        {themePreset && (
                          <span className="inline-flex items-center gap-1">
                            <span
                              className="w-2.5 h-2.5 rounded-full border border-white/30"
                              style={{ backgroundColor: themePreset.wallHex }}
                            />
                            <span
                              className="w-2.5 h-2.5 rounded-full border border-white/30"
                              style={{ backgroundColor: themePreset.accentHex }}
                            />
                          </span>
                        )}
                      </div>
                    </div>
                    {isApplied ? (
                      <span className="text-[10px] px-2 py-0.5 rounded-full bg-sky-500/20 border border-sky-400 text-sky-200 flex items-center gap-1 font-medium">
                        <CheckCircle2 className="w-3 h-3" /> Active
                      </span>
                    ) : isRec ? (
                      <span className="text-[10px] px-2 py-0.5 rounded-full bg-emerald-950 border border-emerald-700 text-emerald-300 font-medium">
                        Recommended
                      </span>
                    ) : null}
                  </div>

                  {/* Dynamic Site- & Concept-Driven Architectural Schematic SVG */}
                  <div className="aspect-[16/11] w-full rounded-lg border border-slate-800 bg-slate-950 p-1.5">
                    <svg viewBox="0 0 160 112" className="w-full h-full">
                      <rect x={1} y={1} width={158} height={110} fill="#020617" stroke="#1e293b" strokeWidth={0.8} rx={3} />
                      <polygon
                        points={preview.plotPoints}
                        fill="#0b1726"
                        stroke="#22c55e"
                        strokeWidth={0.9}
                        strokeDasharray="3,2"
                      />
                      {preview.frontLine && (
                        <line
                          x1={preview.frontLine[0]}
                          y1={preview.frontLine[1]}
                          x2={preview.frontLine[2]}
                          y2={preview.frontLine[3]}
                          stroke="#f59e0b"
                          strokeWidth={1.8}
                        />
                      )}
                      {preview.zones.map((z, i) => (
                        <g key={i}>
                          <rect
                            x={z.x}
                            y={z.y}
                            width={z.w}
                            height={z.h}
                            fill={z.fill}
                            fillOpacity={z.dashed ? 0.55 : 0.88}
                            stroke={themePreset?.accentHex ?? '#94a3b8'}
                            strokeWidth={0.8}
                            strokeDasharray={z.dashed ? '2.5,2' : undefined}
                            rx={1.5}
                          />
                          {z.w >= 18 && z.h >= 12 && (
                            <>
                              <text
                                x={z.x + z.w / 2}
                                y={z.y + z.h / 2 - 1}
                                textAnchor="middle"
                                fontSize={5.5}
                                fill="#f8fafc"
                                fontWeight="600"
                              >
                                {z.label}
                              </text>
                              <text
                                x={z.x + z.w / 2}
                                y={z.y + z.h / 2 + 5.5}
                                textAnchor="middle"
                                fontSize={4.8}
                                fill="#cbd5e1"
                              >
                                {z.sub}
                              </text>
                            </>
                          )}
                        </g>
                      ))}
                      {preview.hasCurvedBay && (
                        <path
                          d="M 122 22 Q 134 32 122 44"
                          fill="none"
                          stroke="#38bdf8"
                          strokeWidth={1.4}
                        />
                      )}
                    </svg>
                  </div>

                  <p className="text-[11px] text-slate-300 leading-snug">{c.strategy}</p>

                  {/* Footprint & Carpet Breakdown Bar */}
                  <div className="space-y-1 text-[10px]">
                    <div className="flex justify-between text-slate-400">
                      <span>Net Carpet {preview.netCarpetSqm.toFixed(0)} m²</span>
                      <span>~{preview.floorBuaSqm.toFixed(0)} m²/floor</span>
                    </div>
                    <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-gradient-to-r from-sky-500 to-emerald-400"
                        style={{ width: `${Math.max(10, Math.min(100, c.carpet_efficiency_pct))}%` }}
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-center text-[11px]">
                    <div className="bg-slate-950 rounded-lg p-1.5 border border-slate-800">
                      <div className="text-slate-400">Daylight</div>
                      <div className="font-semibold text-sky-300">{c.daylight_sda_pct.toFixed(0)}% sDA</div>
                    </div>
                    <div className="bg-slate-950 rounded-lg p-1.5 border border-slate-800">
                      <div className="text-slate-400">Vastu</div>
                      <div className="font-semibold text-amber-300">{c.vastu_score_pct.toFixed(0)}%</div>
                    </div>
                    <div className="bg-slate-950 rounded-lg p-1.5 border border-slate-800">
                      <div className="text-slate-400">BUA</div>
                      <div className="font-semibold text-slate-200">{c.built_up_sqm.toFixed(0)} m²</div>
                    </div>
                  </div>

                  <div className="bg-slate-950 rounded-lg p-2.5 border border-slate-800 space-y-1 text-[11px]">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Est. Cost ({c.currency})</span>
                      <span className="font-mono font-semibold text-emerald-300">
                        {c.currency === 'INR'
                          ? `₹${(c.estimated_cost / 100000).toFixed(1)}L`
                          : `${c.currency} ${Math.round(c.estimated_cost).toLocaleString()}`}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Carbon / Efficiency</span>
                      <span className="font-mono text-slate-200">
                        {c.embodied_carbon_tco2e.toFixed(1)} tCO₂e • {c.carpet_efficiency_pct}%
                      </span>
                    </div>
                    {c.blocking_issues > 0 && (
                      <div className="text-rose-300 flex items-center gap-1 pt-0.5">
                        <AlertTriangle className="w-3 h-3" /> {c.blocking_issues} blocker(s)
                      </div>
                    )}
                  </div>

                  {c.tradeoff_notes.length > 0 && (
                    <div className="text-[11px] text-slate-400 italic">{c.tradeoff_notes[0]}</div>
                  )}

                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onApplyConcept(c.concept_id)}
                    className={`mt-auto w-full py-2 rounded-lg text-xs font-semibold cursor-pointer disabled:opacity-50 ${
                      isApplied
                        ? 'bg-emerald-600 hover:bg-emerald-500 text-white'
                        : 'bg-sky-500 hover:bg-sky-400 text-white'
                    }`}
                  >
                    {isApplied ? 'Applied (Open in 2D/3D)' : 'Apply This Concept'}
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
