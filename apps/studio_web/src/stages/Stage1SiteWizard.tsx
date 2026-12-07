import React, { useEffect, useMemo, useState } from 'react';
import {
  Compass,
  Upload,
  Sparkles,
  SlidersHorizontal,
  Wand2,
  Car,
  Trees,
  FileUp,
} from 'lucide-react';
import { api } from '../api/client';
import { CITY_OPTIONS, DCR_PACKS, THEME_PRESET_OPTIONS } from '../packsData';
import type {
  CurrencyCode,
  CustomBylawParams,
  FinishTier,
  SiteSpec,
  SoilType,
  UnitSystem,
  VastuMode,
} from '../types';

interface Props {
  initialSite?: SiteSpec;
  initialName?: string;
  initialTypology?: string;
  initialBhk?: number;
  isBusy: boolean;
  onGenerate: (payload: {
    name: string;
    typology: string;
    bhk: number;
    num_floors: number;
    plot_width_m: number;
    plot_depth_m: number;
    plot_polygon_mm: [number, number][];
    additional_road_edges: number[];
    north_angle_deg: number;
    road_width_m: number;
    has_stilt_parking: boolean;
    dcr_pack_id: string;
    custom_bylaws: CustomBylawParams | null;
    theme_id: string;
    vastu_mode: VastuMode;
    finish_tier: FinishTier;
    currency: CurrencyCode;
    city_index_key: string;
    soil_type: SoilType;
    include_courtyard: boolean;
    include_study: boolean;
    double_height: boolean;
    curved_bay: boolean;
    target_budget: number | null;
    include_garden: boolean;
    unit_system: UnitSystem;
    frontage_edge_index: number;
  }) => Promise<void>;
  onIngestFile: (file: File, referenceWidthM?: number) => Promise<void>;
  onError?: (err: unknown) => void;
}

const FT_TO_M = 0.3048;

export const Stage1SiteWizard: React.FC<Props> = ({
  initialSite,
  initialName,
  initialTypology,
  initialBhk,
  isBusy,
  onGenerate,
  onIngestFile,
  onError,
}) => {
  const initBounds = useMemo(() => {
    const pts = initialSite?.plot_polygon_mm ?? [];
    if (pts.length < 3) return { w: 15, d: 12 };
    const xs = pts.map((p) => p[0]);
    const ys = pts.map((p) => p[1]);
    return {
      w: Number(((Math.max(...xs) - Math.min(...xs)) / 1000).toFixed(2)),
      d: Number(((Math.max(...ys) - Math.min(...ys)) / 1000).toFixed(2)),
    };
  }, [initialSite]);

  const [name, setName] = useState(initialName ?? 'Modern Vastu Residence');
  const [typology, setTypology] = useState(initialTypology ?? 'residential');
  const [bhk, setBhk] = useState(initialBhk ?? 3);
  const [briefPrompt, setBriefPrompt] = useState('');
  const [parsingBrief, setParsingBrief] = useState(false);
  const [parsedSummary, setParsedSummary] = useState<string[]>([]);
  const [ambiguousDims, setAmbiguousDims] = useState(false);
  const [unitNote, setUnitNote] = useState<string | null>(null);

  const [shapeMode, setShapeMode] = useState<'rect' | 'trap' | 'poly'>('rect');
  const [dimUnit, setDimUnit] = useState<'m' | 'ft'>(
    initialSite?.unit_system === 'imperial' ? 'ft' : 'm'
  );
  const [widthM, setWidthM] = useState(initBounds.w);
  const [depthM, setDepthM] = useState(initBounds.d);
  const [rearWidthM, setRearWidthM] = useState(Math.max(4, initBounds.w - 1.5));
  const [skewOffsetM, setSkewOffsetM] = useState(1.2);
  const [polyText, setPolyText] = useState(
    '0,0; 15000,0; 15000,12000; 9000,12000; 9000,8000; 0,8000'
  );
  const [frontageEdgeIndex, setFrontageEdgeIndex] = useState<number>(
    initialSite?.frontage_edge_index ?? 0
  );
  const [additionalRoadEdges, setAdditionalRoadEdges] = useState<number[]>(
    initialSite?.additional_road_edges ?? []
  );
  const [edgeClickMode, setEdgeClickMode] = useState<'primary' | 'secondary'>('primary');

  const [ingestRefWidthM, setIngestRefWidthM] = useState<string>('');
  const [isDragOver, setIsDragOver] = useState(false);

  const [dcrPackId, setDcrPackId] = useState(initialSite?.dcr_pack_id ?? 'in_bbmp_res');
  const [roadWidthM, setRoadWidthM] = useState(initialSite?.road_width_m ?? 9);
  const [northDeg, setNorthDeg] = useState(initialSite?.north_angle_deg ?? 0);
  const [numFloors, setNumFloors] = useState(initialSite?.num_floors ?? 2);
  const [hasStiltParking, setHasStiltParking] = useState(initialSite?.has_stilt_parking ?? false);
  const [includeGarden, setIncludeGarden] = useState(initialSite?.include_garden ?? true);
  const [includeCourtyard, setIncludeCourtyard] = useState(false);
  const [includeStudy, setIncludeStudy] = useState(false);
  const [doubleHeight, setDoubleHeight] = useState(true);
  const [curvedBay, setCurvedBay] = useState(false);
  const [themeId, setThemeId] = useState('warm_modern');
  const [vastuMode, setVastuMode] = useState<VastuMode>(initialSite?.vastu_mode ?? 'advisory');
  const [soilType, setSoilType] = useState<SoilType>(initialSite?.soil_type ?? 'normal');
  const [finishTier, setFinishTier] = useState<FinishTier>(initialSite?.finish_tier ?? 'standard');
  const [currency, setCurrency] = useState<CurrencyCode>(initialSite?.currency ?? 'INR');
  const [cityKey, setCityKey] = useState(initialSite?.city_index_key ?? 'bengaluru');
  const [unitSystem, setUnitSystem] = useState<UnitSystem>(initialSite?.unit_system ?? 'metric');
  const [targetBudget, setTargetBudget] = useState<string>(
    initialSite?.target_budget ? String(initialSite.target_budget) : ''
  );

  const [useCustomBylaws, setUseCustomBylaws] = useState(Boolean(initialSite?.custom_bylaws));
  const [sbFront, setSbFront] = useState(initialSite?.custom_bylaws?.setbacks.front_m ?? 2.0);
  const [sbRear, setSbRear] = useState(initialSite?.custom_bylaws?.setbacks.rear_m ?? 1.5);
  const [sbLeft, setSbLeft] = useState(initialSite?.custom_bylaws?.setbacks.left_m ?? 1.5);
  const [sbRight, setSbRight] = useState(initialSite?.custom_bylaws?.setbacks.right_m ?? 1.5);
  const [customFar, setCustomFar] = useState(initialSite?.custom_bylaws?.max_far ?? 2.0);
  const [customCov, setCustomCov] = useState(
    initialSite?.custom_bylaws?.max_ground_coverage_pct ?? 65
  );

  const activeCityOptions = CITY_OPTIONS[currency] ?? CITY_OPTIONS.INR;

  useEffect(() => {
    if (initialName !== undefined) setName(initialName);
  }, [initialName]);

  useEffect(() => {
    if (initialTypology !== undefined) setTypology(initialTypology);
  }, [initialTypology]);

  useEffect(() => {
    if (initialBhk !== undefined) setBhk(initialBhk);
  }, [initialBhk]);

  useEffect(() => {
    if (!initialSite) return;
    const pts = initialSite.plot_polygon_mm ?? [];
    if (pts.length >= 3) {
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      const w = Number(((Math.max(...xs) - Math.min(...xs)) / 1000).toFixed(2));
      const d = Number(((Math.max(...ys) - Math.min(...ys)) / 1000).toFixed(2));
      setWidthM(w);
      setDepthM(d);
      setRearWidthM(Math.max(4, Number((w - 1.5).toFixed(2))));

      if (pts.length > 4) {
        setShapeMode('poly');
        setPolyText(pts.map(([x, y]) => `${Math.round(x)},${Math.round(y)}`).join('; '));
      } else if (pts.length === 4) {
        const isAxisRect =
          Math.abs(pts[0][1] - pts[1][1]) < 5 &&
          Math.abs(pts[2][1] - pts[3][1]) < 5 &&
          Math.abs(pts[0][0] - pts[3][0]) < 5 &&
          Math.abs(pts[1][0] - pts[2][0]) < 5;
        setShapeMode(isAxisRect ? 'rect' : 'trap');
        if (!isAxisRect) {
          const rw = Number((Math.abs(pts[2][0] - pts[3][0]) / 1000).toFixed(2));
          if (rw >= 4) setRearWidthM(rw);
          const sk = Number(((pts[3][0] - pts[0][0]) / 1000).toFixed(2));
          setSkewOffsetM(sk);
        }
      } else {
        setShapeMode('rect');
      }
    }
    setFrontageEdgeIndex(initialSite.frontage_edge_index ?? 0);
    setAdditionalRoadEdges(initialSite.additional_road_edges ?? []);
    setDcrPackId(initialSite.dcr_pack_id ?? 'in_bbmp_res');
    setRoadWidthM(initialSite.road_width_m ?? 9);
    setNorthDeg(initialSite.north_angle_deg ?? 0);
    setNumFloors(initialSite.num_floors ?? 2);
    setHasStiltParking(initialSite.has_stilt_parking ?? false);
    setIncludeGarden(initialSite.include_garden ?? true);
    if (initialSite.preferred_theme_hint) {
      setThemeId(initialSite.preferred_theme_hint);
    }
    setVastuMode(initialSite.vastu_mode ?? 'advisory');
    setSoilType(initialSite.soil_type ?? 'normal');
    setFinishTier(initialSite.finish_tier ?? 'standard');
    setCurrency(initialSite.currency ?? 'INR');
    setCityKey(initialSite.city_index_key ?? 'bengaluru');
    setUnitSystem(initialSite.unit_system ?? 'metric');
    setDimUnit(initialSite.unit_system === 'imperial' ? 'ft' : 'm');
    setTargetBudget(initialSite.target_budget ? String(initialSite.target_budget) : '');
    setUseCustomBylaws(Boolean(initialSite.custom_bylaws));
    setSbFront(initialSite.custom_bylaws?.setbacks.front_m ?? 2.0);
    setSbRear(initialSite.custom_bylaws?.setbacks.rear_m ?? 1.5);
    setSbLeft(initialSite.custom_bylaws?.setbacks.left_m ?? 1.5);
    setSbRight(initialSite.custom_bylaws?.setbacks.right_m ?? 1.5);
    setCustomFar(initialSite.custom_bylaws?.max_far ?? 2.0);
    setCustomCov(initialSite.custom_bylaws?.max_ground_coverage_pct ?? 65);
  }, [initialSite]);

  const polygonMm: [number, number][] = useMemo(() => {
    if (shapeMode === 'poly') {
      const parsed = polyText
        .split(';')
        .map((pair) => pair.trim().split(',').map((n) => Number(n.trim())))
        .filter((arr) => arr.length >= 2 && Number.isFinite(arr[0]) && Number.isFinite(arr[1]))
        .map(([x, y]) => [Math.round(x), Math.round(y)] as [number, number]);
      if (parsed.length >= 3) return parsed;
    }
    const w = Math.max(4, widthM) * 1000;
    const d = Math.max(4, depthM) * 1000;
    if (shapeMode === 'trap') {
      const rw = Math.max(4, rearWidthM) * 1000;
      const off = skewOffsetM * 1000;
      return [
        [0, 0],
        [Math.round(w), 0],
        [Math.round(off + rw), Math.round(d)],
        [Math.round(off), Math.round(d)],
      ];
    }
    return [
      [0, 0],
      [Math.round(w), 0],
      [Math.round(w), Math.round(d)],
      [0, Math.round(d)],
    ];
  }, [shapeMode, widthM, depthM, rearWidthM, skewOffsetM, polyText]);

  const plotAreaSqm = useMemo(() => {
    let area = 0;
    for (let i = 0; i < polygonMm.length; i++) {
      const [x1, y1] = polygonMm[i];
      const [x2, y2] = polygonMm[(i + 1) % polygonMm.length];
      area += x1 * y2 - x2 * y1;
    }
    return Math.abs(area) / 2_000_000;
  }, [polygonMm]);

  const selectedPack = DCR_PACKS.find((p) => p.pack_id === dcrPackId);

  const handlePackChange = (pid: string) => {
    setDcrPackId(pid);
    if (pid === 'us_irc_res' || pid === 'us_ibc_comm') {
      setCurrency('USD');
      setCityKey('us_national_avg');
      setUnitSystem('imperial');
      setDimUnit('ft');
      if (pid === 'us_ibc_comm' && typology === 'residential') {
        setTypology('office');
      }
    } else if (pid === 'in_delhi_ubbl_res') {
      setCurrency('INR');
      setCityKey('delhi_ncr');
      setUnitSystem('metric');
      setDimUnit('m');
    } else if (pid === 'in_bbmp_res' || pid === 'nbc_india_2016') {
      setCurrency('INR');
      setCityKey('bengaluru');
      setUnitSystem('metric');
      setDimUnit('m');
    }
    if (pid === 'custom_bylaw') {
      setUseCustomBylaws(true);
    }
  };

  const handleUnderstandBrief = async () => {
    const trimmed = briefPrompt.trim();
    if (!trimmed) return;
    setParsingBrief(true);
    try {
      const res = await api.parseBrief(trimmed, shapeMode === 'poly');
      setName(res.project_name);
      setTypology(res.typology || 'residential');
      setBhk(res.bhk);
      setIncludeCourtyard(res.include_courtyard);
      setIncludeStudy(res.include_study);
      setParsedSummary(res.parsed_summary);
      setAmbiguousDims(res.ambiguous_dimensions);
      setUnitNote(res.unit_resolution_note ?? null);

      const s = res.site;
      if (shapeMode !== 'poly' && s.plot_polygon_mm.length >= 3) {
        const xs = s.plot_polygon_mm.map((p) => p[0]);
        const ys = s.plot_polygon_mm.map((p) => p[1]);
        setWidthM(Number(((Math.max(...xs) - Math.min(...xs)) / 1000).toFixed(3)));
        setDepthM(Number(((Math.max(...ys) - Math.min(...ys)) / 1000).toFixed(3)));
        if (s.unit_system === 'imperial' || res.ambiguous_dimensions) {
          setDimUnit('ft');
        }
      }
      setNorthDeg(s.north_angle_deg);
      setNumFloors(s.num_floors);
      setHasStiltParking(Boolean(s.has_stilt_parking));
      setIncludeGarden(Boolean(s.include_garden));
      setDcrPackId(s.dcr_pack_id);
      setCurrency(s.currency);
      setCityKey(s.city_index_key);
      setUnitSystem(s.unit_system);
      setVastuMode(s.vastu_mode);
    } catch (err) {
      onError?.(err);
    } finally {
      setParsingBrief(false);
    }
  };

  const handleIngestDropOrPick = async (file: File) => {
    const refW = ingestRefWidthM.trim() ? Number(ingestRefWidthM) : undefined;
    await onIngestFile(file, Number.isFinite(refW) ? refW : undefined);
  };

  const togglePlotEdge = (idx: number) => {
    if (edgeClickMode === 'primary') {
      setFrontageEdgeIndex(idx);
      setAdditionalRoadEdges((prev) => prev.filter((x) => x !== idx));
    } else {
      if (idx === frontageEdgeIndex) return;
      setAdditionalRoadEdges((prev) =>
        prev.includes(idx) ? prev.filter((x) => x !== idx) : [...prev, idx]
      );
    }
  };

  const displayDim = (meters: number) =>
    dimUnit === 'ft' ? Number((meters / FT_TO_M).toFixed(2)) : Number(meters.toFixed(2));
  const toMeters = (val: number) =>
    dimUnit === 'ft' ? Number((val * FT_TO_M).toFixed(4)) : val;

  const previewBounds = useMemo(() => {
    const xs = polygonMm.map((p) => p[0]);
    const ys = polygonMm.map((p) => p[1]);
    const minX = Math.min(...xs) - 1800;
    const maxX = Math.max(...xs) + 1800;
    const minY = Math.min(...ys) - 1800;
    const maxY = Math.max(...ys) + 1800;
    return { minX, minY, maxX, maxY, w: maxX - minX, h: maxY - minY };
  }, [polygonMm]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const customBylaws: CustomBylawParams | null =
      useCustomBylaws || dcrPackId === 'custom_bylaw'
        ? {
            max_ground_coverage_pct: customCov,
            max_far: customFar,
            max_height_m: 15.0,
            setbacks: {
              front_m: sbFront,
              rear_m: sbRear,
              left_m: sbLeft,
              right_m: sbRight,
            },
          }
        : null;
    await onGenerate({
      name,
      typology,
      bhk,
      num_floors: numFloors,
      plot_width_m: widthM,
      plot_depth_m: depthM,
      plot_polygon_mm: polygonMm,
      additional_road_edges: additionalRoadEdges.filter(
        (idx) => idx !== frontageEdgeIndex && idx >= 0 && idx < polygonMm.length
      ),
      north_angle_deg: northDeg,
      road_width_m: roadWidthM,
      has_stilt_parking: hasStiltParking,
      dcr_pack_id: dcrPackId,
      custom_bylaws: customBylaws,
      theme_id: themeId,
      vastu_mode: vastuMode,
      finish_tier: finishTier,
      currency,
      city_index_key: cityKey,
      soil_type: soilType,
      include_courtyard: includeCourtyard,
      include_study: includeStudy,
      double_height: doubleHeight,
      curved_bay: curvedBay,
      target_budget: targetBudget.trim() ? Number(targetBudget) : null,
      include_garden: includeGarden,
      unit_system: unitSystem,
      frontage_edge_index: frontageEdgeIndex,
    });
  };

  return (
    <form onSubmit={handleSubmit} className="h-full overflow-y-auto p-5 bg-slate-950 text-slate-100">
      <div className="max-w-6xl mx-auto grid grid-cols-1 lg:grid-cols-12 gap-5">
        <div className="lg:col-span-7 space-y-4">
          {/* 0-Token Brief Parser */}
          <div className="bg-slate-900/95 border border-sky-900/60 rounded-xl p-4 space-y-3 shadow-lg">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-sm font-semibold flex items-center gap-2 text-sky-300">
                <Wand2 className="w-4 h-4" />
                0-Token Brief Intake Parser
              </h2>
              <span className="text-[11px] text-slate-400">Parses plot, BHK, city, Vastu & rooms locally</span>
            </div>

            <div className="flex gap-2">
              <input
                value={briefPrompt}
                onChange={(e) => setBriefPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    void handleUnderstandBrief();
                  }
                }}
                placeholder="e.g. 2 floor house with mandir, 3 bedrooms, courtyard, stilt parking on 30x40 north plot in Bengaluru"
                className="flex-1 bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-xs text-slate-100 placeholder:text-slate-500"
              />
              <button
                type="button"
                disabled={parsingBrief || !briefPrompt.trim()}
                onClick={handleUnderstandBrief}
                className="px-3.5 py-2 rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 text-white text-xs font-semibold shrink-0 cursor-pointer"
              >
                {parsingBrief ? 'Parsing...' : 'Understand Brief'}
              </button>
            </div>

            {ambiguousDims && (
              <div className="flex flex-wrap items-center justify-between gap-2 bg-amber-950/40 border border-amber-800/70 rounded-lg px-3 py-1.5 text-[11px] text-amber-200">
                <span>{unitNote ?? 'Dimensions interpreted as Feet; confirm if Meters.'}</span>
                <div className="flex gap-1.5">
                  <button
                    type="button"
                    onClick={() => setAmbiguousDims(false)}
                    className="px-2 py-0.5 rounded bg-amber-600 text-white font-medium cursor-pointer"
                  >
                    Keep Feet
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setDimUnit('m');
                      setWidthM(Math.round(widthM / FT_TO_M));
                      setDepthM(Math.round(depthM / FT_TO_M));
                      setAmbiguousDims(false);
                    }}
                    className="px-2 py-0.5 rounded bg-slate-800 border border-slate-700 text-slate-200 cursor-pointer"
                  >
                    Switch to Meters
                  </button>
                </div>
              </div>
            )}

            {parsedSummary.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {parsedSummary.map((item, idx) => (
                  <span
                    key={idx}
                    className="px-2 py-0.5 rounded-md bg-slate-950 border border-slate-800 text-[11px] text-emerald-300"
                  >
                    {item}
                  </span>
                ))}
              </div>
            )}
          </div>

          {/* Universal Client File Ingest */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragOver(true);
            }}
            onDragLeave={() => setIsDragOver(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragOver(false);
              const f = e.dataTransfer.files?.[0];
              if (f) void handleIngestDropOrPick(f);
            }}
            className={`rounded-xl border-2 border-dashed p-4 transition ${
              isDragOver
                ? 'border-sky-400 bg-sky-950/30'
                : 'border-slate-700 bg-slate-900/70'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="space-y-0.5">
                <div className="text-xs font-semibold text-amber-300 flex items-center gap-1.5">
                  <FileUp className="w-4 h-4" />
                  Universal Reverse-Engineering Ingest
                </div>
                <div className="text-[11px] text-slate-400">
                  Drop or select Sketch/Photo (.png/.jpg/.webp), PDF (.pdf), CAD (.dxf), BIM (.ifc), 3D Mesh (.glb/.obj/.stl), or .archproj
                </div>
              </div>
              <div className="flex items-center gap-2">
                <input
                  type="number"
                  step="0.5"
                  min={3}
                  max={1000}
                  value={ingestRefWidthM}
                  onChange={(e) => setIngestRefWidthM(e.target.value)}
                  placeholder="Ref W (m)"
                  className="w-24 bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-xs"
                  title="Optional reference width in meters for raster sketches"
                />
                <label className="cursor-pointer inline-flex items-center gap-1.5 bg-slate-800 hover:bg-slate-700 border border-slate-600 px-3 py-1.5 rounded-lg text-xs font-medium text-white">
                  <Upload className="w-3.5 h-3.5 text-sky-400" />
                  Ingest File
                  <input
                    type="file"
                    accept=".png,.jpg,.jpeg,.webp,.pdf,.dxf,.ifc,.glb,.gltf,.obj,.stl,.archproj"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      e.target.value = '';
                      if (f) void handleIngestDropOrPick(f);
                    }}
                    className="hidden"
                  />
                </label>
              </div>
            </div>
          </div>

          {/* Core Identity & Typology */}
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
            <h2 className="text-base font-semibold flex items-center gap-2 text-amber-300">
              <Sparkles className="w-4 h-4" />
              Stage 1 — Site, Typology & Program Wizard
            </h2>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="col-span-2">
                <label className="block text-xs text-slate-400 mb-1">Project Name</label>
                <input
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                  required
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Typology</label>
                <select
                  value={typology}
                  onChange={(e) => setTypology(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value="residential">Residential</option>
                  <option value="cafe">Specialty Cafe</option>
                  <option value="office">Commercial Office</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Bedrooms (BHK)</label>
                <select
                  value={bhk}
                  onChange={(e) => setBhk(Number(e.target.value))}
                  disabled={typology !== 'residential'}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm disabled:opacity-40"
                >
                  <option value={1}>1 BHK</option>
                  <option value={2}>2 BHK</option>
                  <option value={3}>3 BHK</option>
                  <option value={4}>4 BHK</option>
                  <option value={5}>5 BHK</option>
                  <option value={6}>6 BHK</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Total Levels</label>
                <select
                  value={numFloors}
                  onChange={(e) => setNumFloors(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value={1}>Ground Only (G)</option>
                  <option value={2}>{hasStiltParking ? 'Stilt + 1' : 'Duplex (G + 1)'}</option>
                  <option value={3}>{hasStiltParking ? 'Stilt + 2' : 'Triplex (G + 2)'}</option>
                  <option value={4}>{hasStiltParking ? 'Stilt + 3' : '4 Storeys (G + 3)'}</option>
                  <option value={5}>{hasStiltParking ? 'Stilt + 4 + Lift' : '5 Storeys + Lift'}</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Architectural Theme</label>
                <select
                  value={themeId}
                  onChange={(e) => setThemeId(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  {THEME_PRESET_OPTIONS.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Target Budget (Optional)</label>
                <input
                  type="number"
                  value={targetBudget}
                  onChange={(e) => setTargetBudget(e.target.value)}
                  placeholder={currency === 'INR' ? 'e.g. 8500000' : 'e.g. 450000'}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-4 pt-1 text-xs">
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={hasStiltParking}
                  onChange={(e) => {
                    setHasStiltParking(e.target.checked);
                    if (e.target.checked && numFloors < 2) setNumFloors(2);
                  }}
                  className="accent-sky-500"
                />
                <Car className="w-3.5 h-3.5 text-sky-400" /> Stilt Parking
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={includeGarden}
                  onChange={(e) => setIncludeGarden(e.target.checked)}
                  className="accent-emerald-500"
                />
                <Trees className="w-3.5 h-3.5 text-emerald-400" /> Garden & Trees
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={includeCourtyard}
                  onChange={(e) => setIncludeCourtyard(e.target.checked)}
                  className="accent-amber-500"
                />
                Central Courtyard (OTS)
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={includeStudy}
                  onChange={(e) => setIncludeStudy(e.target.checked)}
                  className="accent-sky-500"
                />
                Home Study
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={doubleHeight}
                  onChange={(e) => setDoubleHeight(e.target.checked)}
                  className="accent-sky-500"
                />
                Double-Height Void
              </label>
              <label className="inline-flex items-center gap-1.5 cursor-pointer text-slate-200">
                <input
                  type="checkbox"
                  checked={curvedBay}
                  onChange={(e) => setCurvedBay(e.target.checked)}
                  className="accent-sky-500"
                />
                Curved Living Bay
              </label>
            </div>
          </div>

          {/* Plot Geometry */}
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-slate-200">Plot Boundary & Dimensions</h3>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <div className="inline-flex rounded-md border border-slate-700 overflow-hidden">
                  {(['m', 'ft'] as const).map((u) => (
                    <button
                      key={u}
                      type="button"
                      onClick={() => setDimUnit(u)}
                      className={`px-2 py-0.5 cursor-pointer ${
                        dimUnit === u
                          ? 'bg-amber-500/25 text-amber-200 font-semibold'
                          : 'bg-slate-950 text-slate-400'
                      }`}
                    >
                      {u}
                    </button>
                  ))}
                </div>
                {(['rect', 'trap', 'poly'] as const).map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setShapeMode(m)}
                    className={`px-2.5 py-1 rounded-md border cursor-pointer ${
                      shapeMode === m
                        ? 'bg-sky-500/20 border-sky-400 text-sky-300'
                        : 'bg-slate-950 border-slate-700 text-slate-400'
                    }`}
                  >
                    {m === 'rect' ? 'Rectangle' : m === 'trap' ? 'Trapezoid' : 'L/Custom Polygon'}
                  </button>
                ))}
              </div>
            </div>

            {shapeMode === 'poly' ? (
              <div>
                <label className="block text-[11px] text-slate-400 mb-1">
                  Polygon Vertices (x_mm,y_mm; ...)
                </label>
                <input
                  value={polyText}
                  onChange={(e) => setPolyText(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-mono"
                />
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div>
                  <label className="block text-xs text-slate-400 mb-1">
                    Front Width ({dimUnit})
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min={dimUnit === 'ft' ? 15 : 5}
                    max={dimUnit === 'ft' ? 3280 : 1000}
                    value={displayDim(widthM)}
                    onChange={(e) => setWidthM(toMeters(Number(e.target.value)))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                  />
                </div>
                <div>
                  <label className="block text-xs text-slate-400 mb-1">
                    Plot Depth ({dimUnit})
                  </label>
                  <input
                    type="number"
                    step="0.1"
                    min={dimUnit === 'ft' ? 18 : 6}
                    max={dimUnit === 'ft' ? 3280 : 1000}
                    value={displayDim(depthM)}
                    onChange={(e) => setDepthM(toMeters(Number(e.target.value)))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                  />
                </div>
                {shapeMode === 'trap' && (
                  <>
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">
                        Rear Width ({dimUnit})
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        min={dimUnit === 'ft' ? 12 : 4}
                        max={dimUnit === 'ft' ? 3280 : 1000}
                        value={displayDim(rearWidthM)}
                        onChange={(e) => setRearWidthM(toMeters(Number(e.target.value)))}
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">
                        Skew Offset ({dimUnit})
                      </label>
                      <input
                        type="number"
                        step="0.1"
                        min={dimUnit === 'ft' ? -820 : -250}
                        max={dimUnit === 'ft' ? 820 : 250}
                        value={displayDim(skewOffsetM)}
                        onChange={(e) => setSkewOffsetM(toMeters(Number(e.target.value)))}
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                      />
                    </div>
                  </>
                )}
              </div>
            )}

            <div className="grid grid-cols-2 gap-3 pt-1">
              <div>
                <label className="flex items-center justify-between text-xs text-slate-400 mb-1">
                  <span className="flex items-center gap-1">
                    <Compass className="w-3.5 h-3.5 text-amber-400" /> True North Angle
                  </span>
                  <span className="text-slate-200 font-mono">{northDeg}°</span>
                </label>
                <input
                  type="range"
                  min={0}
                  max={355}
                  step={5}
                  value={northDeg}
                  onChange={(e) => setNorthDeg(Number(e.target.value))}
                  className="w-full accent-amber-400"
                />
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">
                  Abutting Road Width (m)
                </label>
                <input
                  type="number"
                  step="0.5"
                  min={3}
                  max={45}
                  value={roadWidthM}
                  onChange={(e) => setRoadWidthM(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                />
              </div>
            </div>
          </div>

          {/* Municipal DCR Pack, Vastu & Soil/Cost */}
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
            <h3 className="text-sm font-semibold text-slate-200">
              Municipal DCR Pack, Vastu & Cost Basis
            </h3>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Regulation Pack</label>
                <select
                  value={dcrPackId}
                  onChange={(e) => handlePackChange(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  {DCR_PACKS.map((p) => (
                    <option key={p.pack_id} value={p.pack_id}>
                      {p.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Vastu Shastra Mode</label>
                <select
                  value={vastuMode}
                  onChange={(e) => setVastuMode(e.target.value as VastuMode)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value="off">Off</option>
                  <option value="advisory">Advisory (Weighted + Scorecard)</option>
                  <option value="strict">Strict</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Finish Specification</label>
                <select
                  value={finishTier}
                  onChange={(e) => setFinishTier(e.target.value as FinishTier)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value="economy">Economy Spec</option>
                  <option value="standard">Standard Spec</option>
                  <option value="luxury">Luxury Architectural Spec</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Soil SBC Condition</label>
                <select
                  value={soilType}
                  onChange={(e) => setSoilType(e.target.value as SoilType)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value="normal">Normal Red/Alluvial (SBC ≥150 kPa)</option>
                  <option value="black_cotton">Black Cotton / Expansive (+14% substructure)</option>
                  <option value="rocky">Hard Rock (+6% excavation)</option>
                  <option value="unknown">Unknown / Unverified (+8% risk)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">Cost Currency</label>
                <select
                  value={currency}
                  onChange={(e) => {
                    const nextCur = e.target.value as CurrencyCode;
                    setCurrency(nextCur);
                    setCityKey(CITY_OPTIONS[nextCur]?.[0]?.key ?? 'bengaluru');
                  }}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  <option value="INR">INR (₹)</option>
                  <option value="USD">USD ($)</option>
                  <option value="EUR">EUR (€)</option>
                  <option value="GBP">GBP (£)</option>
                </select>
              </div>
              <div>
                <label className="block text-xs text-slate-400 mb-1">City Cost Index & Climate</label>
                <select
                  value={cityKey}
                  onChange={(e) => setCityKey(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-sm"
                >
                  {activeCityOptions.map((c) => (
                    <option key={c.key} value={c.key}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            {selectedPack && (
              <div className="text-[11px] text-amber-200/80 bg-amber-950/30 border border-amber-900/50 rounded-lg p-2.5">
                {selectedPack.advisory_note}
              </div>
            )}

            <div>
              <button
                type="button"
                onClick={() => setUseCustomBylaws(!useCustomBylaws)}
                className="text-xs text-sky-400 hover:text-sky-300 flex items-center gap-1 cursor-pointer"
              >
                <SlidersHorizontal className="w-3.5 h-3.5" />
                {useCustomBylaws ? 'Hide Custom Setbacks & FAR' : 'Override Municipal Setbacks / FAR'}
              </button>
              {useCustomBylaws && (
                <div className="grid grid-cols-3 sm:grid-cols-6 gap-2 mt-2 pt-2 border-t border-slate-800">
                  <div>
                    <label className="block text-[10px] text-slate-400">Front (m)</label>
                    <input
                      type="number"
                      step="0.25"
                      value={sbFront}
                      onChange={(e) => setSbFront(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400">Rear (m)</label>
                    <input
                      type="number"
                      step="0.25"
                      value={sbRear}
                      onChange={(e) => setSbRear(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400">Left (m)</label>
                    <input
                      type="number"
                      step="0.25"
                      value={sbLeft}
                      onChange={(e) => setSbLeft(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400">Right (m)</label>
                    <input
                      type="number"
                      step="0.25"
                      value={sbRight}
                      onChange={(e) => setSbRight(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400">Max FAR</label>
                    <input
                      type="number"
                      step="0.1"
                      value={customFar}
                      onChange={(e) => setCustomFar(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                  <div>
                    <label className="block text-[10px] text-slate-400">Cov %</label>
                    <input
                      type="number"
                      step="5"
                      value={customCov}
                      onChange={(e) => setCustomCov(Number(e.target.value))}
                      className="w-full bg-slate-950 border border-slate-700 rounded px-2 py-1 text-xs"
                    />
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Right Interactive Site Preview + Generate CTA */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex-1 flex flex-col">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Interactive Site & Road Frontage
              </span>
              <span className="text-xs font-mono text-emerald-400">
                {plotAreaSqm.toFixed(1)} m² ({(plotAreaSqm * 10.7639).toFixed(0)} sq.ft)
              </span>
            </div>

            <div className="flex items-center justify-between gap-2 mb-2 text-[11px]">
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setEdgeClickMode('primary')}
                  className={`px-2 py-0.5 rounded border cursor-pointer ${
                    edgeClickMode === 'primary'
                      ? 'bg-amber-500/20 border-amber-400 text-amber-200'
                      : 'bg-slate-950 border-slate-700 text-slate-400'
                  }`}
                >
                  Click Edge: Main Road
                </button>
                <button
                  type="button"
                  onClick={() => setEdgeClickMode('secondary')}
                  className={`px-2 py-0.5 rounded border cursor-pointer ${
                    edgeClickMode === 'secondary'
                      ? 'bg-sky-500/20 border-sky-400 text-sky-200'
                      : 'bg-slate-950 border-slate-700 text-slate-400'
                  }`}
                >
                  + Corner Road
                </button>
              </div>
              {additionalRoadEdges.length > 0 && (
                <span className="text-sky-300 font-medium">
                  Corner Lot ({additionalRoadEdges.length + 1} Roads)
                </span>
              )}
            </div>

            <div className="flex-1 min-h-64 bg-slate-950 rounded-lg border border-slate-800 overflow-hidden relative flex items-center justify-center">
              <svg
                viewBox={`${previewBounds.minX} ${previewBounds.minY} ${previewBounds.w} ${previewBounds.h}`}
                className="w-full h-full max-h-80"
              >
                <polygon
                  points={polygonMm
                    .map(([x, y]) => `${x},${previewBounds.maxY - y + previewBounds.minY}`)
                    .join(' ')}
                  fill="#0f2942"
                  stroke="#334155"
                  strokeWidth="90"
                />
                {polygonMm.map((pt, idx) => {
                  const nxt = polygonMm[(idx + 1) % polygonMm.length];
                  const x1 = pt[0];
                  const y1 = previewBounds.maxY - pt[1] + previewBounds.minY;
                  const x2 = nxt[0];
                  const y2 = previewBounds.maxY - nxt[1] + previewBounds.minY;
                  const isMain = idx === frontageEdgeIndex;
                  const isSec = additionalRoadEdges.includes(idx);
                  return (
                    <g key={idx} onClick={() => togglePlotEdge(idx)} className="cursor-pointer">
                      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="transparent" strokeWidth="650" />
                      <line
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={isMain ? '#f59e0b' : isSec ? '#38bdf8' : '#22c55e'}
                        strokeWidth={isMain || isSec ? 230 : 120}
                        strokeDasharray={isSec ? '420,240' : undefined}
                      />
                    </g>
                  );
                })}
              </svg>
              <div className="absolute top-3 right-3 flex flex-col items-center bg-slate-900/90 border border-slate-700 rounded-full p-2">
                <div
                  style={{ transform: `rotate(${northDeg}deg)` }}
                  className="text-amber-400 font-bold text-xs leading-none"
                >
                  ▲ N
                </div>
              </div>
              <div className="absolute bottom-2 left-3 text-[11px] text-amber-300">
                Amber = Main Road ({roadWidthM}m)
                {additionalRoadEdges.length ? ' • Blue = Secondary Road' : ''}
              </div>
            </div>

            <button
              type="submit"
              disabled={isBusy}
              className="mt-4 w-full py-2.5 px-4 rounded-xl bg-gradient-to-r from-sky-500 to-indigo-500 hover:from-sky-400 hover:to-indigo-400 disabled:opacity-50 text-white font-semibold text-sm shadow-lg transition cursor-pointer"
            >
              {isBusy
                ? 'Solving Constraints & Compiling BIM...'
                : 'Synthesize RealizedBIM & Verify Code'}
            </button>
          </div>
        </div>
      </div>
    </form>
  );
};
