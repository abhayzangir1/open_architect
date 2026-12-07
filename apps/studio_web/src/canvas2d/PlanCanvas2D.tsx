import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Stage, Layer, Line, Rect, Text, Arc, Circle, Group } from 'react-konva';
import RBush from 'rbush';
import { Lock, Unlock, Ruler, PenTool, Layers, Maximize2, Trash2, Move, Wand2 } from 'lucide-react';
import type {
  DCELVertex,
  FurnitureItem,
  LevelBand,
  OpeningHost,
  RealizedBIM,
  SiteSpec,
  SpaceVolume,
  UnitSystem,
  WallSegment,
} from '../types';

interface SnapItem {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  x_mm: number;
  y_mm: number;
}

type DisciplineLayer =
  | 'arch'
  | 'structure'
  | 'plumbing'
  | 'electrical'
  | 'furniture'
  | 'landscape'
  | 'all';

interface Props {
  site: SiteSpec;
  bim: RealizedBIM;
  floorIndex: number;
  studioMode: boolean;
  unitSystem: UnitSystem;
  fetchElevationSvg?: (view: 'front' | 'right' | 'rear' | 'left' | 'section') => Promise<string>;
  onWallDrag: (wallId: string, dxMm: number, dyMm: number) => Promise<void>;
  onTogglePinRoom: (roomId: string, pinned: boolean) => Promise<void>;
  onOpeningAction?: (payload: {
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
  }) => Promise<void>;
  onInsertRoom?: (
    roomType: 'bedroom' | 'study' | 'bathroom' | 'balcony' | 'pooja' | 'utility' | 'dining' | 'living',
    label: string,
    areaSqm: number
  ) => Promise<void>;
  onMoveFurniture?: (itemId: string, dxMm: number, dyMm: number) => Promise<void>;
  onConvertSketch?: (file: File) => Promise<void>;
}

const OPENING_BLOCK_OPTIONS = [
  { id: 'D_MAIN_1050', label: 'Main Door (1050×2100)', type: 'main_door', w: 1050, h: 2100, sill: 0 },
  { id: 'D_ROOM_900', label: 'Room Door (900×2100)', type: 'room_door', w: 900, h: 2100, sill: 0 },
  { id: 'D_BATH_750', label: 'Bath Door (750×2100)', type: 'bath_door', w: 750, h: 2100, sill: 0 },
  { id: 'D_SLIDE_2400', label: 'Sliding Door (2400×2100)', type: 'sliding_door', w: 2400, h: 2100, sill: 0 },
  { id: 'W_LARGE_2100', label: 'Large Window (2100×1350)', type: 'window', w: 2100, h: 1350, sill: 850 },
  { id: 'W_STD_1500', label: 'Std Window (1500×1200)', type: 'window', w: 1500, h: 1200, sill: 900 },
  { id: 'W_KITCHEN_1200', label: 'Kitchen Window (1200×1050)', type: 'window', w: 1200, h: 1050, sill: 1050 },
  { id: 'V_BATH_600', label: 'Ventilator (600×600)', type: 'ventilator', w: 600, h: 600, sill: 1500 },
];

const ROOM_FILLS: Record<string, string> = {
  living: '#1d3557',
  dining: '#264653',
  kitchen: '#4a3022',
  master_bedroom: '#31255a',
  bedroom: '#26294a',
  study: '#243b4a',
  bathroom: '#173e47',
  wc: '#173e47',
  pooja: '#4f3a15',
  staircase: '#3d2c42',
  elevator: '#4338ca',
  corridor: '#1e293b',
  foyer: '#1e293b',
  utility: '#2a3441',
  balcony: '#1b382e',
  parking: '#1f2937',
  cafe: '#432818',
  office: '#1e3a5f',
  reception: '#243b53',
  conference: '#2c3e50',
  ots: '#134e4a',
};

function discretizeWallPts(
  w: WallSegment,
  va: DCELVertex,
  vb: DCELVertex
): [number, number][] {
  if (w.kind === 'circular_arc' && w.arc_center_mm && w.arc_radius_mm) {
    const [cx, cy] = w.arc_center_mm;
    const r = w.arc_radius_mm;
    const a0 = Math.atan2(va.y_mm - cy, va.x_mm - cx);
    let a1 = Math.atan2(vb.y_mm - cy, vb.x_mm - cx);
    if (w.arc_ccw !== false) {
      while (a1 <= a0) a1 += Math.PI * 2;
    } else {
      while (a1 >= a0) a1 -= Math.PI * 2;
    }
    const pts: [number, number][] = [];
    const steps = 16;
    for (let i = 0; i <= steps; i++) {
      const a = a0 + ((a1 - a0) * i) / steps;
      pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
    }
    return pts;
  }
  if (w.kind === 'cubic_spline' && w.spline_ctrl_mm && w.spline_ctrl_mm.length >= 2) {
    const p0: [number, number] = [va.x_mm, va.y_mm];
    const p1 = w.spline_ctrl_mm[0];
    const p2 = w.spline_ctrl_mm[1];
    const p3: [number, number] = [vb.x_mm, vb.y_mm];
    const pts: [number, number][] = [];
    const steps = 16;
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const u = 1 - t;
      pts.push([
        u * u * u * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t * t * t * p3[0],
        u * u * u * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t * t * t * p3[1],
      ]);
    }
    return pts;
  }
  return [
    [va.x_mm, va.y_mm],
    [vb.x_mm, vb.y_mm],
  ];
}

function evalPolylineAtU(
  pts: [number, number][],
  u: number
): { pos: [number, number]; tan: [number, number] } {
  if (pts.length < 2) return { pos: pts[0] ?? [0, 0], tan: [1, 0] };
  const segLens: number[] = [];
  let total = 0;
  for (let i = 0; i < pts.length - 1; i++) {
    const d = Math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1]);
    segLens.push(d);
    total += d;
  }
  if (total < 1e-3) return { pos: pts[0], tan: [1, 0] };
  const target = Math.max(0, Math.min(1, u)) * total;
  let acc = 0;
  for (let i = 0; i < segLens.length; i++) {
    const sl = segLens[i];
    if (acc + sl >= target || i === segLens.length - 1) {
      const frac = sl > 1e-3 ? (target - acc) / sl : 0;
      const ax = pts[i][0];
      const ay = pts[i][1];
      const bx = pts[i + 1][0];
      const by = pts[i + 1][1];
      const len = Math.max(1e-3, sl);
      return {
        pos: [ax + (bx - ax) * frac, ay + (by - ay) * frac],
        tan: [(bx - ax) / len, (by - ay) / len],
      };
    }
    acc += sl;
  }
  return { pos: pts[pts.length - 1], tan: [1, 0] };
}

export const PlanCanvas2D: React.FC<Props> = ({
  site,
  bim,
  floorIndex,
  studioMode,
  unitSystem,
  fetchElevationSvg,
  onWallDrag,
  onTogglePinRoom,
  onOpeningAction,
  onInsertRoom,
  onMoveFurniture,
  onConvertSketch,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const [size, setSize] = useState({ width: 800, height: 600 });
  const [scale, setScale] = useState(0.035);
  const [pan, setPan] = useState({ x: 140, y: 520 });
  const [viewMode, setViewMode] = useState<'plan' | 'elevation' | 'section'>('plan');
  const [elevView, setElevView] = useState<'front' | 'right' | 'rear' | 'left'>('front');
  const [disciplineLayer, setDisciplineLayer] = useState<DisciplineLayer>('all');
  const [svgBlobUrl, setSvgBlobUrl] = useState<string | null>(null);
  const [tool, setTool] = useState<'select' | 'measure' | 'sketch'>('select');
  const [onionSkin, setOnionSkin] = useState(true);
  const [selectedRoomId, setSelectedRoomId] = useState<string | null>(null);
  const [selectedOpeningId, setSelectedOpeningId] = useState<string | null>(null);
  const [selectedWallId, setSelectedWallId] = useState<string | null>(null);
  const [selectedFurnitureId, setSelectedFurnitureId] = useState<string | null>(null);
  const [measurePts, setMeasurePts] = useState<[number, number][]>([]);
  const [sketchStrokes, setSketchStrokes] = useState<[number, number][][]>([]);
  const [isSketching, setIsSketching] = useState(false);
  const [convertingSketch, setConvertingSketch] = useState(false);

  const levelsList = useMemo(
    () => Object.values(bim.levels ?? {}).sort((a, b) => a.floor_index - b.floor_index),
    [bim.levels]
  );

  const activeLevel: LevelBand | undefined = useMemo(
    () => levelsList.find((lv) => lv.floor_index === floorIndex) ?? levelsList[0],
    [levelsList, floorIndex]
  );

  const groundLevel: LevelBand | undefined = useMemo(
    () => levelsList.find((lv) => lv.floor_index === 0) ?? levelsList[0],
    [levelsList]
  );

  const levelId = activeLevel?.level_id ?? 'L0';
  const groundLevelId = groundLevel?.level_id ?? 'L0';

  const levelVerts = useMemo(
    () => bim.vertices?.[levelId] ?? {},
    [bim.vertices, levelId]
  );
  const groundVerts = useMemo(
    () => bim.vertices?.[groundLevelId] ?? {},
    [bim.vertices, groundLevelId]
  );

  const levelSpaces: SpaceVolume[] = useMemo(
    () =>
      Object.values(bim.spaces ?? {}).filter(
        (s) => s.level_id === levelId || s.floor_index === floorIndex
      ),
    [bim.spaces, levelId, floorIndex]
  );

  const levelWalls: WallSegment[] = useMemo(
    () => Object.values(bim.walls ?? {}).filter((w) => w.level_id === levelId),
    [bim.walls, levelId]
  );

  const groundWalls: WallSegment[] = useMemo(
    () => Object.values(bim.walls ?? {}).filter((w) => w.level_id === groundLevelId),
    [bim.walls, groundLevelId]
  );

  const levelWallIds = useMemo(() => new Set(levelWalls.map((w) => w.wall_id)), [levelWalls]);

  const levelOpenings: OpeningHost[] = useMemo(
    () => Object.values(bim.openings ?? {}).filter((op) => levelWallIds.has(op.wall_id)),
    [bim.openings, levelWallIds]
  );

  const levelFurniture: FurnitureItem[] = useMemo(
    () => Object.values(bim.furniture ?? {}).filter((f) => f.level_id === levelId),
    [bim.furniture, levelId]
  );

  const levelVoids = useMemo(
    () => Object.values(bim.slab_voids ?? {}).filter((sv) => sv.level_id === levelId),
    [bim.slab_voids, levelId]
  );

  useEffect(() => {
    if (viewMode === 'plan' || !fetchElevationSvg) {
      setSvgBlobUrl(null);
      return;
    }
    let active = true;
    let objectUrl: string | null = null;
    fetchElevationSvg(viewMode === 'section' ? 'section' : elevView)
      .then((svgText) => {
        if (!active) return;
        const blob = new Blob([svgText], { type: 'image/svg+xml' });
        objectUrl = URL.createObjectURL(blob);
        setSvgBlobUrl(objectUrl);
      })
      .catch(() => {
        if (active) setSvgBlobUrl(null);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [viewMode, elevView, bim.rev_sha256, fetchElevationSvg]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        setSize({
          width: Math.max(320, Math.floor(entry.contentRect.width)),
          height: Math.max(320, Math.floor(entry.contentRect.height)),
        });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const fitView = () => {
    const pts = site.plot_polygon_mm?.length
      ? site.plot_polygon_mm
      : levelSpaces.flatMap((s) => s.polygon_mm);
    if (!pts.length) return;
    const minX = Math.min(...pts.map((p) => p[0]));
    const maxX = Math.max(...pts.map((p) => p[0]));
    const minY = Math.min(...pts.map((p) => p[1]));
    const maxY = Math.max(...pts.map((p) => p[1]));
    const spanX = Math.max(4000, maxX - minX);
    const spanY = Math.max(4000, maxY - minY);
    const nextScale = Math.min((size.width * 0.76) / spanX, (size.height * 0.76) / spanY);
    const cx = (minX + maxX) * 0.5;
    const cy = (minY + maxY) * 0.5;
    setScale(nextScale);
    setPan({
      x: size.width * 0.5 - cx * nextScale,
      y: size.height * 0.5 + cy * nextScale,
    });
  };

  useEffect(() => {
    fitView();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [size.width, size.height, bim.branch_id, bim.project_id]);

  const snapIndex = useMemo(() => {
    const tree = new RBush<SnapItem>();
    const items: SnapItem[] = Object.values(levelVerts).map((v) => ({
      minX: v.x_mm - 200,
      minY: v.y_mm - 200,
      maxX: v.x_mm + 200,
      maxY: v.y_mm + 200,
      x_mm: v.x_mm,
      y_mm: v.y_mm,
    }));
    tree.load(items);
    return tree;
  }, [levelVerts]);

  const toScreen = (xMm: number, yMm: number): [number, number] => [
    pan.x + xMm * scale,
    pan.y - yMm * scale,
  ];

  const toWorld = (sx: number, sy: number): [number, number] => [
    Math.round((sx - pan.x) / scale),
    Math.round((pan.y - sy) / scale),
  ];

  const snapWorldPoint = (xMm: number, yMm: number): [number, number] => {
    const hits = snapIndex.search({
      minX: xMm - 250,
      minY: yMm - 250,
      maxX: xMm + 250,
      maxY: yMm + 250,
    });
    if (hits.length > 0) {
      return [hits[0].x_mm, hits[0].y_mm];
    }
    return [Math.round(xMm / 100) * 100, Math.round(yMm / 100) * 100];
  };

  const fmtArea = (sqm: number) =>
    unitSystem === 'imperial' ? `${(sqm * 10.7639).toFixed(0)} sq.ft` : `${sqm.toFixed(1)} m²`;

  const fmtDim = (mm: number) => {
    if (unitSystem === 'imperial') {
      const totalIn = mm / 25.4;
      const ft = Math.floor(totalIn / 12);
      const inch = Math.round(totalIn % 12);
      return `${ft}'-${inch}"`;
    }
    return `${(mm / 1000).toFixed(2)} m`;
  };

  const handleWheel = (e: { evt: WheelEvent }) => {
    e.evt.preventDefault();
    const stage = containerRef.current?.getBoundingClientRect();
    if (!stage) return;
    const mx = e.evt.clientX - stage.left;
    const my = e.evt.clientY - stage.top;
    const factor = e.evt.deltaY < 0 ? 1.12 : 0.89;
    const nextScale = Math.max(0.004, Math.min(0.3, scale * factor));
    const [wx, wy] = toWorld(mx, my);
    setScale(nextScale);
    setPan({ x: mx - wx * nextScale, y: my + wy * nextScale });
  };

  const handleStageMouseDown = (e: {
    evt: MouseEvent;
    target?: { getStage?: () => unknown };
  }) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    const sx = e.evt.clientX - rect.left;
    const sy = e.evt.clientY - rect.top;
    const [wx, wy] = toWorld(sx, sy);

    if (tool === 'measure') {
      const snapped = snapWorldPoint(wx, wy);
      setMeasurePts((prev) => (prev.length >= 2 ? [snapped] : [...prev, snapped]));
    } else if (tool === 'sketch') {
      setIsSketching(true);
      setSketchStrokes((prev) => [...prev, [[wx, wy]]]);
    } else if (e.target?.getStage && e.target === e.target.getStage()) {
      setSelectedRoomId(null);
      setSelectedOpeningId(null);
      setSelectedWallId(null);
      setSelectedFurnitureId(null);
    }
  };

  const handleStageMouseMove = (e: { evt: MouseEvent }) => {
    if (tool !== 'sketch' || !isSketching) return;
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    const sx = e.evt.clientX - rect.left;
    const sy = e.evt.clientY - rect.top;
    const [wx, wy] = toWorld(sx, sy);
    setSketchStrokes((prev) => {
      const next = [...prev];
      const last = next[next.length - 1];
      if (last) {
        next[next.length - 1] = [...last, [wx, wy]];
      }
      return next;
    });
  };

  const handleStageMouseUp = () => {
    if (isSketching) setIsSketching(false);
  };

  const handleConvertSketchToPlan = async () => {
    if (!onConvertSketch || sketchStrokes.length === 0 || convertingSketch) return;
    const allPts = sketchStrokes.flat();
    if (allPts.length < 2) return;
    setConvertingSketch(true);
    try {
      const xs = allPts.map((p) => p[0]);
      const ys = allPts.map((p) => p[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const spanX = Math.max(500, maxX - minX);
      const spanY = Math.max(500, maxY - minY);

      const canvasSize = 1024;
      const pad = 96;
      const drawArea = canvasSize - pad * 2;
      const fitScale = Math.min(drawArea / spanX, drawArea / spanY);
      const offX = (canvasSize - spanX * fitScale) * 0.5;
      const offY = (canvasSize - spanY * fitScale) * 0.5;

      const canvas = document.createElement('canvas');
      canvas.width = canvasSize;
      canvas.height = canvasSize;
      const ctx = canvas.getContext('2d');
      if (!ctx) throw new Error('2D canvas context unavailable');

      ctx.fillStyle = '#ffffff';
      ctx.fillRect(0, 0, canvasSize, canvasSize);
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 6;
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';

      for (const stroke of sketchStrokes) {
        if (stroke.length < 2) continue;
        ctx.beginPath();
        stroke.forEach(([wx, wy], idx) => {
          const cx = offX + (wx - minX) * fitScale;
          const cy = canvasSize - offY - (wy - minY) * fitScale;
          if (idx === 0) ctx.moveTo(cx, cy);
          else ctx.lineTo(cx, cy);
        });
        ctx.stroke();
      }

      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob((b) => {
          if (b) resolve(b);
          else reject(new Error('Failed to encode sketch PNG'));
        }, 'image/png');
      });
      const file = new File([blob], 'freehand_sketch_plan.png', { type: 'image/png' });
      await onConvertSketch(file);
      setSketchStrokes([]);
      setTool('select');
    } finally {
      setConvertingSketch(false);
    }
  };

  const measureInfo = useMemo(() => {
    if (measurePts.length !== 2) return null;
    const [[x1, y1], [x2, y2]] = measurePts;
    const dist = Math.hypot(x2 - x1, y2 - y1);
    const angle = ((Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI + 360) % 360;
    return { dist, angle };
  }, [measurePts]);

  const selectedRoom = selectedRoomId ? bim.spaces?.[selectedRoomId] ?? null : null;
  const selectedOpening = selectedOpeningId ? bim.openings?.[selectedOpeningId] ?? null : null;
  const selectedFurniture = selectedFurnitureId
    ? bim.furniture?.[selectedFurnitureId] ?? null
    : null;

  const showFurniture =
    disciplineLayer === 'all' || disciplineLayer === 'arch' || disciplineLayer === 'furniture';
  const showLandscape =
    disciplineLayer === 'all' || disciplineLayer === 'arch' || disciplineLayer === 'landscape';
  const showStructure = disciplineLayer === 'all' || disciplineLayer === 'structure';
  const showPlumbing = disciplineLayer === 'all' || disciplineLayer === 'plumbing';
  const showElectrical = disciplineLayer === 'all' || disciplineLayer === 'electrical';

  const eng = bim.engineering_package;

  return (
    <div ref={containerRef} className="relative w-full h-full bg-slate-950 overflow-hidden select-none">
      {/* Top-Left Drafting & Discipline Layer Toolbar */}
      <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center gap-1.5 bg-slate-900/92 backdrop-blur border border-slate-700 rounded-xl p-1.5 shadow-lg">
        {fetchElevationSvg && (
          <div className="flex items-center bg-slate-950 border border-slate-700 rounded-lg p-0.5 mr-1">
            {(
              [
                { id: 'plan', label: '2D Plan' },
                { id: 'elevation', label: 'Elevations' },
                { id: 'section', label: 'Section A–A' },
              ] as const
            ).map((vm) => (
              <button
                key={vm.id}
                type="button"
                onClick={() => setViewMode(vm.id)}
                className={`px-2 py-1 rounded-md text-xs font-medium transition cursor-pointer ${
                  viewMode === vm.id
                    ? 'bg-amber-500 text-slate-950'
                    : 'text-slate-300 hover:bg-slate-800'
                }`}
              >
                {vm.label}
              </button>
            ))}
          </div>
        )}

        {viewMode === 'elevation' && fetchElevationSvg && (
          <div className="flex items-center bg-slate-950 border border-slate-700 rounded-lg p-0.5 mr-1">
            {(
              [
                { id: 'front', label: 'Front (S)' },
                { id: 'right', label: 'Right (E)' },
                { id: 'rear', label: 'Rear (N)' },
                { id: 'left', label: 'Left (W)' },
              ] as const
            ).map((ev) => (
              <button
                key={ev.id}
                type="button"
                onClick={() => setElevView(ev.id)}
                className={`px-2 py-1 rounded-md text-[11px] font-medium transition cursor-pointer ${
                  elevView === ev.id
                    ? 'bg-sky-500 text-white'
                    : 'text-slate-300 hover:bg-slate-800'
                }`}
              >
                {ev.label}
              </button>
            ))}
          </div>
        )}

        {viewMode === 'plan' && (
          <>
            <div className="flex flex-wrap bg-slate-950 rounded-lg p-0.5 border border-slate-800 mr-1">
              {(
                [
                  { id: 'all', label: 'All Layers' },
                  { id: 'arch', label: 'Arch' },
                  { id: 'structure', label: 'S-Grid/Struct' },
                  { id: 'plumbing', label: 'Plumbing' },
                  { id: 'electrical', label: 'Electrical' },
                  { id: 'furniture', label: 'Furn/Light' },
                  { id: 'landscape', label: 'Landscape' },
                ] as const
              ).map((dl) => (
                <button
                  key={dl.id}
                  type="button"
                  onClick={() => setDisciplineLayer(dl.id)}
                  className={`px-2 py-1 rounded-md text-[11px] font-medium transition cursor-pointer ${
                    disciplineLayer === dl.id
                      ? 'bg-emerald-500 text-slate-950'
                      : 'text-slate-300 hover:bg-slate-800'
                  }`}
                >
                  {dl.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={() => setTool('select')}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium cursor-pointer ${
                tool === 'select' ? 'bg-sky-500 text-white' : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              Select / Drag
            </button>
            <button
              type="button"
              onClick={() => {
                setTool('measure');
                setMeasurePts([]);
              }}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1 cursor-pointer ${
                tool === 'measure'
                  ? 'bg-amber-500 text-slate-950'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              <Ruler className="w-3.5 h-3.5" /> Measure
            </button>
            <button
              type="button"
              onClick={() => setTool('sketch')}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1 cursor-pointer ${
                tool === 'sketch'
                  ? 'bg-emerald-500 text-slate-950'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              <PenTool className="w-3.5 h-3.5" /> Sketch
            </button>

            {floorIndex > 0 && (
              <button
                type="button"
                onClick={() => setOnionSkin(!onionSkin)}
                className={`px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1 cursor-pointer ${
                  onionSkin ? 'bg-indigo-500/30 text-indigo-300' : 'text-slate-400'
                }`}
              >
                <Layers className="w-3.5 h-3.5" /> Onion Skin
              </button>
            )}

            {studioMode && onInsertRoom && (
              <div className="flex items-center gap-1 pl-1 border-l border-slate-700">
                <button
                  type="button"
                  onClick={() => onInsertRoom('balcony', 'Sitout Balcony', 4.5)}
                  className="px-2 py-1 rounded-md text-[11px] bg-emerald-950/60 hover:bg-emerald-900/70 border border-emerald-700/70 text-emerald-300 cursor-pointer"
                >
                  + Balcony
                </button>
                <button
                  type="button"
                  onClick={() => onInsertRoom('study', 'Study / Office', 8.0)}
                  className="px-2 py-1 rounded-md text-[11px] bg-sky-950/60 hover:bg-sky-900/70 border border-sky-700/70 text-sky-300 cursor-pointer"
                >
                  + Study
                </button>
                <button
                  type="button"
                  onClick={() => onInsertRoom('bathroom', 'Extra Bath', 3.5)}
                  className="px-2 py-1 rounded-md text-[11px] bg-indigo-950/60 hover:bg-indigo-900/70 border border-indigo-700/70 text-indigo-300 cursor-pointer"
                >
                  + Bath
                </button>
              </div>
            )}

            <button
              type="button"
              onClick={fitView}
              className="px-2 py-1 rounded-lg text-xs text-slate-300 hover:bg-slate-800 cursor-pointer"
              title="Fit Plan"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
            {sketchStrokes.length > 0 && (
              <>
                {onConvertSketch && (
                  <button
                    type="button"
                    disabled={convertingSketch}
                    onClick={() => void handleConvertSketchToPlan()}
                    className="px-2.5 py-1 rounded-lg text-xs font-semibold bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white flex items-center gap-1 cursor-pointer"
                    title="Rasterize freehand strokes and ingest into BIM floorplan"
                  >
                    <Wand2 className="w-3.5 h-3.5" />
                    {convertingSketch ? 'Converting...' : 'Convert Sketch to Plan'}
                  </button>
                )}
                <button
                  type="button"
                  disabled={convertingSketch}
                  onClick={() => setSketchStrokes([])}
                  className="px-2 py-1 rounded-lg text-xs text-rose-300 hover:bg-slate-800 cursor-pointer disabled:opacity-50"
                >
                  Clear Ink
                </button>
              </>
            )}
          </>
        )}
      </div>

      {viewMode !== 'plan' && fetchElevationSvg ? (
        <div className="w-full h-full flex items-center justify-center p-4 pt-16 bg-slate-950">
          {svgBlobUrl ? (
            <img
              src={svgBlobUrl}
              alt={viewMode === 'elevation' ? `Architectural ${elevView} Elevation` : 'Cross-Section A-A'}
              className="w-full h-full object-contain rounded-lg border border-slate-800 bg-slate-900/40"
            />
          ) : (
            <div className="text-xs text-slate-400">Rendering architectural SVG drawing...</div>
          )}
        </div>
      ) : null}

      {/* Selected Room Inspector & Pin Pill */}
      {viewMode === 'plan' && selectedRoom && !selectedOpening && !selectedFurniture && (
        <div className="absolute bottom-3 right-3 z-10 max-w-md bg-slate-900/95 border border-slate-700 rounded-xl px-3 py-2 flex items-center gap-3 shadow-lg">
          <div className="min-w-0">
            <div className="text-xs font-semibold text-white">{selectedRoom.label}</div>
            <div className="text-[11px] text-slate-400">
              {fmtArea(selectedRoom.area_sqm)} • Min width {fmtDim(selectedRoom.min_inscribed_width_mm || 2400)} • Vastu{' '}
              {selectedRoom.vastu_zone}
            </div>
            {bim.rationales?.[selectedRoom.space_id]?.placement_reason && (
              <div
                className="text-[10px] text-sky-300/90 mt-0.5 truncate"
                title={bim.rationales[selectedRoom.space_id].placement_reason}
              >
                {bim.rationales[selectedRoom.space_id].placement_reason}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={() => onTogglePinRoom(selectedRoom.space_id, !selectedRoom.pinned_by_user)}
            className={`px-2.5 py-1 rounded-lg text-xs font-medium flex items-center gap-1 cursor-pointer ${
              selectedRoom.pinned_by_user
                ? 'bg-amber-500/20 border border-amber-400 text-amber-300'
                : 'bg-slate-800 border border-slate-700 text-slate-300'
            }`}
          >
            {selectedRoom.pinned_by_user ? (
              <>
                <Lock className="w-3 h-3" /> Pinned
              </>
            ) : (
              <>
                <Unlock className="w-3 h-3" /> Pin Room
              </>
            )}
          </button>
        </div>
      )}

      {/* Opening Inspector Pill */}
      {viewMode === 'plan' && selectedOpening && onOpeningAction && (
        <div className="absolute bottom-3 right-3 z-10 bg-slate-900/95 border border-amber-500/60 rounded-xl px-3 py-2 flex flex-wrap items-center gap-2 shadow-lg max-w-lg">
          <div className="mr-1">
            <div className="text-xs font-semibold text-amber-300 capitalize">
              {selectedOpening.opening_type.replace('_', ' ')} ({selectedOpening.opening_id})
            </div>
            <div className="text-[11px] text-slate-400">
              {fmtDim(selectedOpening.width_mm)} × {fmtDim(selectedOpening.height_mm)} • Offset{' '}
              {Math.round(selectedOpening.u_pos * 100)}%
            </div>
          </div>
          <button
            type="button"
            onClick={() =>
              onOpeningAction({
                op: 'upsert_opening',
                opening_id: selectedOpening.opening_id,
                wall_id: selectedOpening.wall_id,
                opening_type: selectedOpening.opening_type,
                block_id: selectedOpening.block_id,
                width_mm: selectedOpening.width_mm,
                height_mm: selectedOpening.height_mm,
                sill_mm: selectedOpening.sill_mm,
                swing_sign: selectedOpening.swing_sign,
                u_pos: Math.max(0.12, +(selectedOpening.u_pos - 0.1).toFixed(2)),
              })
            }
            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-200 cursor-pointer"
          >
            Slide -10%
          </button>
          <button
            type="button"
            onClick={() =>
              onOpeningAction({
                op: 'upsert_opening',
                opening_id: selectedOpening.opening_id,
                wall_id: selectedOpening.wall_id,
                opening_type: selectedOpening.opening_type,
                block_id: selectedOpening.block_id,
                width_mm: selectedOpening.width_mm,
                height_mm: selectedOpening.height_mm,
                sill_mm: selectedOpening.sill_mm,
                swing_sign: selectedOpening.swing_sign,
                u_pos: Math.min(0.88, +(selectedOpening.u_pos + 0.1).toFixed(2)),
              })
            }
            className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-200 cursor-pointer"
          >
            Slide +10%
          </button>
          {selectedOpening.opening_type.includes('door') && (
            <button
              type="button"
              onClick={() =>
                onOpeningAction({
                  op: 'flip_opening_swing',
                  opening_id: selectedOpening.opening_id,
                })
              }
              className="px-2 py-1 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/50 text-[11px] text-amber-200 cursor-pointer"
            >
              Flip Swing
            </button>
          )}
          <select
            value={selectedOpening.block_id}
            onChange={(e) => {
              const opt = OPENING_BLOCK_OPTIONS.find((o) => o.id === e.target.value);
              if (!opt) return;
              onOpeningAction({
                op: 'upsert_opening',
                opening_id: selectedOpening.opening_id,
                wall_id: selectedOpening.wall_id,
                opening_type: opt.type,
                block_id: opt.id,
                width_mm: opt.w,
                height_mm: opt.h,
                sill_mm: opt.sill,
                u_pos: selectedOpening.u_pos,
                swing_sign: selectedOpening.swing_sign,
              });
            }}
            className="bg-slate-950 border border-slate-700 rounded px-1.5 py-1 text-[11px] text-slate-200"
            aria-label="Opening block size"
          >
            {!OPENING_BLOCK_OPTIONS.some((o) => o.id === selectedOpening.block_id) && (
              <option value={selectedOpening.block_id}>{selectedOpening.block_id}</option>
            )}
            {OPENING_BLOCK_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={() => {
              void onOpeningAction({ op: 'delete_opening', opening_id: selectedOpening.opening_id });
              setSelectedOpeningId(null);
            }}
            className="px-2 py-1 rounded bg-rose-950/70 hover:bg-rose-900 border border-rose-700 text-[11px] text-rose-200 flex items-center gap-1 cursor-pointer"
            title="Delete Opening"
          >
            <Trash2 className="w-3 h-3" /> Delete
          </button>
          <button
            type="button"
            onClick={() => setSelectedOpeningId(null)}
            className="px-1.5 py-0.5 rounded text-xs text-slate-400 hover:text-white cursor-pointer"
            aria-label="Close opening inspector"
          >
            ×
          </button>
        </div>
      )}

      {/* Wall Inspector Pill (+ Add Door / Window directly onto selected wall) */}
      {viewMode === 'plan' &&
        selectedWallId &&
        bim.walls?.[selectedWallId] &&
        !selectedOpening &&
        onOpeningAction && (
          <div className="absolute bottom-3 right-3 z-10 bg-slate-900/95 border border-cyan-500/60 rounded-xl px-3 py-2 flex flex-wrap items-center gap-2 shadow-lg max-w-md">
            <div className="mr-1">
              <div className="text-xs font-semibold text-cyan-300">Wall ({selectedWallId})</div>
              <div className="text-[11px] text-slate-400">Drag wall in 2D or insert opening</div>
            </div>
            <button
              type="button"
              onClick={() =>
                onOpeningAction({
                  op: 'insert_opening',
                  wall_id: selectedWallId,
                  opening_type: 'room_door',
                  block_id: 'D_ROOM_900',
                  width_mm: 900,
                  height_mm: 2100,
                  sill_mm: 0,
                  u_pos: 0.5,
                  swing_sign: 1,
                })
              }
              className="px-2 py-1 rounded bg-amber-500/20 hover:bg-amber-500/30 border border-amber-500/50 text-[11px] text-amber-200 cursor-pointer"
            >
              + Door
            </button>
            <button
              type="button"
              onClick={() =>
                onOpeningAction({
                  op: 'insert_opening',
                  wall_id: selectedWallId,
                  opening_type: 'window',
                  block_id: 'W_STD_1500',
                  width_mm: 1500,
                  height_mm: 1200,
                  sill_mm: 900,
                  u_pos: 0.5,
                })
              }
              className="px-2 py-1 rounded bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/50 text-[11px] text-sky-200 cursor-pointer"
            >
              + Window
            </button>
            <button
              type="button"
              onClick={() => setSelectedWallId(null)}
              className="px-1.5 py-0.5 rounded text-xs text-slate-400 hover:text-white cursor-pointer"
              aria-label="Close wall inspector"
            >
              ×
            </button>
          </div>
        )}

      {/* Furniture Nudge Inspector */}
      {viewMode === 'plan' && selectedFurniture && onMoveFurniture && (
        <div className="absolute bottom-3 right-3 z-10 bg-slate-900/95 border border-emerald-500/60 rounded-xl px-3 py-2 flex items-center gap-2 shadow-lg">
          <Move className="w-3.5 h-3.5 text-emerald-400" />
          <div className="text-xs text-white font-medium mr-1">
            {selectedFurniture.label || selectedFurniture.category}
          </div>
          {(
            [
              ['-X', -200, 0],
              ['+X', 200, 0],
              ['+Y', 0, 200],
              ['-Y', 0, -200],
            ] as const
          ).map(([lbl, dx, dy]) => (
            <button
              key={lbl}
              type="button"
              onClick={() => onMoveFurniture(selectedFurniture.item_id, dx, dy)}
              className="px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-[11px] text-slate-200 cursor-pointer"
            >
              {lbl}
            </button>
          ))}
          <button
            type="button"
            onClick={() => setSelectedFurnitureId(null)}
            className="px-1.5 py-0.5 rounded text-xs text-slate-400 hover:text-white cursor-pointer"
          >
            ×
          </button>
        </div>
      )}

      {/* Ruler Readout */}
      {viewMode === 'plan' && measureInfo && (
        <div className="absolute bottom-10 left-3 z-10 bg-amber-500 text-slate-950 font-mono text-xs font-bold px-3 py-1.5 rounded-lg shadow">
          Distance: {fmtDim(measureInfo.dist)} | Angle: {measureInfo.angle.toFixed(1)}°
        </div>
      )}

      <div className="absolute bottom-2 left-3 z-10 text-[10px] text-slate-500 pointer-events-none">
        SCHEMATIC CONCEPT ONLY — NOT FOR CONSTRUCTION (Rev {bim.revision_id} • {levelId})
      </div>

      {viewMode === 'plan' && (
        <Stage
          width={size.width}
          height={size.height}
          draggable={tool === 'select'}
          onDragEnd={(e) => {
            if (e.target === e.target.getStage()) {
              setPan({ x: pan.x + e.target.x(), y: pan.y + e.target.y() });
              e.target.position({ x: 0, y: 0 });
            }
          }}
          onWheel={handleWheel}
          onMouseDown={handleStageMouseDown}
          onMouseMove={handleStageMouseMove}
          onMouseUp={handleStageMouseUp}
        >
          {/* Landscape & Furniture/Lighting Layer */}
          <Layer>
            {showLandscape &&
              floorIndex === 0 &&
              (bim.landscape_features ?? []).map((li) => {
                if ((li.kind === 'lawn' || li.kind === 'paver_driveway') && li.polygon_mm.length >= 3) {
                  return (
                    <Line
                      key={`land2d_${li.feature_id}`}
                      points={li.polygon_mm.flatMap(([x, y]) => toScreen(x, y))}
                      closed
                      fill={li.kind === 'lawn' ? '#14532d' : '#334155'}
                      opacity={li.kind === 'lawn' ? 0.35 : 0.45}
                      stroke={li.kind === 'lawn' ? '#22c55e' : '#64748b'}
                      strokeWidth={1}
                      dash={li.kind === 'paver_driveway' ? [4, 4] : undefined}
                      listening={false}
                    />
                  );
                }
                if (li.kind === 'tree') {
                  const [tx, ty] = toScreen(li.x_mm, li.y_mm);
                  const tr = Math.max(7, li.width_mm * 0.48 * scale);
                  return (
                    <Group key={`tree2d_${li.feature_id}`} x={tx} y={ty} listening={false}>
                      <Circle radius={tr} fill="#15803d" opacity={0.35} stroke="#4ade80" strokeWidth={1.2} />
                      <Circle radius={Math.max(2.5, tr * 0.22)} fill="#92400e" opacity={0.8} />
                    </Group>
                  );
                }
                return null;
              })}

            {showFurniture &&
              levelFurniture.map((item) => {
                const [fx, fy] = toScreen(item.x_mm, item.y_mm);
                const wPx = Math.max(8, item.width_mm * scale);
                const dPx = Math.max(8, item.depth_mm * scale);
                const isSel = selectedFurnitureId === item.item_id;
                const cat = item.category;
                return (
                  <Group
                    key={item.item_id}
                    x={fx}
                    y={fy}
                    rotation={-item.rotation_deg}
                    onClick={(e) => {
                      e.cancelBubble = true;
                      setSelectedRoomId(null);
                      setSelectedOpeningId(null);
                      setSelectedWallId(null);
                      setSelectedFurnitureId(item.item_id);
                    }}
                  >
                    <Rect
                      x={-wPx / 2}
                      y={-dPx / 2}
                      width={wPx}
                      height={dPx}
                      stroke={isSel ? '#34d399' : '#64748b'}
                      strokeWidth={isSel ? 1.8 : 1}
                      fill={item.color_hex || '#475569'}
                      opacity={isSel ? 0.65 : 0.35}
                      cornerRadius={cat.includes('sofa') || cat.includes('bed') ? 3 : 1}
                    />
                    {cat.includes('bed') && (
                      <>
                        <Rect
                          x={-wPx * 0.36}
                          y={-dPx * 0.42}
                          width={wPx * 0.3}
                          height={dPx * 0.16}
                          fill="#e2e8f0"
                          opacity={0.7}
                          listening={false}
                        />
                        <Rect
                          x={wPx * 0.06}
                          y={-dPx * 0.42}
                          width={wPx * 0.3}
                          height={dPx * 0.16}
                          fill="#e2e8f0"
                          opacity={0.7}
                          listening={false}
                        />
                      </>
                    )}
                    {cat.includes('dining') && (
                      <Circle
                        x={0}
                        y={0}
                        radius={Math.max(2, Math.min(wPx, dPx) * 0.15)}
                        fill="#f59e0b"
                        opacity={0.55}
                        listening={false}
                      />
                    )}
                  </Group>
                );
              })}

            {showFurniture &&
              Object.values(bim.lighting ?? {})
                .filter((lt) => lt.level_id === levelId)
                .map((lt) => {
                  const [lx, ly] = toScreen(lt.x_mm, lt.y_mm);
                  return (
                    <Circle
                      key={lt.fixture_id}
                      x={lx}
                      y={ly}
                      radius={3.5}
                      fill="#fde047"
                      stroke="#78350f"
                      strokeWidth={0.8}
                      opacity={0.85}
                      listening={false}
                    />
                  );
                })}
          </Layer>

          {/* Architectural Layer */}
          <Layer>
            {site.plot_polygon_mm?.length >= 3 && (
              <Line
                points={site.plot_polygon_mm.flatMap(([x, y]) => toScreen(x, y))}
                closed
                stroke="#22c55e"
                strokeWidth={2}
                dash={[8, 6]}
                listening={false}
              />
            )}

            {bim.buildable_envelope_mm?.length >= 3 && (
              <Line
                points={bim.buildable_envelope_mm.flatMap(([x, y]) => toScreen(x, y))}
                closed
                stroke="#f59e0b"
                strokeWidth={1.3}
                dash={[5, 5]}
                listening={false}
              />
            )}

            {/* Onion-skin Floor 0 underlay */}
            {onionSkin && floorIndex > 0 && (
              <Group opacity={0.28} listening={false}>
                {groundWalls.map((w) => {
                  const vs = groundVerts[w.v_start];
                  const ve = groundVerts[w.v_end];
                  if (!vs || !ve) return null;
                  const pts = discretizeWallPts(w, vs, ve).flatMap(([x, y]) => toScreen(x, y));
                  return (
                    <Line
                      key={`onion_${w.wall_id}`}
                      points={pts}
                      stroke="#818cf8"
                      strokeWidth={Math.max(2, w.thickness_mm * scale)}
                      dash={[4, 4]}
                    />
                  );
                })}
              </Group>
            )}

            {/* Spaces / Rooms */}
            {levelSpaces.map((rm) => {
              if (!rm.polygon_mm?.length) return null;
              const pts = rm.polygon_mm.flatMap(([x, y]) => toScreen(x, y));
              const cx = rm.polygon_mm.reduce((a, p) => a + p[0], 0) / rm.polygon_mm.length;
              const cy = rm.polygon_mm.reduce((a, p) => a + p[1], 0) / rm.polygon_mm.length;
              const [scx, scy] = toScreen(cx, cy);
              const isSel = selectedRoomId === rm.space_id;
              const roomWpx = Math.max(44, (rm.min_inscribed_width_mm || 2400) * scale);
              const labelFont = Math.max(8, Math.min(11, roomWpx / 8.5));
              const subFont = Math.max(7, Math.min(9.5, roomWpx / 10));

              return (
                <Group
                  key={rm.space_id}
                  onClick={() => {
                    setSelectedOpeningId(null);
                    setSelectedWallId(null);
                    setSelectedFurnitureId(null);
                    setSelectedRoomId(rm.space_id);
                  }}
                >
                  <Line
                    points={pts}
                    closed
                    fill={ROOM_FILLS[rm.room_type] ?? '#1f2937'}
                    opacity={isSel ? 0.92 : 0.72}
                    stroke={isSel ? '#38bdf8' : '#334155'}
                    strokeWidth={isSel ? 2 : 0.8}
                  />
                  <Text
                    x={scx - roomWpx / 2}
                    y={scy - labelFont - 2}
                    width={roomWpx}
                    align="center"
                    ellipsis
                    wrap="none"
                    text={`${rm.label}${rm.pinned_by_user ? ' 🔒' : ''}`}
                    fontSize={labelFont}
                    fontStyle="bold"
                    fill="#f8fafc"
                  />
                  <Text
                    x={scx - roomWpx / 2}
                    y={scy + 2}
                    width={roomWpx}
                    align="center"
                    ellipsis
                    wrap="none"
                    text={`${fmtArea(rm.area_sqm)} [${rm.vastu_zone}]`}
                    fontSize={subFont}
                    fill="#94a3b8"
                  />
                </Group>
              );
            })}

            {/* Stair / Elevator Cores (core.x_mm, core.y_mm is CENTER of footprint) */}
            {Object.values(bim.cores ?? {})
              .filter((c) => c.floors.includes(floorIndex))
              .map((core) => {
                const sx0 = core.x_mm - core.width_mm * 0.5;
                const sy0 = core.y_mm - core.length_mm * 0.5;
                const sx1 = core.x_mm + core.width_mm * 0.5;
                const sy1 = core.y_mm + core.length_mm * 0.5;
                const [px0, py0] = toScreen(sx0, sy1);
                const wPx = core.width_mm * scale;
                const hPx = core.length_mm * scale;
                const treads: number[][] = [];
                const arrowLines: number[][] = [];
                const stairKind = (core.stair_kind || 'dog_legged').toLowerCase();

                if (stairKind === 'straight') {
                  const runStart = sy0 + 40;
                  const runEnd = sy1 - 40;
                  const nSteps = Math.max(8, core.num_risers);
                  for (let t = 0; t <= nSteps; t++) {
                    const yStep = runStart + (t * (runEnd - runStart)) / nSteps;
                    treads.push([...toScreen(sx0 + 60, yStep), ...toScreen(sx1 - 60, yStep)]);
                  }
                  const ax = core.x_mm;
                  const ay0 = runStart + 90;
                  const ay1 = runEnd - 90;
                  arrowLines.push([...toScreen(ax, ay0), ...toScreen(ax, ay1)]);
                  arrowLines.push([
                    ...toScreen(ax - 120, ay1 - 140),
                    ...toScreen(ax, ay1),
                    ...toScreen(ax + 120, ay1 - 140),
                  ]);
                } else if (stairKind === 'l_shaped' || stairKind === 'quarter_turn') {
                  const flightW = Math.min(core.width_mm * 0.46, core.length_mm * 0.46, 1050);
                  const n1 = Math.max(4, Math.floor(core.num_risers / 2));
                  const n2 = Math.max(4, core.num_risers - n1);
                  const y1Start = sy0 + 40;
                  const y1End = sy1 - flightW;
                  for (let t = 0; t <= n1; t++) {
                    const yStep = y1Start + (t * (y1End - y1Start)) / n1;
                    treads.push([...toScreen(sx0 + 40, yStep), ...toScreen(sx0 + flightW - 40, yStep)]);
                  }
                  const x2Start = sx0 + flightW;
                  const x2End = sx1 - 40;
                  for (let t = 0; t <= n2; t++) {
                    const xStep = x2Start + (t * (x2End - x2Start)) / n2;
                    treads.push([...toScreen(xStep, sy1 - flightW + 40), ...toScreen(xStep, sy1 - 40)]);
                  }
                  const lx = sx0 + flightW * 0.5;
                  const ly = sy1 - flightW * 0.5;
                  arrowLines.push([
                    ...toScreen(lx, y1Start + 60),
                    ...toScreen(lx, ly),
                    ...toScreen(x2End - 60, ly),
                  ]);
                  arrowLines.push([
                    ...toScreen(x2End - 190, ly + 110),
                    ...toScreen(x2End - 60, ly),
                    ...toScreen(x2End - 190, ly - 110),
                  ]);
                } else {
                  const midX = core.x_mm;
                  const landH = Math.min(1000, Math.max(600, core.length_mm * 0.34));
                  const runLen = Math.max(600, core.length_mm - landH - 80);
                  const yStart = sy0 + 40;
                  const yRunEnd = yStart + runLen;
                  const nSteps = Math.max(5, Math.floor(core.num_risers / 2));
                  for (let t = 0; t <= nSteps; t++) {
                    const yStep = yStart + (t * runLen) / nSteps;
                    treads.push([...toScreen(sx0 + 60, yStep), ...toScreen(midX - 40, yStep)]);
                    treads.push([...toScreen(midX + 40, yStep), ...toScreen(sx1 - 60, yStep)]);
                  }
                  treads.push([...toScreen(sx0 + 40, yRunEnd), ...toScreen(sx1 - 40, yRunEnd)]);
                  const lx = sx0 + (midX - sx0) * 0.5;
                  const rx = midX + (sx1 - midX) * 0.5;
                  const ly = sy1 - landH * 0.5;
                  arrowLines.push([
                    ...toScreen(lx, yStart + 70),
                    ...toScreen(lx, ly),
                    ...toScreen(rx, ly),
                    ...toScreen(rx, yStart + 70),
                  ]);
                  arrowLines.push([
                    ...toScreen(rx - 110, yStart + 190),
                    ...toScreen(rx, yStart + 70),
                    ...toScreen(rx + 110, yStart + 190),
                  ]);
                }

                return (
                  <Group key={core.core_id} listening={false}>
                    <Rect
                      x={px0}
                      y={py0}
                      width={wPx}
                      height={hPx}
                      fill="#1e1b4b"
                      opacity={0.45}
                      stroke="#f59e0b"
                      strokeWidth={1.2}
                    />
                    {treads.map((pts, i) => (
                      <Line key={i} points={pts} stroke="#fbbf24" strokeWidth={1} opacity={0.85} />
                    ))}
                    {arrowLines.map((pts, i) => (
                      <Line key={`arr_${i}`} points={pts} stroke="#38bdf8" strokeWidth={1.3} opacity={0.9} />
                    ))}
                  </Group>
                );
              })}

            {/* Slab Voids */}
            {levelVoids.map((sv) => (
              <Line
                key={sv.void_id}
                points={sv.polygon_mm.flatMap(([x, y]) => toScreen(x, y))}
                closed
                stroke="#fb7185"
                strokeWidth={1.5}
                dash={[6, 4]}
                listening={false}
              />
            ))}

            {/* Walls (Draggable in 2D!) */}
            {levelWalls.map((w) => {
              const vs = levelVerts[w.v_start];
              const ve = levelVerts[w.v_end];
              if (!vs || !ve) return null;
              const worldPts = discretizeWallPts(w, vs, ve);
              const screenPts = worldPts.flatMap(([x, y]) => toScreen(x, y));
              const isOpenBay = w.wall_type === 'open_bay';
              const isParapet = w.wall_type === 'parapet';
              const strokePx = isOpenBay
                ? Math.max(2, 90 * scale)
                : isParapet
                  ? Math.max(2.5, 130 * scale)
                  : Math.max(3, w.thickness_mm * scale);
              const isWallSel = selectedWallId === w.wall_id;
              return (
                <Line
                  key={w.wall_id}
                  points={screenPts}
                  stroke={
                    isWallSel
                      ? '#22d3ee'
                      : w.pinned_by_user
                        ? '#fbbf24'
                        : isOpenBay
                          ? '#38bdf8'
                          : isParapet
                            ? '#93c5fd'
                            : '#f8fafc'
                  }
                  strokeWidth={strokePx}
                  dash={isOpenBay ? [10, 8] : undefined}
                  opacity={isOpenBay ? 0.72 : 1}
                  lineCap="square"
                  draggable={tool === 'select' && w.kind !== 'circular_arc'}
                  onClick={(e) => {
                    e.cancelBubble = true;
                    setSelectedOpeningId(null);
                    setSelectedRoomId(null);
                    setSelectedFurnitureId(null);
                    setSelectedWallId(w.wall_id);
                  }}
                  onDragEnd={(e) => {
                    const dxPx = e.target.x();
                    const dyPx = e.target.y();
                    e.target.position({ x: 0, y: 0 });
                    const dxMm = Math.round(dxPx / scale);
                    const dyMm = Math.round(-dyPx / scale);
                    if (Math.abs(dxMm) >= 40 || Math.abs(dyMm) >= 40) {
                      void onWallDrag(w.wall_id, dxMm, dyMm);
                    }
                  }}
                />
              );
            })}

            {/* Doors & Windows */}
            {levelOpenings.map((op) => {
              const w = bim.walls?.[op.wall_id];
              if (!w) return null;
              const vs = levelVerts[w.v_start];
              const ve = levelVerts[w.v_end];
              if (!vs || !ve) return null;
              const wpts = discretizeWallPts(w, vs, ve);
              const { pos, tan } = evalPolylineAtU(wpts, op.u_pos);
              const hw = op.width_mm * 0.5;
              const [p1x, p1y] = toScreen(pos[0] - tan[0] * hw, pos[1] - tan[1] * hw);
              const [p2x, p2y] = toScreen(pos[0] + tan[0] * hw, pos[1] + tan[1] * hw);
              const isDoor = op.opening_type.includes('door');
              const angDeg = -(Math.atan2(tan[1], tan[0]) * 180) / Math.PI;
              const isOpSel = selectedOpeningId === op.opening_id;
              const tag = op.schedule_tag || eng?.opening_tags?.[op.opening_id] || '';
              return (
                <Group
                  key={op.opening_id}
                  listening={tool === 'select'}
                  onClick={(e) => {
                    e.cancelBubble = true;
                    setSelectedRoomId(null);
                    setSelectedWallId(null);
                    setSelectedFurnitureId(null);
                    setSelectedOpeningId(op.opening_id);
                  }}
                >
                  <Line
                    points={[p1x, p1y, p2x, p2y]}
                    stroke="rgba(255,255,255,0.01)"
                    strokeWidth={Math.max(16, w.thickness_mm * scale * 2.4)}
                  />
                  <Line
                    points={[p1x, p1y, p2x, p2y]}
                    stroke={isOpSel ? '#f43f5e' : isDoor ? '#f59e0b' : '#38bdf8'}
                    strokeWidth={Math.max(isOpSel ? 6 : 4, w.thickness_mm * scale)}
                  />
                  {isDoor && op.opening_type !== 'sliding_door' && (
                    <Arc
                      x={p1x}
                      y={p1y}
                      innerRadius={op.width_mm * scale}
                      outerRadius={op.width_mm * scale}
                      angle={90}
                      rotation={angDeg - (op.swing_sign > 0 ? 90 : 0)}
                      stroke={isOpSel ? '#f43f5e' : '#f59e0b'}
                      strokeWidth={isOpSel ? 1.5 : 1}
                      opacity={0.78}
                    />
                  )}
                  {tag && (
                    <Text
                      x={(p1x + p2x) * 0.5 - 12}
                      y={(p1y + p2y) * 0.5 - 12}
                      width={24}
                      align="center"
                      text={tag}
                      fontSize={9}
                      fontStyle="bold"
                      fill={isDoor ? '#fcd34d' : '#7dd3fc'}
                      listening={false}
                    />
                  )}
                </Group>
              );
            })}

            {/* RCC Columns */}
            {(studioMode || showStructure) &&
              Object.values(bim.columns ?? {}).map((col) => {
                if (!col.floors.includes(floorIndex)) return null;
                const [cx, cy] = toScreen(col.x_mm, col.y_mm);
                const cw = Math.max(6, col.width_mm * scale);
                const cd = Math.max(6, col.depth_mm * scale);
                return (
                  <Rect
                    key={col.col_id}
                    x={cx - cw / 2}
                    y={cy - cd / 2}
                    width={cw}
                    height={cd}
                    fill="#ef4444"
                    stroke="#fecaca"
                    strokeWidth={1}
                    listening={false}
                  />
                );
              })}

            {/* Measure Ruler */}
            {measurePts.length > 0 && (
              <Group listening={false}>
                {measurePts.map((pt, i) => {
                  const [sx, sy] = toScreen(pt[0], pt[1]);
                  return <Circle key={i} x={sx} y={sy} radius={5} fill="#f59e0b" />;
                })}
                {measurePts.length === 2 && (
                  <Line
                    points={measurePts.flatMap(([x, y]) => toScreen(x, y))}
                    stroke="#f59e0b"
                    strokeWidth={2}
                    dash={[4, 4]}
                  />
                )}
              </Group>
            )}

            {/* Freehand Trace Ink */}
            {sketchStrokes.map((stroke, i) => (
              <Line
                key={`sk_${i}`}
                points={stroke.flatMap(([x, y]) => toScreen(x, y))}
                stroke="#34d399"
                strokeWidth={2.5}
                lineCap="round"
                lineJoin="round"
                tension={0.3}
                listening={false}
              />
            ))}
          </Layer>

          {/* Engineering Discipline Overlays (Structure / Plumbing / Electrical) */}
          {eng && (showStructure || showPlumbing || showElectrical) && (
            <Layer listening={false}>
              {showStructure && (
                <>
                  {floorIndex === 0 &&
                    (eng.footings ?? []).map((ft) =>
                      ft.polygon_mm.length >= 3 ? (
                        <Line
                          key={ft.footing_id}
                          points={ft.polygon_mm.flatMap(([x, y]) => toScreen(x, y))}
                          closed
                          fill="#1d4ed8"
                          opacity={0.22}
                          stroke={ft.is_eccentric || ft.is_combined ? '#f59e0b' : '#60a5fa'}
                          strokeWidth={1.3}
                          dash={ft.is_combined ? [5, 3] : undefined}
                        />
                      ) : null
                    )}
                  {(eng.structural_grids ?? []).map((gr) => {
                    const xs = (site.plot_polygon_mm?.length ? site.plot_polygon_mm : [[0, 0], [15000, 12000]]).map((p) => p[0]);
                    const ys = (site.plot_polygon_mm?.length ? site.plot_polygon_mm : [[0, 0], [15000, 12000]]).map((p) => p[1]);
                    const minX = Math.min(...xs) - 700;
                    const maxX = Math.max(...xs) + 700;
                    const minY = Math.min(...ys) - 700;
                    const maxY = Math.max(...ys) + 700;
                    const [x1, y1] =
                      gr.axis === 'X' ? toScreen(gr.coord_mm, minY) : toScreen(minX, gr.coord_mm);
                    const [x2, y2] =
                      gr.axis === 'X' ? toScreen(gr.coord_mm, maxY) : toScreen(maxX, gr.coord_mm);
                    return (
                      <Group key={gr.grid_id}>
                        <Line points={[x1, y1, x2, y2]} stroke="#f43f5e" strokeWidth={1} dash={[8, 4]} opacity={0.65} />
                        <Circle
                          x={gr.axis === 'X' ? x2 : x1 - 12}
                          y={gr.axis === 'X' ? y2 - 12 : y1}
                          radius={9}
                          fill="#0f172a"
                          stroke="#f43f5e"
                          strokeWidth={1.2}
                        />
                        <Text
                          x={(gr.axis === 'X' ? x2 : x1 - 12) - 9}
                          y={(gr.axis === 'X' ? y2 - 12 : y1) - 5}
                          width={18}
                          align="center"
                          text={gr.label}
                          fontSize={10}
                          fontStyle="bold"
                          fill="#fda4af"
                        />
                      </Group>
                    );
                  })}
                  {(eng.beams ?? [])
                    .filter((b) => b.floor_index === floorIndex)
                    .map((bm) => {
                      const [bx1, by1] = toScreen(bm.x1_mm, bm.y1_mm);
                      const [bx2, by2] = toScreen(bm.x2_mm, bm.y2_mm);
                      return (
                        <Group key={bm.beam_id}>
                          <Line
                            points={[bx1, by1, bx2, by2]}
                            stroke={bm.is_transfer ? '#f59e0b' : '#a855f7'}
                            strokeWidth={bm.is_transfer ? 3.2 : 2.0}
                            dash={bm.is_transfer ? [6, 4] : undefined}
                          />
                          <Text
                            x={(bx1 + bx2) * 0.5 - 32}
                            y={(by1 + by2) * 0.5 - 12}
                            width={64}
                            align="center"
                            text={bm.label}
                            fontSize={8.5}
                            fill={bm.is_transfer ? '#fcd34d' : '#d8b4fe'}
                          />
                        </Group>
                      );
                    })}
                </>
              )}

              {showElectrical && (
                <>
                  {(eng.electrical_circuits ?? [])
                    .filter((c) => c.floor_index === floorIndex && c.points_mm.length >= 2)
                    .map((ckt) => (
                      <Line
                        key={ckt.circuit_id}
                        points={ckt.points_mm.flatMap(([x, y]) => toScreen(x, y))}
                        stroke={ckt.kind === 'lighting' ? '#facc15' : '#ef4444'}
                        strokeWidth={1.2}
                        dash={[4, 3]}
                        opacity={0.75}
                      />
                    ))}
                  {(eng.electrical_nodes ?? [])
                    .filter((en) => en.floor_index === floorIndex)
                    .map((en) => {
                      const [ex, ey] = toScreen(en.x_mm, en.y_mm);
                      const isLight = en.kind === 'light' || en.kind === 'fan' || en.kind === 'switchboard';
                      return (
                        <Group key={en.node_id} x={ex} y={ey}>
                          {en.kind === 'db_panel' ? (
                            <Rect x={-6} y={-6} width={12} height={12} fill="#dc2626" stroke="#fecaca" strokeWidth={1.2} />
                          ) : (
                            <Circle
                              radius={en.kind === 'switchboard' ? 4.5 : 3.5}
                              fill={isLight ? '#facc15' : '#ef4444'}
                              stroke="#0f172a"
                              strokeWidth={1}
                            />
                          )}
                          {en.label && (
                            <Text x={6} y={-5} text={en.label} fontSize={8} fontStyle="bold" fill={isLight ? '#fef08a' : '#fca5a5'} />
                          )}
                        </Group>
                      );
                    })}
                </>
              )}

              {showPlumbing && (
                <>
                  {(eng.plumbing_pipes ?? [])
                    .filter((p) => p.floor_index === floorIndex || (floorIndex === 0 && p.floor_index === 0))
                    .map((pipe) => {
                      const [px1, py1] = toScreen(pipe.x1_mm, pipe.y1_mm);
                      const [px2, py2] = toScreen(pipe.x2_mm, pipe.y2_mm);
                      return (
                        <Line
                          key={pipe.pipe_id}
                          points={[px1, py1, px2, py2]}
                          stroke={
                            pipe.is_horizontal_transfer
                              ? '#fb923c'
                              : pipe.system === 'cold_water'
                                ? '#38bdf8'
                                : '#10b981'
                          }
                          strokeWidth={pipe.is_horizontal_transfer ? 2.5 : 1.7}
                          dash={pipe.is_horizontal_transfer ? [5, 3] : undefined}
                        />
                      );
                    })}
                  {(eng.plumbing_nodes ?? [])
                    .filter((pn) => pn.floor_index === floorIndex)
                    .map((pn) => {
                      const [px, py] = toScreen(pn.x_mm, pn.y_mm);
                      const isCold = pn.kind === 'cw_riser' || pn.kind === 'sump';
                      return (
                        <Group key={pn.node_id} x={px} y={py}>
                          <Circle radius={4.2} fill={isCold ? '#0ea5e9' : '#10b981'} stroke="#0f172a" strokeWidth={1} />
                          {pn.label && (
                            <Text x={6} y={-5} text={pn.label} fontSize={8} fontStyle="bold" fill={isCold ? '#7dd3fc' : '#6ee7b7'} />
                          )}
                        </Group>
                      );
                    })}
                </>
              )}
            </Layer>
          )}
        </Stage>
      )}
    </div>
  );
};
