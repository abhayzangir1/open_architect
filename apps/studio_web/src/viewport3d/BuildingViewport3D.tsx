import React, {
  Component,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Grid } from '@react-three/drei';
import * as THREE from 'three';
import type { OrbitControls as OrbitControlsImpl } from 'three-stdlib';
import { Sun, Scissors, Eye, Download, Camera } from 'lucide-react';
import { api } from '../api/client';
import type {
  ArchitecturalTheme,
  ExteriorFacadeSpec,
  FloorMaterialTag,
  OpeningHost,
  RealizedBIM,
  RoofFace3D,
  RoomInteriorSpec,
  SiteSpec,
  WallSegment,
} from '../types';

class ViewportErrorBoundary extends Component<
  { children: ReactNode },
  { hasError: boolean; message: string }
> {
  constructor(props: { children: ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(err: Error) {
    return { hasError: true, message: err.message };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="h-full w-full flex flex-col items-center justify-center bg-slate-950 text-slate-300 gap-2 p-6 text-center">
          <div className="text-sm font-semibold text-amber-300">3D WebGL Viewport Interrupted</div>
          <div className="text-xs text-slate-400 max-w-md">{this.state.message}</div>
          <button
            type="button"
            onClick={() => this.setState({ hasError: false, message: '' })}
            className="mt-2 px-3 py-1.5 rounded-lg bg-sky-600 hover:bg-sky-500 text-white text-xs font-medium cursor-pointer"
          >
            Reset 3D Viewport
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

interface Props {
  projectId: string;
  branchId?: string;
  site: SiteSpec;
  bim: RealizedBIM;
  activeFloorIndex: number;
  onExportGlb: () => void;
  onExportPng?: (pngBytes: Uint8Array) => void;
}

const UNIT_BOX = new THREE.BoxGeometry(1, 1, 1);
const UNIT_CYL = new THREE.CylinderGeometry(0.5, 0.5, 1, 14);
const UNIT_CONE = new THREE.ConeGeometry(0.5, 1, 14);
const UNIT_SPHERE = new THREE.SphereGeometry(0.5, 14, 10);

interface SubBoxSpec3D {
  x_mm: number;
  y_mm: number;
  z_mm: number;
  w_mm: number;
  d_mm: number;
  h_mm: number;
  color_hex: string;
  shape?: 'box' | 'cylinder' | 'cone' | 'sphere';
  rot_deg?: [number, number, number];
  emissive_hex?: string;
  opacity?: number;
  material_tag?: 'wood' | 'fabric' | 'metal' | 'stone' | 'ceramic' | 'emissive' | 'glass';
}

const BLOCK_SPECS_3D: Record<string, SubBoxSpec3D[]> = {
  bed_king: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 1960, d_mm: 2120, h_mm: 220, color_hex: '#6E4F37', material_tag: 'wood' },
    { x_mm: 0, y_mm: 20, z_mm: 220, w_mm: 1860, d_mm: 2020, h_mm: 280, color_hex: '#ECE7DD' },
    { x_mm: 0, y_mm: 320, z_mm: 470, w_mm: 1880, d_mm: 1380, h_mm: 60, color_hex: '#B8C4CC', material_tag: 'fabric' },
    { x_mm: 0, y_mm: -990, z_mm: 150, w_mm: 2040, d_mm: 120, h_mm: 900, color_hex: '#5C402C', material_tag: 'wood' },
    { x_mm: -450, y_mm: -730, z_mm: 500, w_mm: 720, d_mm: 400, h_mm: 130, color_hex: '#F8FAFC' },
    { x_mm: 450, y_mm: -730, z_mm: 500, w_mm: 720, d_mm: 400, h_mm: 130, color_hex: '#F8FAFC' },
    { x_mm: -1150, y_mm: -780, z_mm: 0, w_mm: 340, d_mm: 440, h_mm: 480, color_hex: '#6E4F37', material_tag: 'wood' },
    { x_mm: 1150, y_mm: -780, z_mm: 0, w_mm: 340, d_mm: 440, h_mm: 480, color_hex: '#6E4F37', material_tag: 'wood' },
    { x_mm: -1150, y_mm: -780, z_mm: 660, w_mm: 240, d_mm: 240, h_mm: 190, color_hex: '#FFF3D1', shape: 'cone', emissive_hex: '#FDE68A' },
    { x_mm: 1150, y_mm: -780, z_mm: 660, w_mm: 240, d_mm: 240, h_mm: 190, color_hex: '#FFF3D1', shape: 'cone', emissive_hex: '#FDE68A' },
  ],
  bed_queen: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 1660, d_mm: 2020, h_mm: 210, color_hex: '#7D5A3C', material_tag: 'wood' },
    { x_mm: 0, y_mm: 20, z_mm: 210, w_mm: 1580, d_mm: 1940, h_mm: 260, color_hex: '#EFEAE0' },
    { x_mm: 0, y_mm: 320, z_mm: 440, w_mm: 1600, d_mm: 1300, h_mm: 55, color_hex: '#A3B1BE', material_tag: 'fabric' },
    { x_mm: 0, y_mm: -940, z_mm: 140, w_mm: 1700, d_mm: 100, h_mm: 840, color_hex: '#6E4F37', material_tag: 'wood' },
    { x_mm: -380, y_mm: -700, z_mm: 470, w_mm: 620, d_mm: 360, h_mm: 120, color_hex: '#F8FAFC' },
    { x_mm: 380, y_mm: -700, z_mm: 470, w_mm: 620, d_mm: 360, h_mm: 120, color_hex: '#F8FAFC' },
  ],
  sofa: [
    { x_mm: 0, y_mm: -280, z_mm: 90, w_mm: 2100, d_mm: 840, h_mm: 330, color_hex: '#7E8994', material_tag: 'fabric' },
    { x_mm: 0, y_mm: -610, z_mm: 110, w_mm: 2100, d_mm: 190, h_mm: 720, color_hex: '#68737E', material_tag: 'fabric' },
    { x_mm: -520, y_mm: -450, z_mm: 420, w_mm: 360, d_mm: 140, h_mm: 340, color_hex: '#D97706' },
    { x_mm: 520, y_mm: -450, z_mm: 420, w_mm: 360, d_mm: 140, h_mm: 340, color_hex: '#E5E7EB' },
  ],
  coffee_table: [
    { x_mm: 0, y_mm: 0, z_mm: 360, w_mm: 1080, d_mm: 640, h_mm: 40, color_hex: '#CBD5E1', opacity: 0.45 },
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 980, d_mm: 540, h_mm: 360, color_hex: '#5C402C', material_tag: 'wood' },
  ],
  media_console: [
    { x_mm: 0, y_mm: 0, z_mm: 220, w_mm: 1800, d_mm: 380, h_mm: 360, color_hex: '#5C402C', material_tag: 'wood' },
    { x_mm: 0, y_mm: -120, z_mm: 820, w_mm: 1380, d_mm: 45, h_mm: 780, color_hex: '#0F172A', emissive_hex: '#1E293B' },
  ],
  dining_table: [
    { x_mm: 0, y_mm: 0, z_mm: 710, w_mm: 1620, d_mm: 920, h_mm: 50, color_hex: '#6D4C35', material_tag: 'wood' },
    { x_mm: -650, y_mm: -320, z_mm: 0, w_mm: 75, d_mm: 75, h_mm: 710, color_hex: '#27272A', shape: 'cylinder', material_tag: 'metal' },
    { x_mm: 650, y_mm: -320, z_mm: 0, w_mm: 75, d_mm: 75, h_mm: 710, color_hex: '#27272A', shape: 'cylinder', material_tag: 'metal' },
    { x_mm: -650, y_mm: 320, z_mm: 0, w_mm: 75, d_mm: 75, h_mm: 710, color_hex: '#27272A', shape: 'cylinder', material_tag: 'metal' },
    { x_mm: 650, y_mm: 320, z_mm: 0, w_mm: 75, d_mm: 75, h_mm: 710, color_hex: '#27272A', shape: 'cylinder', material_tag: 'metal' },
    { x_mm: -420, y_mm: -560, z_mm: 0, w_mm: 420, d_mm: 400, h_mm: 450, color_hex: '#9CA3AF', material_tag: 'fabric' },
    { x_mm: 420, y_mm: -560, z_mm: 0, w_mm: 420, d_mm: 400, h_mm: 450, color_hex: '#9CA3AF', material_tag: 'fabric' },
    { x_mm: -420, y_mm: 560, z_mm: 0, w_mm: 420, d_mm: 400, h_mm: 450, color_hex: '#9CA3AF', material_tag: 'fabric' },
    { x_mm: 420, y_mm: 560, z_mm: 0, w_mm: 420, d_mm: 400, h_mm: 450, color_hex: '#9CA3AF', material_tag: 'fabric' },
  ],
  kitchen_counter: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 2200, d_mm: 620, h_mm: 820, color_hex: '#D6CFC3' },
    { x_mm: 0, y_mm: 0, z_mm: 820, w_mm: 2240, d_mm: 640, h_mm: 45, color_hex: '#27272A' },
    { x_mm: 480, y_mm: 0, z_mm: 865, w_mm: 500, d_mm: 390, h_mm: 25, color_hex: '#94A3B8' },
    { x_mm: -480, y_mm: 0, z_mm: 865, w_mm: 580, d_mm: 420, h_mm: 30, color_hex: '#111827' },
    { x_mm: 0, y_mm: -130, z_mm: 1450, w_mm: 1800, d_mm: 340, h_mm: 620, color_hex: '#EAE5DC' },
  ],
  kitchen_island: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 1800, d_mm: 850, h_mm: 850, color_hex: '#475569' },
    { x_mm: 0, y_mm: 0, z_mm: 850, w_mm: 1880, d_mm: 900, h_mm: 50, color_hex: '#F1F5F9' },
  ],
  wardrobe: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 1800, d_mm: 580, h_mm: 2100, color_hex: '#DFD8CD', material_tag: 'wood' },
    { x_mm: 0, y_mm: 300, z_mm: 950, w_mm: 45, d_mm: 25, h_mm: 480, color_hex: '#B48A4E', material_tag: 'metal' },
  ],
  wc: [
    { x_mm: 0, y_mm: 60, z_mm: 0, w_mm: 380, d_mm: 520, h_mm: 420, color_hex: '#F8FAFC', shape: 'cylinder' },
    { x_mm: 0, y_mm: -210, z_mm: 380, w_mm: 400, d_mm: 180, h_mm: 420, color_hex: '#F8FAFC' },
  ],
  vanity: [
    { x_mm: 0, y_mm: 0, z_mm: 560, w_mm: 760, d_mm: 460, h_mm: 260, color_hex: '#8B5E3C', material_tag: 'wood' },
    { x_mm: 0, y_mm: 20, z_mm: 820, w_mm: 440, d_mm: 360, h_mm: 130, color_hex: '#FFFFFF', shape: 'cylinder' },
    { x_mm: 0, y_mm: -210, z_mm: 1050, w_mm: 640, d_mm: 35, h_mm: 720, color_hex: '#E0F2FE', opacity: 0.7 },
  ],
  shower: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 950, d_mm: 950, h_mm: 40, color_hex: '#CBD5E1' },
    { x_mm: 450, y_mm: 0, z_mm: 40, w_mm: 25, d_mm: 920, h_mm: 2050, color_hex: '#BAE6FD', opacity: 0.35 },
  ],
  desk: [
    { x_mm: 0, y_mm: -120, z_mm: 710, w_mm: 1500, d_mm: 650, h_mm: 45, color_hex: '#7C583B', material_tag: 'wood' },
    { x_mm: -680, y_mm: -120, z_mm: 0, w_mm: 60, d_mm: 580, h_mm: 710, color_hex: '#27272A' },
    { x_mm: 680, y_mm: -120, z_mm: 0, w_mm: 60, d_mm: 580, h_mm: 710, color_hex: '#27272A' },
    { x_mm: 0, y_mm: -280, z_mm: 830, w_mm: 680, d_mm: 45, h_mm: 380, color_hex: '#0F172A', emissive_hex: '#1E3A8A' },
    { x_mm: 0, y_mm: 340, z_mm: 0, w_mm: 480, d_mm: 480, h_mm: 460, color_hex: '#374151', shape: 'cylinder' },
  ],
  nightstand: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 450, d_mm: 420, h_mm: 480, color_hex: '#6E4F37', material_tag: 'wood' },
    { x_mm: 0, y_mm: 0, z_mm: 480, w_mm: 180, d_mm: 180, h_mm: 210, color_hex: '#FFF3D1', shape: 'cone', emissive_hex: '#FDE68A' },
  ],
  bookshelf: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 1200, d_mm: 360, h_mm: 1900, color_hex: '#5C402C', material_tag: 'wood' },
  ],
  conference_table: [
    { x_mm: 0, y_mm: 0, z_mm: 720, w_mm: 2400, d_mm: 1100, h_mm: 50, color_hex: '#6D4C35', material_tag: 'wood' },
    { x_mm: -800, y_mm: 0, z_mm: 0, w_mm: 120, d_mm: 700, h_mm: 720, color_hex: '#27272A' },
    { x_mm: 800, y_mm: 0, z_mm: 0, w_mm: 120, d_mm: 700, h_mm: 720, color_hex: '#27272A' },
  ],
  espresso_bar: [
    { x_mm: 0, y_mm: 0, z_mm: 0, w_mm: 2600, d_mm: 750, h_mm: 950, color_hex: '#4A3525', material_tag: 'wood' },
    { x_mm: 0, y_mm: 0, z_mm: 950, w_mm: 2660, d_mm: 800, h_mm: 55, color_hex: '#E2E8F0' },
  ],
};

function makePolygonShape(ptsMm: [number, number][]): THREE.Shape {
  const s = new THREE.Shape();
  ptsMm.forEach(([x, y], i) => {
    const xm = x / 1000;
    const ym = y / 1000;
    if (i === 0) s.moveTo(xm, ym);
    else s.lineTo(xm, ym);
  });
  s.closePath();
  return s;
}

function createProceduralTexture(
  kind: FloorMaterialTag | 'grass' | 'pavers',
  baseHex?: string
): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    if (kind === 'wood') {
      ctx.fillStyle = '#9C734B';
      ctx.fillRect(0, 0, 256, 256);
      for (let i = 0; i < 8; i++) {
        ctx.fillStyle = i % 2 === 0 ? '#8B623D' : '#A97F56';
        ctx.fillRect(0, i * 32, 256, 31);
        ctx.fillStyle = '#6B4828';
        ctx.fillRect(0, i * 32 + 31, 256, 1);
      }
    } else if (kind === 'marble') {
      ctx.fillStyle = '#EAE6DF';
      ctx.fillRect(0, 0, 256, 256);
      ctx.strokeStyle = 'rgba(148,163,184,0.35)';
      ctx.lineWidth = 2;
      for (let i = 0; i < 6; i++) {
        ctx.beginPath();
        ctx.moveTo(0, i * 44);
        ctx.bezierCurveTo(85, i * 44 + 18, 170, i * 44 - 18, 256, i * 44 + 8);
        ctx.stroke();
      }
    } else if (kind === 'terrazzo') {
      ctx.fillStyle = '#D5DAE0';
      ctx.fillRect(0, 0, 256, 256);
      const specs = ['#64748B', '#94A3B8', '#B48A4E', '#334155'];
      for (let i = 0; i < 180; i++) {
        ctx.fillStyle = specs[i % specs.length];
        ctx.fillRect((i * 53) % 252, (i * 97) % 252, 4 + (i % 4), 4 + ((i * 3) % 4));
      }
    } else if (kind === 'grass') {
      ctx.fillStyle = baseHex || '#3E6B42';
      ctx.fillRect(0, 0, 256, 256);
      for (let i = 0; i < 240; i++) {
        ctx.fillStyle = i % 2 === 0 ? 'rgba(134,239,172,0.16)' : 'rgba(20,83,45,0.22)';
        ctx.fillRect((i * 41) % 254, (i * 83) % 254, 3, 6);
      }
    } else if (kind === 'pavers') {
      ctx.fillStyle = '#7D8590';
      ctx.fillRect(0, 0, 256, 256);
      ctx.strokeStyle = '#475569';
      ctx.lineWidth = 2;
      for (let y = 0; y < 256; y += 32) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(256, y);
        ctx.stroke();
        const off = (y / 32) % 2 === 0 ? 0 : 16;
        for (let x = off; x < 256; x += 32) {
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x, y + 32);
          ctx.stroke();
        }
      }
    } else {
      ctx.fillStyle = '#DCE2E8';
      ctx.fillRect(0, 0, 256, 256);
      ctx.strokeStyle = '#94A3B8';
      ctx.lineWidth = 2;
      ctx.strokeRect(1, 1, 254, 254);
    }
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(4, 4);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

interface InstanceItem {
  pos: [number, number, number];
  size: [number, number, number];
  rot: [number, number, number];
  color: string;
}

const BatchedInstances: React.FC<{
  geometry: THREE.BufferGeometry;
  material: THREE.Material;
  items: InstanceItem[];
  castShadow?: boolean;
  receiveShadow?: boolean;
}> = ({ geometry, material, items, castShadow = true, receiveShadow = true }) => {
  const ref = useRef<THREE.InstancedMesh>(null);
  const [capacity, setCapacity] = useState<number>(() => Math.max(16, items.length));

  useLayoutEffect(() => {
    if (items.length > capacity) {
      setCapacity(Math.ceil(items.length * 1.35));
      return;
    }
    const mesh = ref.current;
    if (!mesh) return;
    mesh.count = items.length;
    if (items.length === 0) return;
    const dummy = new THREE.Object3D();
    const c = new THREE.Color();
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      dummy.position.set(it.pos[0], it.pos[1], it.pos[2]);
      dummy.rotation.set(it.rot[0], it.rot[1], it.rot[2]);
      dummy.scale.set(it.size[0], it.size[1], it.size[2]);
      dummy.updateMatrix();
      mesh.setMatrixAt(i, dummy.matrix);
      c.set(it.color);
      mesh.setColorAt(i, c);
    }
    mesh.instanceMatrix.needsUpdate = true;
    if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    mesh.computeBoundingSphere();
  }, [items, capacity]);

  return (
    <instancedMesh
      key={capacity}
      ref={ref}
      args={[geometry, material, capacity]}
      visible={items.length > 0}
      castShadow={castShadow}
      receiveShadow={receiveShadow}
    />
  );
};

function buildRoofBatches(
  faces: RoofFace3D[],
  clipPlane: THREE.Plane
): Array<{
  tag: string;
  geometry: THREE.BufferGeometry;
  material: THREE.MeshStandardMaterial;
}> {
  const byTag: Record<string, RoofFace3D[]> = {};
  for (const rf of faces) {
    if (!rf.vertices_mm || rf.vertices_mm.length < 3) continue;
    const tag = rf.material_tag || 'roof_tile';
    if (!byTag[tag]) byTag[tag] = [];
    byTag[tag].push(rf);
  }
  const out: Array<{
    tag: string;
    geometry: THREE.BufferGeometry;
    material: THREE.MeshStandardMaterial;
  }> = [];
  for (const [tag, groupFaces] of Object.entries(byTag)) {
    const posArr: number[] = [];
    const colArr: number[] = [];
    const tmpCol = new THREE.Color();
    for (const rf of groupFaces) {
      tmpCol.set(rf.color_hex || '#8C4A32');
      const v0 = rf.vertices_mm[0];
      for (let i = 1; i < rf.vertices_mm.length - 1; i++) {
        const v1 = rf.vertices_mm[i];
        const v2 = rf.vertices_mm[i + 1];
        for (const v of [v0, v1, v2]) {
          posArr.push(v[0] / 1000, v[2] / 1000, -v[1] / 1000);
          colArr.push(tmpCol.r, tmpCol.g, tmpCol.b);
        }
      }
    }
    if (posArr.length === 0) continue;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(posArr, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(colArr, 3));
    geo.computeVertexNormals();
    const mat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: tag === 'roof_tile' ? 0.65 : 0.45,
      metalness: tag === 'fascia' ? 0.35 : 0.1,
      side: THREE.DoubleSide,
      clippingPlanes: [clipPlane],
    });
    out.push({ tag, geometry: geo, material: mat });
  }
  return out;
}

function discretizeWall3D(
  w: WallSegment,
  va: { x_mm: number; y_mm: number },
  vb: { x_mm: number; y_mm: number }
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
    for (let i = 0; i <= 14; i++) {
      const a = a0 + ((a1 - a0) * i) / 14;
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
    for (let i = 0; i <= 14; i++) {
      const t = i / 14;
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

const SceneContent: React.FC<{
  site: SiteSpec;
  bim: RealizedBIM;
  activeFloorIndex: number;
  maxFloorVisible: number;
  sunHour: number;
  clipHeightM: number;
  walkthrough: boolean;
  cameraPreset: { id: string; nonce: number } | null;
}> = ({
  site,
  bim,
  activeFloorIndex,
  maxFloorVisible,
  sunHour,
  clipHeightM,
  walkthrough,
  cameraPreset,
}) => {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const theme: ArchitecturalTheme = bim.theme ?? {
    theme_id: 'warm_modern',
    style_name: 'Warm Contemporary',
    roof_type: 'flat_parapet',
    exterior_wall_color: '#EFEAE1',
    accent_cladding_color: '#9E6B43',
    interior_wall_color: '#FAF7F2',
    floor_material: 'marble',
    trim_color: '#27272A',
    light_warmth_kelvin: 3000,
    rationale: '',
    source: 'architect_reasoner',
  };

  const sortedLevels = useMemo(
    () =>
      Object.values(bim.levels ?? {})
        .sort((a, b) => a.floor_index - b.floor_index)
        .filter((lv) => lv.floor_index <= maxFloorVisible),
    [bim.levels, maxFloorVisible]
  );

  const center = useMemo(() => {
    const pts = site.plot_polygon_mm?.length
      ? site.plot_polygon_mm
      : Object.values(bim.spaces ?? {}).flatMap((s) => s.polygon_mm);
    if (!pts.length) return [6, 1.5, -6] as [number, number, number];
    const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length / 1000;
    const cz = -(pts.reduce((a, p) => a + p[1], 0) / pts.length / 1000);
    return [cx, 1.5, cz] as [number, number, number];
  }, [site.plot_polygon_mm, bim.spaces]);

  useEffect(() => {
    if (!cameraPreset || !controlsRef.current) return;
    const ctrl = controlsRef.current;
    const cam = ctrl.object;
    const [cx, cy, cz] = center;
    if (cameraPreset.id === 'iso') {
      cam.position.set(cx + 16, 14, cz + 16);
    } else if (cameraPreset.id === 'north') {
      cam.position.set(cx, 5, cz - 24);
    } else if (cameraPreset.id === 'east') {
      cam.position.set(cx + 24, 5, cz);
    } else if (cameraPreset.id === 'top') {
      cam.position.set(cx, 30, cz + 0.01);
    }
    ctrl.target.set(cx, cy, cz);
    ctrl.update();
  }, [cameraPreset, center]);

  const sunPos = useMemo(() => {
    const t = ((sunHour - 6) / 12) * Math.PI;
    const elev = Math.max(0.18, Math.sin(t)) * 28;
    const horiz = Math.cos(t) * 26;
    const rad = ((site.north_angle_deg ?? 0) * Math.PI) / 180;
    return [center[0] + horiz * Math.cos(rad), elev, center[2] + horiz * Math.sin(rad)] as [
      number,
      number,
      number,
    ];
  }, [sunHour, site.north_angle_deg, center]);

  const isNight = sunHour >= 18 || sunHour <= 6;
  const clipPlane = useMemo(() => new THREE.Plane(new THREE.Vector3(0, -1, 0), 999), []);

  useLayoutEffect(() => {
    clipPlane.constant = clipHeightM;
  }, [clipHeightM, clipPlane]);

  const materials = useMemo(() => {
    const floorTex = createProceduralTexture(theme.floor_material);
    const grassTex = createProceduralTexture('grass');
    const paverTex = createProceduralTexture('pavers');
    return {
      floor: new THREE.MeshStandardMaterial({
        map: floorTex,
        roughness: theme.floor_material === 'marble' ? 0.35 : 0.68,
        metalness: 0.05,
        clippingPlanes: [clipPlane],
      }),
      grass: new THREE.MeshStandardMaterial({ map: grassTex, roughness: 0.92 }),
      pavers: new THREE.MeshStandardMaterial({ map: paverTex, roughness: 0.8 }),
      opaqueInstanced: new THREE.MeshStandardMaterial({
        color: '#ffffff',
        roughness: 0.62,
        metalness: 0.1,
        clippingPlanes: [clipPlane],
        side: THREE.DoubleSide,
      }),
      glassInstanced: new THREE.MeshStandardMaterial({
        color: '#93c5fd',
        roughness: 0.08,
        metalness: 0.25,
        transparent: true,
        opacity: 0.42,
        clippingPlanes: [clipPlane],
        side: THREE.DoubleSide,
      }),
      emissiveInstanced: new THREE.MeshStandardMaterial({
        color: '#fef3c7',
        emissive: '#fde68a',
        emissiveIntensity: 1.4,
        roughness: 0.2,
        clippingPlanes: [clipPlane],
      }),
      _textures: [floorTex, grassTex, paverTex],
    };
  }, [theme.floor_material, clipPlane]);

  useEffect(() => {
    return () => {
      materials._textures.forEach((tex) => tex.dispose());
      materials.floor.dispose();
      materials.grass.dispose();
      materials.pavers.dispose();
      materials.opaqueInstanced.dispose();
      materials.glassInstanced.dispose();
      materials.emissiveInstanced.dispose();
    };
  }, [materials]);

  const batched = useMemo(() => {
    const opaqueBoxes: InstanceItem[] = [];
    const glassBoxes: InstanceItem[] = [];
    const emissiveBoxes: InstanceItem[] = [];
    const cylinders: InstanceItem[] = [];
    const cones: InstanceItem[] = [];
    const spheres: InstanceItem[] = [];
    const fans: { key: string; pos: [number, number, number] }[] = [];

    const ext: ExteriorFacadeSpec | undefined = bim.exterior_spec;
    const roomInteriors: Record<string, RoomInteriorSpec> = bim.room_interiors ?? {};
    const extHex = ext?.wall_render_hex || theme.exterior_wall_color || '#eae5dc';
    const intHex = theme.interior_wall_color || '#f4f1ea';
    const trimHex = ext?.window_frame_color || theme.trim_color || '#27272A';
    const secHex = ext?.secondary_facade_hex || theme.accent_cladding_color || '#9E6B43';
    const plinthHex = ext?.plinth_color_hex || '#475569';
    const plinthH = Math.max(0, Math.min(1.2, (ext?.plinth_height_mm ?? 0) / 1000));
    const chajjaM = Math.max(0, Math.min(0.9, (ext?.sunshade_chajja_mm ?? 0) / 1000));

    const FLOOR_FINISH_HEX: Record<string, string> = {
      marble: '#e7e2d8',
      wood_plank: '#9c6e46',
      herringbone_oak: '#b38354',
      terrazzo: '#dcd6cb',
      matte_tile: '#cbd5e1',
      granite: '#475569',
    };

    const openingsByWall: Record<string, OpeningHost[]> = {};
    for (const op of Object.values(bim.openings ?? {})) {
      if (!openingsByWall[op.wall_id]) openingsByWall[op.wall_id] = [];
      openingsByWall[op.wall_id].push(op);
    }

    for (const lv of sortedLevels) {
      const fIdx = lv.floor_index;
      const yBase = lv.z_base_mm / 1000;
      const clearH = Math.max(0.2, (lv.z_top_mm - lv.z_base_mm - lv.slab_thickness_mm) / 1000);
      const vmap = bim.vertices?.[lv.level_id] ?? {};
      const wallsHere = Object.values(bim.walls ?? {}).filter((w) => w.level_id === lv.level_id);
      const spacesHere = Object.values(bim.spaces ?? {}).filter(
        (s) => s.level_id === lv.level_id || s.floor_index === fIdx
      );
      const furnHere = Object.values(bim.furniture ?? {}).filter((f) => f.level_id === lv.level_id);

      // 1. Walls & Articulated Openings
      for (const w of wallsHere) {
        const vs = vmap[w.v_start];
        const ve = vmap[w.v_end];
        if (!vs || !ve) continue;
        const ptsMm = discretizeWall3D(w, vs, ve);
        const wt = w.thickness_mm / 1000;
        const wh = Math.max(0.3, (w.z_max_mm - w.z_min_mm) / 1000);
        const isExt = w.wall_type === 'exterior' || w.left_space_id == null || w.right_space_id == null;
        const wColor = w.wall_type === 'exterior' ? extHex : intHex;

        if (ptsMm.length > 2) {
          // Curved / spline wall segments
          for (let si = 0; si < ptsMm.length - 1; si++) {
            const dx = (ptsMm[si + 1][0] - ptsMm[si][0]) / 1000;
            const dy = (ptsMm[si + 1][1] - ptsMm[si][1]) / 1000;
            const segLen = Math.hypot(dx, dy);
            if (segLen < 0.03) continue;
            const angY = Math.atan2(dy, dx);
            const mx = (ptsMm[si][0] + ptsMm[si + 1][0]) / 2000;
            const my = (ptsMm[si][1] + ptsMm[si + 1][1]) / 2000;
            opaqueBoxes.push({
              pos: [mx, yBase + wh * 0.5, -my],
              size: [segLen + 0.02, wh, wt],
              rot: [0, angY, 0],
              color: wColor,
            });
          }
          continue;
        }

        const dx = (ve.x_mm - vs.x_mm) / 1000;
        const dy = (ve.y_mm - vs.y_mm) / 1000;
        const len = Math.hypot(dx, dy);
        if (len < 0.05) continue;
        const angY = Math.atan2(dy, dx);
        const ux = dx / len;
        const uy = dy / len;
        const x0 = vs.x_mm / 1000;
        const y0 = vs.y_mm / 1000;
        const midX = x0 + ux * (len * 0.5);
        const midY = y0 + uy * (len * 0.5);
        const onx = w.left_space_id != null && w.right_space_id == null ? uy : -uy;
        const ony = w.left_space_id != null && w.right_space_id == null ? -ux : ux;

        if (w.wall_type === 'open_bay') {
          const beamH = 0.28;
          opaqueBoxes.push({
            pos: [midX, yBase + Math.max(0.2, clearH - beamH * 0.5), -midY],
            size: [len, beamH, wt],
            rot: [0, angY, 0],
            color: extHex,
          });
          continue;
        }

        if (w.wall_type === 'parapet') {
          const pStyle = ext?.parapet_style ?? 'glass_balustrade';
          opaqueBoxes.push({
            pos: [midX, yBase + 0.19, -midY],
            size: [len, 0.38, wt],
            rot: [0, angY, 0],
            color: extHex,
          });
          if (pStyle === 'glass_balustrade') {
            glassBoxes.push({
              pos: [midX, yBase + 0.71, -midY],
              size: [len, 0.64, 0.03],
              rot: [0, angY, 0],
              color: '#93c5fd',
            });
          } else {
            opaqueBoxes.push({
              pos: [midX, yBase + 0.5, -midY],
              size: [len, 0.98, wt],
              rot: [0, angY, 0],
              color: extHex,
            });
          }
          opaqueBoxes.push({
            pos: [midX, yBase + 1.04, -midY],
            size: [len, 0.05, wt + 0.03],
            rot: [0, angY, 0],
            color: trimHex,
          });
          continue;
        }

        const ops = [...(openingsByWall[w.wall_id] ?? [])].sort((a, b) => a.u_pos - b.u_pos);
        let cursor = 0;

        const emitExteriorCladding = (segStart: number, segEnd: number, fullHeight: boolean) => {
          const segLen = segEnd - segStart;
          if (!isExt || w.wall_type !== 'exterior' || segLen < 0.08) return;
          const mid = (segStart + segEnd) * 0.5;
          const outDist = wt * 0.5 + 0.016;
          const bx = x0 + ux * mid + onx * outDist;
          const by = y0 + uy * mid + ony * outDist;
          if (fIdx === 0 && plinthH > 0.05 && fullHeight) {
            opaqueBoxes.push({
              pos: [bx, yBase + plinthH * 0.5, -by],
              size: [segLen, plinthH, 0.032],
              rot: [0, angY, 0],
              color: plinthHex,
            });
          }
          if (ext?.stringcourse_bands && fIdx > 0) {
            opaqueBoxes.push({
              pos: [bx, yBase + 0.055, -by],
              size: [segLen, 0.11, 0.036],
              rot: [0, angY, 0],
              color: secHex,
            });
          }
        };

        for (const op of ops) {
          const ow = op.width_mm / 1000;
          const oh = op.height_mm / 1000;
          const osill = op.sill_mm / 1000;
          const centerT = op.u_pos * len;
          const startT = Math.max(cursor, centerT - ow * 0.5);
          const endT = Math.min(len, centerT + ow * 0.5);

          if (startT - cursor > 0.02) {
            const segLen = startT - cursor;
            const mid = cursor + segLen * 0.5;
            opaqueBoxes.push({
              pos: [x0 + ux * mid, yBase + wh * 0.5, -(y0 + uy * mid)],
              size: [segLen, wh, wt],
              rot: [0, angY, 0],
              color: wColor,
            });
            emitExteriorCladding(cursor, startT, true);
          }

          const midOp = (startT + endT) * 0.5;
          const span = Math.max(0.1, endT - startT);
          if (osill > 0.02) {
            opaqueBoxes.push({
              pos: [x0 + ux * midOp, yBase + osill * 0.5, -(y0 + uy * midOp)],
              size: [span, osill, wt],
              rot: [0, angY, 0],
              color: wColor,
            });
          }
          const topOp = osill + oh;
          if (wh - topOp > 0.02) {
            const lintelH = wh - topOp;
            opaqueBoxes.push({
              pos: [x0 + ux * midOp, yBase + topOp + lintelH * 0.5, -(y0 + uy * midOp)],
              size: [span, lintelH, wt],
              rot: [0, angY, 0],
              color: wColor,
            });
          }

          const isDoor = op.opening_type.includes('door');
          const opCenterX = x0 + ux * midOp;
          const opCenterY = y0 + uy * midOp;
          if (isDoor && op.opening_type !== 'sliding_door') {
            opaqueBoxes.push({
              pos: [opCenterX, yBase + osill + oh * 0.5, -opCenterY],
              size: [span, oh, 0.045],
              rot: [0, angY, 0],
              color: '#8b5e3c',
            });
            opaqueBoxes.push({
              pos: [opCenterX, yBase + osill + oh - 0.025, -opCenterY],
              size: [span + 0.04, 0.05, wt + 0.02],
              rot: [0, angY, 0],
              color: trimHex,
            });
            if (isExt && ext?.entry_canopy && op.opening_type === 'main_door') {
              const canOut = wt * 0.5 + 0.45;
              opaqueBoxes.push({
                pos: [opCenterX + onx * canOut, yBase + topOp + 0.08, -(opCenterY + ony * canOut)],
                size: [span + 0.45, 0.08, 0.92],
                rot: [0, angY, 0],
                color: secHex,
              });
            }
          } else {
            glassBoxes.push({
              pos: [opCenterX, yBase + osill + oh * 0.5, -opCenterY],
              size: [span, oh, 0.035],
              rot: [0, angY, 0],
              color: '#93c5fd',
            });
            const fDepth = wt + 0.025;
            opaqueBoxes.push({
              pos: [opCenterX, yBase + osill + 0.02, -opCenterY],
              size: [span + 0.02, 0.045, fDepth],
              rot: [0, angY, 0],
              color: trimHex,
            });
            opaqueBoxes.push({
              pos: [opCenterX, yBase + topOp - 0.02, -opCenterY],
              size: [span + 0.02, 0.045, fDepth],
              rot: [0, angY, 0],
              color: trimHex,
            });
            if (isExt && !isDoor && chajjaM > 0.05) {
              const cjOut = wt * 0.5 + chajjaM * 0.5;
              opaqueBoxes.push({
                pos: [opCenterX + onx * cjOut, yBase + topOp + 0.035, -(opCenterY + ony * cjOut)],
                size: [span + 0.16, 0.065, chajjaM],
                rot: [0, angY, 0],
                color: extHex,
              });
            }
          }
          cursor = endT;
        }

        if (len - cursor > 0.02) {
          const segLen = len - cursor;
          const mid = cursor + segLen * 0.5;
          opaqueBoxes.push({
            pos: [x0 + ux * mid, yBase + wh * 0.5, -(y0 + uy * mid)],
            size: [segLen, wh, wt],
            rot: [0, angY, 0],
            color: wColor,
          });
          emitExteriorCladding(cursor, len, true);
        }
      }

      // 2. Per-Room Floor Swatches
      for (const rm of spacesHere) {
        const rSpec = roomInteriors[rm.space_id];
        if (!rSpec || rm.polygon_mm.length < 3) continue;
        const xs = rm.polygon_mm.map((p) => p[0] / 1000);
        const ys = rm.polygon_mm.map((p) => p[1] / 1000);
        const wRoom = Math.max(...xs) - Math.min(...xs);
        const dRoom = Math.max(...ys) - Math.min(...ys);
        const cxR = (Math.min(...xs) + Math.max(...xs)) * 0.5;
        const cyR = (Math.min(...ys) + Math.max(...ys)) * 0.5;
        const rFloorHex = FLOOR_FINISH_HEX[rSpec.floor_finish] ?? '#e7e2d8';
        if (wRoom > 0.35 && dRoom > 0.35) {
          opaqueBoxes.push({
            pos: [cxR, yBase + 0.004, -cyR],
            size: [wRoom - 0.16, 0.006, dRoom - 0.16],
            rot: [0, 0, 0],
            color: rFloorHex,
          });
        }
      }

      // 3. Multi-Part Furniture
      const pushSubBoxes = (
        specList: SubBoxSpec3D[],
        cxM: number,
        cyM: number,
        zFloorM: number,
        rotDeg: number,
        rSpec?: RoomInteriorSpec
      ) => {
        const rad = (rotDeg * Math.PI) / 180;
        const c = Math.cos(rad);
        const s = Math.sin(rad);
        for (const sb of specList) {
          const lx = sb.x_mm / 1000;
          const ly = sb.y_mm / 1000;
          const wx = cxM + (lx * c - ly * s);
          const wy = cyM + (lx * s + ly * c);
          const hm = Math.max(0.015, sb.h_mm / 1000);
          const wm = Math.max(0.015, sb.w_mm / 1000);
          const dm = Math.max(0.015, sb.d_mm / 1000);
          const rDeg = sb.rot_deg ?? [0, 0, 0];
          let color = sb.color_hex;
          if (rSpec) {
            if (sb.material_tag === 'fabric') color = rSpec.upholstery_hex;
            else if (sb.material_tag === 'wood') color = rSpec.cabinetry_finish_hex;
            else if (sb.material_tag === 'metal') color = rSpec.metal_hardware_hex;
          }
          const item: InstanceItem = {
            pos: [wx, zFloorM + sb.z_mm / 1000 + hm * 0.5, -wy],
            size: [wm, hm, dm],
            rot: [(rDeg[0] * Math.PI) / 180, rad + (rDeg[1] * Math.PI) / 180, (rDeg[2] * Math.PI) / 180],
            color,
          };
          if (sb.opacity !== undefined && sb.opacity < 0.9) glassBoxes.push(item);
          else if (sb.emissive_hex && sb.shape !== 'cone' && sb.shape !== 'sphere') emissiveBoxes.push(item);
          else if (sb.shape === 'cylinder') cylinders.push(item);
          else if (sb.shape === 'cone') cones.push(item);
          else if (sb.shape === 'sphere') spheres.push(item);
          else opaqueBoxes.push(item);
        }
      };

      for (const f of furnHere) {
        const specs =
          BLOCK_SPECS_3D[f.category] ??
          (f.category.includes('bed') ? (f.width_mm >= 1800 ? BLOCK_SPECS_3D.bed_king : BLOCK_SPECS_3D.bed_queen) : undefined);
        const rSpec = f.space_id ? roomInteriors[f.space_id] : undefined;
        if (specs) {
          pushSubBoxes(specs, f.x_mm / 1000, f.y_mm / 1000, yBase + f.z_mm / 1000, f.rotation_deg, rSpec);
        } else {
          opaqueBoxes.push({
            pos: [f.x_mm / 1000, yBase + f.z_mm / 1000 + Math.max(0.2, f.height_mm / 2000), -(f.y_mm / 1000)],
            size: [Math.max(0.2, f.width_mm / 1000), Math.max(0.2, f.height_mm / 1000), Math.max(0.2, f.depth_mm / 1000)],
            rot: [0, (f.rotation_deg * Math.PI) / 180, 0],
            color: f.color_hex || rSpec?.cabinetry_finish_hex || '#94a3b8',
          });
        }
      }

      // 4. Lighting fixtures (pendants & fans)
      for (const lt of Object.values(bim.lighting ?? {})) {
        if (lt.level_id !== lv.level_id) continue;
        if (lt.kind === 'pendant_dining') {
          cones.push({
            pos: [lt.x_mm / 1000, yBase + Math.min(clearH - 0.35, lt.z_mm / 1000), -(lt.y_mm / 1000)],
            size: [0.36, 0.18, 0.36],
            rot: [0, 0, 0],
            color: '#D97706',
          });
        } else {
          emissiveBoxes.push({
            pos: [lt.x_mm / 1000, yBase + Math.min(clearH - 0.04, lt.z_mm / 1000), -(lt.y_mm / 1000)],
            size: [0.16, 0.03, 0.16],
            rot: [0, 0, 0],
            color: '#FEF3C7',
          });
        }
      }
    }

    // 5. Stepped 3D Staircases from CoreAssembly (centered around core.x_mm, core.y_mm)
    for (const core of Object.values(bim.cores ?? {})) {
      for (const fi of core.floors) {
        if (fi > maxFloorVisible || fi >= site.num_floors - 1) continue;
        const lv = sortedLevels.find((l) => l.floor_index === fi);
        if (!lv) continue;
        const yBase = lv.z_base_mm / 1000;
        const fh = (lv.z_top_mm - lv.z_base_mm) / 1000;
        const sw = Math.max(1.0, core.width_mm / 1000);
        const sd = Math.max(1.2, core.length_mm / 1000);
        const sx0 = core.x_mm / 1000 - sw * 0.5;
        const sy0 = core.y_mm / 1000 - sd * 0.5;
        const halfN = Math.max(5, Math.ceil(core.num_risers / 2));
        const stairKind = (core.stair_kind || 'dog_legged').toLowerCase();

        if (stairKind === 'straight') {
          const nTotal = Math.max(8, core.num_risers);
          const runL = sd * 0.9;
          const stepD = runL / nTotal;
          const stepH = fh / nTotal;
          const yStart = core.y_mm / 1000 - runL * 0.5;
          for (let s = 0; s < nTotal; s++) {
            opaqueBoxes.push({
              pos: [core.x_mm / 1000, yBase + ((s + 1) * stepH) * 0.5, -(yStart + (s + 0.5) * stepD)],
              size: [sw * 0.88, (s + 1) * stepH, stepD],
              rot: [0, 0, 0],
              color: '#c29a6c',
            });
          }
        } else if (stairKind === 'l_shaped' || stairKind === 'quarter_turn') {
          const n1 = Math.max(4, Math.floor(core.num_risers / 2));
          const n2 = Math.max(4, core.num_risers - n1);
          const totalR = n1 + n2;
          const stepH = fh / totalR;
          const flightW = Math.min(sw * 0.45, sd * 0.45, 1.05);
          const landX = sx0 + flightW * 0.5 + 0.04;
          const landY = sy0 + sd - flightW * 0.5 - 0.04;
          const run1L = Math.max(0.8, sd - flightW - 0.08);
          const td1 = run1L / n1;
          for (let s = 0; s < n1; s++) {
            const sy = sy0 + 0.04 + (s + 0.5) * td1;
            opaqueBoxes.push({
              pos: [landX, yBase + ((s + 1) * stepH) * 0.5, -sy],
              size: [flightW, (s + 1) * stepH, td1],
              rot: [0, 0, 0],
              color: '#c29a6c',
            });
          }
          const zMid = yBase + n1 * stepH;
          opaqueBoxes.push({
            pos: [landX, zMid - 0.07, -landY],
            size: [flightW, 0.14, flightW],
            rot: [0, 0, 0],
            color: '#b88d5c',
          });
          const run2L = Math.max(0.8, sw - flightW - 0.08);
          const td2 = run2L / n2;
          for (let s = 0; s < n2; s++) {
            const sx = landX + flightW * 0.5 + (s + 0.5) * td2;
            opaqueBoxes.push({
              pos: [sx, zMid + (s + 0.5) * stepH, -landY],
              size: [td2, stepH + 0.04, flightW],
              rot: [0, 0, 0],
              color: '#c29a6c',
            });
          }
        } else {
          // Dog-legged 2-flight stair with landing
          const landD = Math.min(1.05, Math.max(0.75, sd * 0.34));
          const runLen = Math.max(0.8, sd - landD - 0.08);
          const gap = 0.1;
          const flightW = Math.max(0.45, (sw - gap - 0.08) * 0.5);
          const stepD = runLen / halfN;
          const stepH = (fh * 0.5) / halfN;
          const yStart = sy0 + 0.04;
          const xLeft = core.x_mm / 1000 - (flightW * 0.5 + gap * 0.5);
          const xRight = core.x_mm / 1000 + (flightW * 0.5 + gap * 0.5);
          for (let s = 0; s < halfN; s++) {
            opaqueBoxes.push({
              pos: [xLeft, yBase + ((s + 1) * stepH) * 0.5, -(yStart + (s + 0.5) * stepD)],
              size: [flightW, (s + 1) * stepH, stepD],
              rot: [0, 0, 0],
              color: '#c29a6c',
            });
            opaqueBoxes.push({
              pos: [xRight, yBase + fh * 0.5 + (s + 0.5) * stepH, -(yStart + runLen - (s + 0.5) * stepD)],
              size: [flightW, stepH + 0.04, stepD],
              rot: [0, 0, 0],
              color: '#c29a6c',
            });
          }
          opaqueBoxes.push({
            pos: [core.x_mm / 1000, yBase + fh * 0.5 - 0.07, -(sy0 + sd - landD * 0.5 - 0.02)],
            size: [sw * 0.96, 0.14, landD],
            rot: [0, 0, 0],
            color: '#b88d5c',
          });
        }
      }
    }

    // 6. RCC Columns
    for (const col of Object.values(bim.columns ?? {})) {
      const visible = col.floors.filter((fi) => fi <= maxFloorVisible);
      if (!visible.length) continue;
      const maxVisTop = Math.max(
        0.3,
        ...sortedLevels
          .filter((l) => l.floor_index <= maxFloorVisible)
          .map((l) => l.z_top_mm / 1000)
      );
      const bot = col.z_min_mm / 1000;
      const top = Math.min(col.z_max_mm / 1000, maxVisTop);
      const h = Math.max(0.3, top - bot);
      opaqueBoxes.push({
        pos: [col.x_mm / 1000, bot + h * 0.5, -(col.y_mm / 1000)],
        size: [col.width_mm / 1000, h, col.depth_mm / 1000],
        rot: [0, 0, 0],
        color: '#9ca3af',
      });
    }

    // 7. Landscape Trees, Compound Gate & Planters
    for (const li of bim.landscape_features ?? []) {
      if (li.kind === 'tree') {
        const tx = li.x_mm / 1000;
        const tz = -(li.y_mm / 1000);
        const cr = Math.max(0.6, li.width_mm / 1200);
        cylinders.push({ pos: [tx, 0.65, tz], size: [0.24, 1.35, 0.24], rot: [0, 0, 0], color: '#6B4F35' });
        spheres.push({ pos: [tx, 1.85, tz], size: [cr, cr * 0.9, cr], rot: [0, 0, 0], color: li.color_hex || '#3A7D44' });
        spheres.push({ pos: [tx + 0.3, 2.25, tz - 0.2], size: [cr * 0.7, cr * 0.7, cr * 0.7], rot: [0, 0, 0], color: '#4E8D57' });
      } else if (li.kind === 'compound_gate') {
        const radG = (li.rotation_deg * Math.PI) / 180;
        const gx = li.x_mm / 1000;
        const gz = -(li.y_mm / 1000);
        const halfW = Math.max(1.1, li.width_mm / 2000);
        const cx = Math.cos(radG) * halfW;
        const cz = -Math.sin(radG) * halfW;
        opaqueBoxes.push({ pos: [gx - cx, 0.82, gz - cz], size: [0.32, 1.65, 0.32], rot: [0, radG, 0], color: plinthHex });
        opaqueBoxes.push({ pos: [gx + cx, 0.82, gz + cz], size: [0.32, 1.65, 0.32], rot: [0, radG, 0], color: plinthHex });
        opaqueBoxes.push({ pos: [gx, 0.04, gz], size: [halfW * 2, 0.06, 0.14], rot: [0, radG, 0], color: '#64748B' });
      } else if (li.kind === 'planter') {
        opaqueBoxes.push({
          pos: [li.x_mm / 1000, 0.22, -(li.y_mm / 1000)],
          size: [0.65, 0.44, 0.65],
          rot: [0, 0, 0],
          color: '#9C6B43',
        });
        spheres.push({
          pos: [li.x_mm / 1000, 0.68, -(li.y_mm / 1000)],
          size: [0.62, 0.56, 0.62],
          rot: [0, 0, 0],
          color: li.color_hex || '#4E8D57',
        });
      }
    }

    return { opaqueBoxes, glassBoxes, emissiveBoxes, cylinders, cones, spheres, fans };
  }, [bim, sortedLevels, site.num_floors, maxFloorVisible, theme]);

  const fanGroupRefs = useRef<(THREE.Group | null)[]>([]);
  useFrame((_, delta) => {
    for (const g of fanGroupRefs.current) {
      if (g) g.rotation.y += delta * 6.5;
    }
  });

  const activePointLights = useMemo(() => {
    const lv = sortedLevels.find((l) => l.floor_index === activeFloorIndex);
    if (!lv) return [];
    const pts: [number, number, number][] = [];
    for (const lt of Object.values(bim.lighting ?? {})) {
      if (lt.level_id === lv.level_id) {
        pts.push([lt.x_mm / 1000, (lv.z_top_mm - 300) / 1000, -(lt.y_mm / 1000)]);
        if (pts.length >= 4) break;
      }
    }
    return pts;
  }, [bim.lighting, sortedLevels, activeFloorIndex]);

  const effectiveKelvin = bim.exterior_spec?.exterior_lighting_warmth_k ?? theme.light_warmth_kelvin;
  const lightColor = effectiveKelvin <= 2850 ? '#ffd8a8' : effectiveKelvin >= 3400 ? '#f1f5f9' : '#ffe8cc';

  const siteShape = useMemo(
    () => (site.plot_polygon_mm?.length >= 3 ? makePolygonShape(site.plot_polygon_mm) : null),
    [site.plot_polygon_mm]
  );

  const roofBatches = useMemo(() => {
    if (maxFloorVisible < site.num_floors - 1 || !bim.roof_assembly?.faces?.length) return [];
    return buildRoofBatches(bim.roof_assembly.faces, clipPlane);
  }, [bim.roof_assembly, maxFloorVisible, site.num_floors, clipPlane]);

  useEffect(() => {
    return () => {
      for (const rb of roofBatches) {
        rb.geometry.dispose();
        rb.material.dispose();
      }
    };
  }, [roofBatches]);

  // Derive per-level slab polygons from spaces union bounding polygon or buildable envelope
  const floorSlabs = useMemo(() => {
    return sortedLevels.map((lv) => {
      const spacesHere = Object.values(bim.spaces ?? {}).filter(
        (s) => s.level_id === lv.level_id || s.floor_index === lv.floor_index
      );
      const roofPoly = bim.roof_assembly?.footprint_polygon_mm;
      let poly: [number, number][] | null = null;
      if (roofPoly && roofPoly.length >= 3 && lv.floor_index === 0) {
        poly = roofPoly;
      } else if (spacesHere.length > 0) {
        const xs = spacesHere.flatMap((s) => s.polygon_mm.map((p) => p[0]));
        const ys = spacesHere.flatMap((s) => s.polygon_mm.map((p) => p[1]));
        const minX = Math.min(...xs);
        const maxX = Math.max(...xs);
        const minY = Math.min(...ys);
        const maxY = Math.max(...ys);
        poly = [
          [minX, minY],
          [maxX, minY],
          [maxX, maxY],
          [minX, maxY],
        ];
      } else if (bim.buildable_envelope_mm?.length >= 3) {
        poly = bim.buildable_envelope_mm;
      }
      if (!poly || poly.length < 3) return null;
      const shape = makePolygonShape(poly);
      for (const sv of Object.values(bim.slab_voids ?? {})) {
        if (sv.level_id === lv.level_id && sv.polygon_mm.length >= 3) {
          const hole = new THREE.Path();
          sv.polygon_mm.forEach(([x, y], i) => {
            if (i === 0) hole.moveTo(x / 1000, y / 1000);
            else hole.lineTo(x / 1000, y / 1000);
          });
          hole.closePath();
          shape.holes.push(hole);
        }
      }
      return {
        levelId: lv.level_id,
        shape,
        yBase: lv.z_base_mm / 1000,
        slabT: lv.slab_thickness_mm / 1000,
      };
    });
  }, [sortedLevels, bim.spaces, bim.roof_assembly, bim.buildable_envelope_mm, bim.slab_voids]);

  return (
    <>
      <color attach="background" args={[isNight ? '#050812' : '#0b1220']} />
      <ambientLight intensity={isNight ? 0.22 : 0.48} />
      <hemisphereLight args={[isNight ? '#334155' : '#dbeafe', '#1e293b', isNight ? 0.28 : 0.58]} />
      <directionalLight
        position={sunPos}
        intensity={isNight ? 0.35 : 1.65}
        color={sunHour <= 8 || sunHour >= 16.5 ? '#fed7aa' : '#ffffff'}
        castShadow
        shadow-mapSize-width={1024}
        shadow-mapSize-height={1024}
        shadow-camera-near={1}
        shadow-camera-far={90}
        shadow-camera-left={-30}
        shadow-camera-right={30}
        shadow-camera-top={30}
        shadow-camera-bottom={-30}
        shadow-bias={-0.0005}
      />
      <directionalLight position={[-sunPos[0] * 0.5, 12, -sunPos[2] * 0.5]} intensity={0.35} color="#bfdbfe" />

      {activePointLights.map((p, idx) => (
        <pointLight
          key={`pl_${idx}`}
          position={p}
          color={lightColor}
          intensity={isNight ? 3.0 : 1.6}
          distance={8}
          decay={1.6}
        />
      ))}

      <Grid
        position={[center[0], -0.02, center[2]]}
        args={[90, 90]}
        cellSize={1}
        sectionSize={5}
        fadeDistance={65}
        cellColor="#1e293b"
        sectionColor="#334155"
      />

      {siteShape && (
        <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -0.2, 0]} receiveShadow>
          <extrudeGeometry args={[siteShape, { depth: 0.15, bevelEnabled: false }]} />
          <meshStandardMaterial color="#2f4a34" roughness={0.95} />
        </mesh>
      )}

      {(bim.landscape_features ?? []).map((li) => {
        if ((li.kind !== 'lawn' && li.kind !== 'paver_driveway') || li.polygon_mm.length < 3) return null;
        const shp = makePolygonShape(li.polygon_mm);
        const h = Math.max(0.03, li.height_mm / 1000);
        return (
          <mesh
            key={`surf_${li.feature_id}`}
            rotation={[-Math.PI / 2, 0, 0]}
            position={[0, -0.045, 0]}
            material={li.kind === 'lawn' ? materials.grass : materials.pavers}
            receiveShadow
          >
            <extrudeGeometry args={[shp, { depth: h, bevelEnabled: false }]} />
          </mesh>
        );
      })}

      {floorSlabs.map((fs) =>
        fs ? (
          <mesh
            key={`slab_${fs.levelId}`}
            rotation={[-Math.PI / 2, 0, 0]}
            position={[0, fs.yBase - fs.slabT, 0]}
            material={materials.floor}
            receiveShadow
            castShadow
          >
            <extrudeGeometry args={[fs.shape, { depth: fs.slabT, bevelEnabled: false }]} />
          </mesh>
        ) : null
      )}

      {roofBatches.map((rb) => (
        <mesh key={`roof_${rb.tag}`} geometry={rb.geometry} material={rb.material} castShadow receiveShadow />
      ))}

      <BatchedInstances geometry={UNIT_BOX} material={materials.opaqueInstanced} items={batched.opaqueBoxes} />
      <BatchedInstances
        geometry={UNIT_BOX}
        material={materials.glassInstanced}
        items={batched.glassBoxes}
        castShadow={false}
      />
      <BatchedInstances
        geometry={UNIT_BOX}
        material={materials.emissiveInstanced}
        items={batched.emissiveBoxes}
        castShadow={false}
      />
      <BatchedInstances geometry={UNIT_CYL} material={materials.opaqueInstanced} items={batched.cylinders} />
      <BatchedInstances geometry={UNIT_CONE} material={materials.opaqueInstanced} items={batched.cones} />
      <BatchedInstances geometry={UNIT_SPHERE} material={materials.opaqueInstanced} items={batched.spheres} />

      <OrbitControls
        ref={controlsRef}
        target={walkthrough ? [center[0], 1.65, center[2] - 2] : center}
        maxPolarAngle={Math.PI / 2 - 0.03}
        enableDamping
      />
    </>
  );
};

export const BuildingViewport3D: React.FC<Props> = ({
  branchId,
  site,
  bim,
  activeFloorIndex,
  onExportGlb,
  onExportPng,
}) => {
  const maxHeightM = useMemo(() => {
    const maxTop = Math.max(
      3.5,
      ...Object.values(bim.levels ?? {}).map((l) => l.z_top_mm / 1000)
    );
    return maxTop + (bim.roof_assembly?.ridge_height_mm ? bim.roof_assembly.ridge_height_mm / 1000 : 1.5) + 0.8;
  }, [bim.levels, bim.roof_assembly]);

  const [sunHour, setSunHour] = useState(14.5);
  const [clipHeightM, setClipHeightM] = useState(maxHeightM);
  const [showAllFloors, setShowAllFloors] = useState(true);
  const [walkthrough, setWalkthrough] = useState(false);
  const [cameraPreset, setCameraPreset] = useState<{ id: string; nonce: number } | null>(null);
  const [glbSizeKb, setGlbSizeKb] = useState<number | null>(null);

  useEffect(() => {
    setClipHeightM(maxHeightM);
  }, [maxHeightM]);

  useEffect(() => {
    let cancelled = false;
    api
      .fetchModelGlb(branchId || bim.branch_id)
      .then((bytes) => {
        if (!cancelled) setGlbSizeKb(Math.round(bytes.byteLength / 1024));
      })
      .catch(() => {
        if (!cancelled) setGlbSizeKb(null);
      });
    return () => {
      cancelled = true;
    };
  }, [branchId, bim.branch_id, bim.rev_sha256]);

  const rendererRef = useRef<{
    gl: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.Camera;
  } | null>(null);

  const captureRenderPng = useCallback(
    (scale = 2) => {
      const ctx = rendererRef.current;
      if (!ctx || !onExportPng) return;
      const { gl, scene, camera } = ctx;
      const w = Math.max(320, gl.domElement.clientWidth || 1280);
      const h = Math.max(240, gl.domElement.clientHeight || 720);
      const targetScale = Math.min(2, Math.max(1, scale));
      const rw = Math.round(w * targetScale);
      const rh = Math.round(h * targetScale);
      const rt = new THREE.WebGLRenderTarget(rw, rh, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
        samples: 0,
      });
      const prevTarget = gl.getRenderTarget();
      try {
        gl.setRenderTarget(rt);
        gl.clear();
        gl.render(scene, camera);
        const pixels = new Uint8Array(rw * rh * 4);
        gl.readRenderTargetPixels(rt, 0, 0, rw, rh, pixels);
        const outCanvas = document.createElement('canvas');
        outCanvas.width = rw;
        outCanvas.height = rh;
        const c2d = outCanvas.getContext('2d');
        if (!c2d) return;
        const imgData = c2d.createImageData(rw, rh);
        const rowStride = rw * 4;
        for (let y = 0; y < rh; y++) {
          const srcOffset = (rh - 1 - y) * rowStride;
          const dstOffset = y * rowStride;
          imgData.data.set(pixels.subarray(srcOffset, srcOffset + rowStride), dstOffset);
        }
        c2d.putImageData(imgData, 0, 0);
        const dataUrl = outCanvas.toDataURL('image/png');
        const b64 = dataUrl.split(',')[1] ?? '';
        const binStr = atob(b64);
        const bytes = new Uint8Array(binStr.length);
        for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
        onExportPng(bytes);
      } finally {
        gl.setRenderTarget(prevTarget);
        rt.dispose();
        gl.render(scene, camera);
      }
    },
    [onExportPng]
  );

  const maxBimFloor = useMemo(() => {
    const indices = Object.values(bim.levels).map((lv) => lv.floor_index);
    return indices.length > 0 ? Math.max(...indices) : 0;
  }, [bim.levels]);
  const visibleMax = showAllFloors ? Math.max(0, site.num_floors - 1, maxBimFloor) : activeFloorIndex;

  return (
    <div className="relative w-full h-full bg-slate-950">
      {/* 3D Controls Overlay */}
      <div className="absolute top-3 left-3 right-3 z-10 flex flex-wrap items-center gap-2.5 bg-slate-900/90 backdrop-blur border border-slate-700 rounded-xl px-3 py-2 shadow-lg text-xs">
        <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg p-0.5">
          {(
            [
              { label: 'Morning', h: 8.5 },
              { label: 'Noon', h: 12.5 },
              { label: 'Golden', h: 17.0 },
              { label: 'Night', h: 20.0 },
            ] as const
          ).map((sp) => (
            <button
              key={sp.label}
              type="button"
              onClick={() => setSunHour(sp.h)}
              className={`px-2 py-0.5 rounded text-[11px] cursor-pointer ${
                Math.abs(sunHour - sp.h) < 0.6
                  ? 'bg-amber-500 text-slate-950 font-semibold'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              {sp.label}
            </button>
          ))}
        </div>

        <label className="flex items-center gap-1.5 text-slate-300">
          <Sun className="w-3.5 h-3.5 text-amber-400" />
          <input
            type="range"
            min={6}
            max={20}
            step={0.5}
            value={sunHour}
            onChange={(e) => setSunHour(Number(e.target.value))}
            className="w-20 accent-amber-400"
          />
        </label>

        <label className="flex items-center gap-1.5 text-slate-300">
          <Scissors className="w-3.5 h-3.5 text-sky-400" />
          <span>Cut {clipHeightM.toFixed(1)}m</span>
          <input
            type="range"
            min={1.0}
            max={maxHeightM}
            step={0.2}
            value={clipHeightM}
            onChange={(e) => setClipHeightM(Number(e.target.value))}
            className="w-20 accent-sky-400"
          />
        </label>

        <div className="flex items-center gap-1 bg-slate-950 border border-slate-800 rounded-lg p-0.5">
          {(
            [
              { id: 'iso', label: 'Iso' },
              { id: 'north', label: 'N Elev' },
              { id: 'east', label: 'E Elev' },
              { id: 'top', label: 'Plan' },
            ] as const
          ).map((cp) => (
            <button
              key={cp.id}
              type="button"
              onClick={() => setCameraPreset({ id: cp.id, nonce: Date.now() })}
              className="px-2 py-0.5 rounded text-[11px] text-slate-300 hover:bg-slate-800 cursor-pointer"
            >
              {cp.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => setShowAllFloors(!showAllFloors)}
          className={`px-2 py-1 rounded-lg border cursor-pointer ${
            showAllFloors
              ? 'bg-sky-500/20 border-sky-400 text-sky-300'
              : 'bg-slate-800 border-slate-700 text-slate-300'
          }`}
        >
          {showAllFloors ? 'All Floors' : `Up to L${activeFloorIndex}`}
        </button>

        <button
          type="button"
          onClick={() => {
            setWalkthrough(!walkthrough);
            if (!walkthrough) setClipHeightM(maxHeightM);
          }}
          className={`px-2 py-1 rounded-lg border flex items-center gap-1 cursor-pointer ${
            walkthrough
              ? 'bg-emerald-500/20 border-emerald-400 text-emerald-300'
              : 'bg-slate-800 border-slate-700 text-slate-300'
          }`}
        >
          <Eye className="w-3.5 h-3.5" /> Eye-Level
        </button>

        {onExportPng && (
          <button
            type="button"
            onClick={() => captureRenderPng(2)}
            className="px-2.5 py-1 rounded-lg bg-amber-600/80 hover:bg-amber-500 border border-amber-400/50 text-white flex items-center gap-1 cursor-pointer font-medium"
          >
            <Camera className="w-3.5 h-3.5" /> PNG (2×)
          </button>
        )}

        <button
          type="button"
          onClick={onExportGlb}
          className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-600 text-slate-200 flex items-center gap-1 cursor-pointer"
        >
          <Download className="w-3.5 h-3.5" /> .GLB
        </button>
      </div>

      {bim.theme && (
        <div className="absolute bottom-3 left-3 z-10 bg-slate-900/85 border border-slate-700/80 rounded-lg px-2.5 py-1 text-[11px] text-slate-300 flex items-center gap-2 pointer-events-none">
          <span
            style={{ backgroundColor: bim.theme.accent_cladding_color }}
            className="w-3 h-3 rounded-full border border-white/30"
          />
          <span className="font-medium text-amber-200">{bim.theme.style_name}</span>
          <span className="text-slate-500">•</span>
          <span className="capitalize">{bim.theme.floor_material}</span>
          {glbSizeKb !== null && (
            <>
              <span className="text-slate-500">•</span>
              <span className="text-emerald-300 font-mono">GLB {glbSizeKb} KB</span>
            </>
          )}
        </div>
      )}

      <ViewportErrorBoundary>
        <Canvas
          shadows
          dpr={[1, 1.5]}
          camera={{ position: [18, 15, 18], fov: 45, near: 0.1, far: 220 }}
          gl={{
            antialias: true,
            preserveDrawingBuffer: true,
            powerPreference: 'high-performance',
            localClippingEnabled: true,
          }}
          onCreated={({ gl, scene, camera }) => {
            rendererRef.current = { gl, scene, camera };
          }}
        >
          <SceneContent
            site={site}
            bim={bim}
            activeFloorIndex={activeFloorIndex}
            maxFloorVisible={visibleMax}
            sunHour={sunHour}
            clipHeightM={clipHeightM}
            walkthrough={walkthrough}
            cameraPreset={cameraPreset}
          />
        </Canvas>
      </ViewportErrorBoundary>
    </div>
  );
};
