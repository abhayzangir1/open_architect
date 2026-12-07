import React, { useEffect, useMemo, useState } from 'react';
import {
  Sparkles,
  Palette,
  Home,
  Sofa,
  Compass,
  CheckCircle2,
  Cpu,
} from 'lucide-react';
import { api } from '../api/client';
import { THEME_PRESET_OPTIONS } from '../packsData';
import type {
  FinishTier,
  FloorMaterialTag,
  RealizedBIM,
  RoomInteriorSpec,
  SpaceVolume,
} from '../types';

interface Props {
  projectId: string;
  branchId: string;
  bim: RealizedBIM;
  studioMode: boolean;
  onRefreshState: () => Promise<void>;
  onRunCrewPrompt: (prompt: string) => Promise<void>;
  onError: (err: unknown) => void;
  onBusyChange?: (busy: boolean) => void;
}

type StudioTab = 'looks' | 'exterior' | 'interior' | 'rationale';

export const Stage5DesignStudio: React.FC<Props> = ({
  branchId,
  bim,
  studioMode,
  onRefreshState,
  onRunCrewPrompt,
  onError,
  onBusyChange,
}) => {
  const [activeTab, setActiveTab] = useState<StudioTab>('looks');
  const [aiPrompt, setAiPrompt] = useState('');
  const [saving, setSaving] = useState(false);

  const [extColor, setExtColor] = useState(bim.theme?.exterior_wall_color ?? '#EFEAE1');
  const [accentColor, setAccentColor] = useState(bim.theme?.accent_cladding_color ?? '#9E6B43');
  const [finishTier, setFinishTier] = useState<FinishTier>(bim.site?.finish_tier ?? 'standard');

  useEffect(() => {
    setExtColor(bim.theme?.exterior_wall_color ?? '#EFEAE1');
    setAccentColor(bim.theme?.accent_cladding_color ?? '#9E6B43');
    if (bim.site?.finish_tier) setFinishTier(bim.site.finish_tier);
  }, [bim.theme, bim.site?.finish_tier, bim.rev_sha256]);

  const allSpaces: SpaceVolume[] = useMemo(
    () =>
      Object.values(bim.spaces ?? {}).sort(
        (a, b) => a.floor_index - b.floor_index || a.label.localeCompare(b.label)
      ),
    [bim.spaces]
  );

  const [selectedSpaceId, setSelectedSpaceId] = useState<string>(allSpaces[0]?.space_id ?? '');

  useEffect(() => {
    if (allSpaces.length && !allSpaces.some((s) => s.space_id === selectedSpaceId)) {
      setSelectedSpaceId(allSpaces[0].space_id);
    }
  }, [allSpaces, selectedSpaceId]);

  const selectedRoomInterior = bim.room_interiors?.[selectedSpaceId];
  const [roomFloorFinish, setRoomFloorFinish] = useState<RoomInteriorSpec['floor_finish']>(
    selectedRoomInterior?.floor_finish ?? 'marble'
  );
  const [roomWallHex, setRoomWallHex] = useState(
    selectedRoomInterior?.wall_paint_hex ?? bim.theme?.interior_wall_color ?? '#FAF7F2'
  );
  const [roomAccentTreatment, setRoomAccentTreatment] = useState<
    RoomInteriorSpec['accent_wall_treatment']
  >(selectedRoomInterior?.accent_wall_treatment ?? 'fluted_oak');
  const [roomAccentHex, setRoomAccentHex] = useState(
    selectedRoomInterior?.accent_color_hex ?? bim.theme?.accent_cladding_color ?? '#9E6B43'
  );
  const [roomCeiling, setRoomCeiling] = useState<RoomInteriorSpec['ceiling_design']>(
    selectedRoomInterior?.ceiling_design ?? 'gypsum_cove_led'
  );
  const [roomLightingK, setRoomLightingK] = useState<number>(
    selectedRoomInterior?.lighting_temp_k ?? bim.theme?.light_warmth_kelvin ?? 3000
  );

  useEffect(() => {
    const ri = bim.room_interiors?.[selectedSpaceId];
    if (ri) {
      setRoomFloorFinish(ri.floor_finish);
      setRoomWallHex(ri.wall_paint_hex);
      setRoomAccentTreatment(ri.accent_wall_treatment);
      setRoomAccentHex(ri.accent_color_hex);
      setRoomCeiling(ri.ceiling_design);
      setRoomLightingK(ri.lighting_temp_k);
    } else {
      const tf = bim.theme?.floor_material;
      setRoomFloorFinish(
        tf === 'wood' ? 'wood_plank' : tf === 'tile' ? 'matte_tile' : tf === 'terrazzo' ? 'terrazzo' : 'marble'
      );
      setRoomWallHex(bim.theme?.interior_wall_color ?? '#FAF7F2');
      setRoomAccentTreatment('fluted_oak');
      setRoomAccentHex(bim.theme?.accent_cladding_color ?? '#9E6B43');
      setRoomCeiling('gypsum_cove_led');
      setRoomLightingK(bim.theme?.light_warmth_kelvin ?? 3000);
    }
  }, [selectedSpaceId, bim.room_interiors, bim.theme, bim.rev_sha256]);

  const applyThemePreset = async (themeId: string) => {
    setSaving(true);
    onBusyChange?.(true);
    try {
      await api.editTheme(themeId, branchId || bim.branch_id);
      await onRefreshState();
    } catch (err) {
      onError(err);
    } finally {
      setSaving(false);
      onBusyChange?.(false);
    }
  };

  const applyStylePatch = async () => {
    setSaving(true);
    onBusyChange?.(true);
    try {
      await api.patchDesign({
        op: 'update_style',
        branch_id: branchId || bim.branch_id,
        expected_rev_sha256: bim.rev_sha256,
        payload: {
          theme_id: bim.theme?.theme_id,
          exterior_wall_color: extColor,
          accent_cladding_color: accentColor,
          finish_tier: finishTier,
        },
      });
      await onRefreshState();
    } catch (err) {
      onError(err);
    } finally {
      setSaving(false);
      onBusyChange?.(false);
    }
  };

  const applyRoomInteriorPatch = async () => {
    if (!selectedSpaceId) return;
    setSaving(true);
    onBusyChange?.(true);
    const floorTag: FloorMaterialTag =
      roomFloorFinish === 'wood_plank' || roomFloorFinish === 'herringbone_oak'
        ? 'wood'
        : roomFloorFinish === 'matte_tile'
          ? 'tile'
          : roomFloorFinish === 'terrazzo'
            ? 'terrazzo'
            : 'marble';
    try {
      await api.patchDesign({
        op: 'update_style',
        target_id: selectedSpaceId,
        branch_id: branchId || bim.branch_id,
        expected_rev_sha256: bim.rev_sha256,
        payload: {
          space_id: selectedSpaceId,
          floor_material: floorTag,
          interior_wall_color: roomWallHex,
          accent_cladding_color: roomAccentHex,
          light_warmth_kelvin: roomLightingK,
          floor_finish: roomFloorFinish,
          accent_wall_treatment: roomAccentTreatment,
          ceiling_design: roomCeiling,
          wall_paint_hex: roomWallHex,
          accent_color_hex: roomAccentHex,
          lighting_temp_k: roomLightingK,
        },
      });
      await onRefreshState();
    } catch (err) {
      onError(err);
    } finally {
      setSaving(false);
      onBusyChange?.(false);
    }
  };

  const handleRunCrew = async (e: React.FormEvent) => {
    e.preventDefault();
    const p = aiPrompt.trim();
    if (!p) return;
    setAiPrompt('');
    await onRunCrewPrompt(p);
  };

  const eff = bim.efficiency_report;
  const rationales = Object.values(bim.rationales ?? {});

  return (
    <aside className="w-[390px] xl:w-[440px] shrink-0 h-full bg-slate-900 border-l border-slate-800 flex flex-col text-slate-100">
      <div className="p-3.5 border-b border-slate-800 space-y-2 shrink-0">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold text-white flex items-center gap-1.5">
              <Palette className="w-4 h-4 text-amber-400" />
              Stage 5 — Architectural Style &amp; Interiors
            </h2>
            <p className="text-[11px] text-slate-400">
              {bim.theme?.style_name ?? 'Warm Contemporary'} • Rev {bim.revision_id}
            </p>
          </div>
          {bim.boq_summary && typeof bim.boq_summary.estimated_cost === 'number' && (
            <div className="text-right bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1">
              <div className="text-[10px] text-slate-400 uppercase">Est. Cost</div>
              <div className="text-xs font-mono font-bold text-emerald-300">
                {String(bim.boq_summary.symbol ?? '')}
                {Number(bim.boq_summary.estimated_cost).toLocaleString()}
              </div>
            </div>
          )}
        </div>

        <div className="grid grid-cols-4 gap-1 bg-slate-950 p-1 rounded-xl border border-slate-800 text-[11px]">
          {(
            [
              ['looks', 'Themes', Sparkles],
              ['exterior', 'Facade', Home],
              ['interior', 'Interiors', Sofa],
              ['rationale', 'Rationales', Compass],
            ] as const
          ).map(([id, label, Icon]) => (
            <button
              key={id}
              type="button"
              onClick={() => setActiveTab(id)}
              className={`py-1.5 px-1.5 rounded-lg flex items-center justify-center gap-1 transition cursor-pointer ${
                activeTab === id
                  ? 'bg-sky-500 text-white font-semibold'
                  : 'text-slate-300 hover:bg-slate-800'
              }`}
            >
              <Icon className="w-3 h-3 shrink-0" />
              <span className="truncate">{label}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
        {activeTab === 'looks' && (
          <>
            <form
              onSubmit={handleRunCrew}
              className="bg-slate-950/90 border border-slate-800 rounded-xl p-3 space-y-2.5"
            >
              <div className="text-xs font-semibold text-sky-300 flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" /> AI Exterior &amp; Interior Restyle
              </div>
              <textarea
                rows={2}
                value={aiPrompt}
                onChange={(e) => setAiPrompt(e.target.value)}
                placeholder="e.g. Switch to Tropical Courtyard theme with luxury finishes and warm lighting..."
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-2 text-xs text-white placeholder-slate-500 focus:outline-none focus:border-sky-400"
              />
              <div className="flex justify-end">
                <button
                  type="submit"
                  disabled={saving || !aiPrompt.trim()}
                  className="px-3 py-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-indigo-500 hover:from-sky-400 hover:to-indigo-400 disabled:opacity-50 text-white text-xs font-semibold cursor-pointer"
                >
                  Run StudioCrew Restyle
                </button>
              </div>
            </form>

            <div className="space-y-2">
              <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wide">
                Architectural Theme Presets
              </h3>
              <div className="grid grid-cols-1 gap-2">
                {THEME_PRESET_OPTIONS.map((tp) => {
                  const active = bim.theme?.theme_id === tp.id;
                  return (
                    <button
                      key={tp.id}
                      type="button"
                      disabled={saving}
                      onClick={() => void applyThemePreset(tp.id)}
                      className={`text-left rounded-xl border p-3 transition cursor-pointer disabled:opacity-50 ${
                        active
                          ? 'bg-sky-950/40 border-sky-400 ring-1 ring-sky-400/40'
                          : 'bg-slate-950 border-slate-800 hover:border-slate-600'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2 mb-1">
                        <span className="text-xs font-semibold text-white">{tp.label}</span>
                        <span className="flex gap-1.5">
                          <span
                            className="w-3 h-3 rounded-full border border-white/25"
                            style={{ backgroundColor: tp.wallHex }}
                          />
                          <span
                            className="w-3 h-3 rounded-full border border-white/25"
                            style={{ backgroundColor: tp.accentHex }}
                          />
                        </span>
                      </div>
                      <div className="text-[11px] text-slate-400">{tp.desc}</div>
                    </button>
                  );
                })}
              </div>
            </div>
          </>
        )}

        {activeTab === 'exterior' && (
          <div className="space-y-3 bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs">
            <h3 className="font-semibold text-white">Exterior Palette &amp; Finish Tier</h3>
            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="block text-[11px] text-slate-400 mb-1">Wall Render Color</span>
                <input
                  type="color"
                  value={extColor}
                  onChange={(e) => setExtColor(e.target.value)}
                  className="w-full h-8 rounded border border-slate-700 bg-slate-900 cursor-pointer"
                />
              </label>
              <label className="block">
                <span className="block text-[11px] text-slate-400 mb-1">Accent Cladding</span>
                <input
                  type="color"
                  value={accentColor}
                  onChange={(e) => setAccentColor(e.target.value)}
                  className="w-full h-8 rounded border border-slate-700 bg-slate-900 cursor-pointer"
                />
              </label>
            </div>

            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Finish Specification Tier</label>
              <select
                value={finishTier}
                onChange={(e) => setFinishTier(e.target.value as FinishTier)}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs"
              >
                <option value="economy">Economy Spec</option>
                <option value="standard">Standard Spec</option>
                <option value="luxury">Luxury Architectural Spec</option>
              </select>
            </div>

            {bim.exterior_spec && (
              <div className="bg-slate-900 border border-slate-800 rounded-lg p-2.5 space-y-1 text-[11px] text-slate-300">
                <div>
                  Style: <strong className="text-white capitalize">{bim.exterior_spec.architectural_style.replace(/_/g, ' ')}</strong>
                </div>
                <div>
                  Cladding: <span className="capitalize">{bim.exterior_spec.cladding_material.replace(/_/g, ' ')}</span> • Chajja: {bim.exterior_spec.sunshade_chajja_mm} mm
                </div>
                <div>
                  Parapet: <span className="capitalize">{bim.exterior_spec.parapet_style.replace(/_/g, ' ')}</span> • Gate: <span className="capitalize">{bim.exterior_spec.compound_wall_style.replace(/_/g, ' ')}</span>
                </div>
              </div>
            )}

            <button
              type="button"
              disabled={saving}
              onClick={() => void applyStylePatch()}
              className="w-full py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-white font-semibold cursor-pointer"
            >
              {saving ? 'Applying Style...' : 'Apply Exterior & Finish Updates'}
            </button>
          </div>
        )}

        {activeTab === 'interior' && (
          <div className="space-y-3 bg-slate-950 border border-slate-800 rounded-xl p-3 text-xs">
            <div>
              <label className="block text-[11px] text-slate-400 mb-1">Select Realized Space</label>
              <select
                value={selectedSpaceId}
                onChange={(e) => setSelectedSpaceId(e.target.value)}
                className="w-full bg-slate-900 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs font-medium"
              >
                {allSpaces.map((sp) => (
                  <option key={sp.space_id} value={sp.space_id}>
                    Floor {sp.floor_index} • {sp.label} ({sp.area_sqm.toFixed(1)} m²)
                  </option>
                ))}
              </select>
            </div>

            <div className="bg-slate-900 border border-slate-800 rounded-lg p-3 space-y-3 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-white">Per-Room Finish, Accent, Ceiling &amp; Lighting</span>
                {selectedRoomInterior && (
                  <span className="text-[10px] text-sky-300 capitalize">
                    {selectedRoomInterior.style_preset.replace(/_/g, ' ')}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">Floor Finish</span>
                  <select
                    value={roomFloorFinish}
                    onChange={(e) =>
                      setRoomFloorFinish(e.target.value as RoomInteriorSpec['floor_finish'])
                    }
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white"
                  >
                    <option value="marble">Marble</option>
                    <option value="wood_plank">Wood Plank</option>
                    <option value="herringbone_oak">Herringbone Oak</option>
                    <option value="terrazzo">Terrazzo</option>
                    <option value="matte_tile">Matte Tile</option>
                    <option value="granite">Granite</option>
                  </select>
                </label>

                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">Accent Wall Treatment</span>
                  <select
                    value={roomAccentTreatment}
                    onChange={(e) =>
                      setRoomAccentTreatment(
                        e.target.value as RoomInteriorSpec['accent_wall_treatment']
                      )
                    }
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white"
                  >
                    <option value="none">None</option>
                    <option value="fluted_oak">Fluted Oak</option>
                    <option value="stone_vein">Stone Vein</option>
                    <option value="wainscoting">Wainscoting</option>
                    <option value="pastel_limewash">Pastel Limewash</option>
                    <option value="charcoal_panel">Charcoal Panel</option>
                  </select>
                </label>

                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">Ceiling Design</span>
                  <select
                    value={roomCeiling}
                    onChange={(e) =>
                      setRoomCeiling(e.target.value as RoomInteriorSpec['ceiling_design'])
                    }
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white"
                  >
                    <option value="flush">Flush Gypsum</option>
                    <option value="gypsum_cove_led">Gypsum Cove LED</option>
                    <option value="timber_rafters">Timber Rafters</option>
                    <option value="coffered_tray">Coffered Tray</option>
                  </select>
                </label>

                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">
                    Lighting Warmth ({roomLightingK} K)
                  </span>
                  <select
                    value={roomLightingK}
                    onChange={(e) => setRoomLightingK(Number(e.target.value))}
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-xs text-white font-mono"
                  >
                    <option value={2700}>2700 K (Warm)</option>
                    <option value={3000}>3000 K (Soft Warm)</option>
                    <option value={3500}>3500 K (Neutral)</option>
                    <option value={4000}>4000 K (Cool Task)</option>
                    <option value={5000}>5000 K (Daylight)</option>
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">Interior Wall Paint</span>
                  <input
                    type="color"
                    value={roomWallHex}
                    onChange={(e) => setRoomWallHex(e.target.value)}
                    className="w-full h-7 rounded border border-slate-700 bg-slate-950 cursor-pointer"
                  />
                </label>
                <label className="block">
                  <span className="block text-[10px] text-slate-400 mb-1">Accent Color</span>
                  <input
                    type="color"
                    value={roomAccentHex}
                    onChange={(e) => setRoomAccentHex(e.target.value)}
                    className="w-full h-7 rounded border border-slate-700 bg-slate-950 cursor-pointer"
                  />
                </label>
              </div>

              <button
                type="button"
                disabled={saving || !selectedSpaceId}
                onClick={() => void applyRoomInteriorPatch()}
                className="w-full py-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-white font-semibold cursor-pointer"
              >
                {saving ? 'Applying Interior Style...' : 'Apply Room Interior Style'}
              </button>
            </div>

            <button
              type="button"
              disabled={saving || !selectedSpaceId}
              onClick={() =>
                void onRunCrewPrompt(
                  `Update interior palette for ${selectedSpaceId} with ${roomFloorFinish.replace(/_/g, ' ')} floor, ${roomAccentTreatment.replace(/_/g, ' ')} accent, ${roomCeiling.replace(/_/g, ' ')} ceiling, and ${roomLightingK}K lighting`
                )
              }
              className="w-full py-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-sky-300 font-semibold cursor-pointer disabled:opacity-50"
            >
              Ask StudioCrew to Restyle This Room
            </button>
          </div>
        )}

        {activeTab === 'rationale' && (
          <div className="space-y-3">
            {eff && (
              <div className="bg-slate-950 border border-slate-800 rounded-xl p-3 space-y-2 text-xs">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-white">Space Efficiency Metrics</span>
                  <span className="px-2 py-0.5 rounded-full bg-emerald-950 border border-emerald-700 text-emerald-300 font-mono text-[11px]">
                    {eff.efficiency_score}/100 Score
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-2 text-center">
                  <div className="bg-slate-900 rounded-lg p-2 border border-slate-800">
                    <div className="text-[10px] text-slate-400">Net Carpet</div>
                    <div className="font-mono font-semibold text-white">
                      {eff.net_carpet_area_sqm.toFixed(1)} m²
                    </div>
                  </div>
                  <div className="bg-slate-900 rounded-lg p-2 border border-slate-800">
                    <div className="text-[10px] text-slate-400">Circulation</div>
                    <div className="font-mono font-semibold text-amber-300">
                      {eff.circulation_ratio_pct.toFixed(1)}%
                    </div>
                  </div>
                  <div className="bg-slate-900 rounded-lg p-2 border border-slate-800">
                    <div className="text-[10px] text-slate-400">Wet-Wall Share</div>
                    <div className="font-mono font-semibold text-sky-300">
                      {eff.wet_wall_shared_count} pairs
                    </div>
                  </div>
                </div>
                {eff.space_saving_strategies.length > 0 && (
                  <ul className="space-y-1 text-[11px] text-slate-300 pt-1">
                    {eff.space_saving_strategies.map((st, idx) => (
                      <li key={idx} className="flex items-start gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                        <span>{st}</span>
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            )}

            <div className="space-y-2">
              <h3 className="text-xs font-semibold text-slate-200 uppercase tracking-wide">
                Architectural Placement Rationales ({rationales.length})
              </h3>
              {rationales.map((rr) => (
                <div
                  key={rr.space_id}
                  className="bg-slate-950 border border-slate-800 rounded-xl p-2.5 text-[11px] space-y-1"
                >
                  <div className="font-semibold text-sky-300">{rr.space_id}</div>
                  <div className="text-slate-200">{rr.placement_reason}</div>
                  <div className="text-slate-400">
                    Daylight: {rr.daylight_reason} • Ventilation: {rr.ventilation_note}
                  </div>
                  {rr.vastu_or_acoustic_note && (
                    <div className="text-amber-300/90">{rr.vastu_or_acoustic_note}</div>
                  )}
                </div>
              ))}
            </div>

            {studioMode && (bim.agent_traces?.length ?? 0) > 0 && (
              <div className="space-y-1.5">
                <h3 className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                  <Cpu className="w-3.5 h-3.5 text-sky-400" /> AI Crew Traces
                </h3>
                {bim.agent_traces?.map((tr, i) => (
                  <div key={i} className="bg-slate-950 border border-slate-800 rounded-lg p-2 text-[11px]">
                    <div className="flex items-center justify-between text-slate-200 font-medium">
                      <span>{tr.agent_role}</span>
                      <span className="font-mono text-[10px] text-slate-400">
                        {tr.model_used} ({tr.duration_ms}ms)
                      </span>
                    </div>
                    <div className="text-slate-400 mt-0.5">{tr.summary}</div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
