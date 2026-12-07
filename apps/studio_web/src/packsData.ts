import type { CurrencyCode, DCRPackSummary } from './types';

export const DCR_PACKS: DCRPackSummary[] = [
  {
    pack_id: 'in_bbmp_res',
    name: 'BBMP Bengaluru Residential (RMP 2015)',
    country: 'India',
    jurisdiction: 'Bengaluru (BBMP)',
    default_unit_system: 'metric',
    advisory_note:
      'Plot-area tiered setbacks (0–60m² / 60–150m² / 150–400m² / >400m²), road-width FAR caps, and stilt FAR exemption.',
  },
  {
    pack_id: 'in_delhi_ubbl_res',
    name: 'Delhi UBBL 2016 Residential',
    country: 'India',
    jurisdiction: 'Delhi NCR (MCD/DDA)',
    default_unit_system: 'metric',
    advisory_note:
      'UBBL 2016 tiered ground coverage, stilt-plus-four parking norms, and front/rear setbacks.',
  },
  {
    pack_id: 'nbc_india_2016',
    name: 'National Building Code of India (NBC 2016)',
    country: 'India',
    jurisdiction: 'Pan-India Model Code',
    default_unit_system: 'metric',
    advisory_note:
      'NBC 2016 Part 3 & Part 4 habitable room sizes, stair riser/tread/headroom, and daylight/ventilation ratios.',
  },
  {
    pack_id: 'us_irc_res',
    name: 'IRC 2024 Single/Two-Family Residential',
    country: 'USA',
    jurisdiction: 'International Residential Code',
    default_unit_system: 'imperial',
    advisory_note:
      'IRC R303/R304/R311 egress windows, stair max 7.75" riser / min 10" tread, and smoke/CO clearances.',
  },
  {
    pack_id: 'us_ibc_comm',
    name: 'IBC 2024 Commercial / Studio / Cafe',
    country: 'USA',
    jurisdiction: 'International Building Code',
    default_unit_system: 'imperial',
    advisory_note:
      'IBC Group B/A-2 commercial egress, ADA corridor widths, and sprinklered travel distances.',
  },
  {
    pack_id: 'custom_bylaw',
    name: 'Custom Site Bylaws & Overrides',
    country: 'Custom',
    jurisdiction: 'User Defined',
    default_unit_system: 'metric',
    advisory_note:
      'Uses explicit user-entered Front/Rear/Left/Right setbacks, Max Ground Coverage %, and Max FAR.',
  },
];

export const CITY_OPTIONS: Record<CurrencyCode, Array<{ key: string; label: string; climate: string }>> = {
  INR: [
    { key: 'bengaluru', label: 'Bengaluru (1.08x • Temperate)', climate: 'temperate' },
    { key: 'delhi_ncr', label: 'Delhi NCR (1.05x • Composite)', climate: 'composite' },
    { key: 'mumbai', label: 'Mumbai MMR (1.22x • Coastal Humid)', climate: 'tropical_humid' },
    { key: 'chennai', label: 'Chennai (1.02x • Coastal Humid)', climate: 'tropical_humid' },
    { key: 'hyderabad', label: 'Hyderabad (1.00x • Hot Dry)', climate: 'hot_dry' },
    { key: 'pune', label: 'Pune (1.04x • Temperate)', climate: 'temperate' },
    { key: 'tier2_baseline', label: 'India Tier-2 City (0.92x)', climate: 'composite' },
  ],
  USD: [
    { key: 'us_national_avg', label: 'US National Average (1.00x)', climate: 'composite' },
    { key: 'us_high_cost', label: 'US Coastal / Pacific NW (1.32x)', climate: 'temperate' },
    { key: 'us_moderate', label: 'US Sunbelt / Southeast (0.88x • Humid)', climate: 'tropical_humid' },
    { key: 'us_hot_dry', label: 'US Southwest / Phoenix (0.96x • Hot Dry)', climate: 'hot_dry' },
    { key: 'us_cold_north', label: 'US Midwest / Cold North (1.12x)', climate: 'cold_temperate' },
  ],
  EUR: [
    { key: 'us_national_avg', label: 'EU Baseline (1.00x)', climate: 'temperate' },
    { key: 'us_high_cost', label: 'Western Europe Metro (1.32x)', climate: 'temperate' },
  ],
  GBP: [
    { key: 'london', label: 'London / UK SE (1.32x)', climate: 'temperate' },
    { key: 'us_national_avg', label: 'UK Regional (1.00x)', climate: 'temperate' },
  ],
};

export const THEME_PRESET_OPTIONS = [
  {
    id: 'warm_modern',
    label: 'Warm Contemporary',
    wallHex: '#EFEAE1',
    accentHex: '#9E6B43',
    desc: 'Warm limewash plaster, teak louvers & marble flooring',
  },
  {
    id: 'minimalist_nordic',
    label: 'Scandinavian Minimal',
    wallHex: '#F4F4F5',
    accentHex: '#64748B',
    desc: 'Crisp pale plaster, slate trim & oak accents',
  },
  {
    id: 'tropical_courtyard',
    label: 'Tropical Courtyard',
    wallHex: '#E7DFD3',
    accentHex: '#B45309',
    desc: 'Deep chajjas, terracotta jali & breathable veranda tones',
  },
  {
    id: 'luxury_dark',
    label: 'Architectural Dark',
    wallHex: '#334155',
    accentHex: '#D97706',
    desc: 'Charcoal monoliths, bronze trim & warm cove lighting',
  },
];
