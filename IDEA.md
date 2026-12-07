# Agentic AEC Studio — Next-Generation Concept & Architecture Idea

Independent next-generation architectural studio built around **AI agents operating tuned open-source AEC, building-physics, structural, and photorealistic rendering tools** end-to-end — overcoming the design-expressiveness, physics, and visual realism ceilings of static box/template generators.

---

## Core Idea

Instead of forcing an LLM to write brittle low-level CAD scripts from scratch *or* constraining buildings to procedural viewport primitives, expose a **curated, fault-tolerant toolkit of tuned open-source AEC engines** behind typed MCP / CLI agent interfaces + a visual feedback loop:

1. **Deterministic Spatial Zoning Core (Retained as an Agent Tool):**
   - Wrap `OR-Tools CP-SAT + Shapely + DCEL` as high-level layout/feasibility tools (`solve_zoning_envelope`, `verify_setbacks_and_circulation`) so agents never hallucinate overlapping rooms, trapped corridors, or code-illegal footprints.
2. **Parametric CAD & OpenBIM Engine (`Blender` + `Bonsai / BlenderBIM` + `Build123d`):**
   - Semantic, agent-safe geometry primitives (`sculpt_massing`, `add_curved_stair`, `add_facade_louvers`, `apply_pbr_material_graph`, `run_clearance_raycast_audit`) authoring native IFC4 and high-detail B-Rep/mesh geometry.
3. **Real Physics & Structural Verification Tools:**
   - **Daylight & Climate (`Ladybug Tools` + `Radiance` + `EnergyPlus`):** Simulate annual daylight autonomy (`sDA/ASE`), glare, cooling loads, and optimize shading chajjas/glazing ratios for the exact site climate & orientation.
   - **Structural (`OpenSeesPy` / `CalculiX`):** Verify actual slab/beam/column utilization, cantilevers, and drift rather than heuristic sizing rules.
   - **Cost & Specification Engine:** Structured catalog pricing + cross-sheet linked BOQ compilation.
4. **Photorealistic Visualization & Multi-Agent Vision Critique Loop:**
   - Specialized agent roles (**Spatial Architect -> Structural & Physics Auditor -> Exterior & Interior Designer -> Vision Critique Agent**) inspect headless `Blender EEVEE/Cycles` renders (plans, 4 elevations, section cuts, and interior cameras), critique proportions, daylight dark spots, and furniture collisions, and iterate deterministically until verified.
5. **Optional Stage 2 R&D — Domain-Tuned Architect Policy Model:**
   - Log verified multi-turn trajectories against automated geometry/code/physics verifiers and SFT/RL-tune an open-weight tool-using model on this exact AEC SDK for low-latency local studio execution.
