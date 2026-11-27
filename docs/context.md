# Erosion Simulator Context

This document captures the current design goals, data model, simulation loop, visualization approach, and planned file layout for the Python + VisPy hydraulic erosion simulator.

## Goals
- Real-time hydraulic erosion on large grids (512²–1024²) at interactive frame rates.
- Tunable, educational, and visually clear: terrain shape, water movement, sediment balance, ongoing erosion/deposition.
- GPU-accelerated visualization via VisPy; CPU simulation to start, GPU compute hooks later.

## Core Data Model (2D grid, flattened to 1D arrays)
- `elevation`: land surface height.
- `water`: water depth on cell.
- `sediment`: suspended sediment amount.
- `flow_out`: per-neighbor outflow amounts (4 or 8 neighbors).
- `velocity`: scalar flow speed.
- `hardness` (optional/rec): resistance to erosion.
- Derived per-step: `total_height`, `sediment_capacity`.

## Simulation Loop (per tick)
1) Rain input: add uniform or masked rain to `water`.
2) Total height: `total = elevation + water`.
3) Flow: distribute `water` to lower neighbors proportionally to positive height differences; clamp sum(outflow) ≤ water.
4) Velocity: from flow magnitude and depth (e.g., `vel = flow_out_sum / max(water, eps)`).
5) Sediment capacity: `cap = Kc * vel * water * (1 / max(hardness, eps))`.
6) Erode/deposit:
   - If `sediment < cap`: erode `min(cap - sediment, elevation, max_erode_step)`.
   - Else deposit excess sediment; adjust `elevation` accordingly.
7) Transport: move `water` and `sediment` along flow fractions using double buffers.
8) Evaporation: linear or multiplicative decay of `water`.
9) Optional thermal pass: redistribute if local slope exceeds angle of repose.
10) Cleanup: clamp non-negativity; zero tiny values.

## Key Parameters
- Rain: `rain_rate`, spatial mask/storm duration.
- Flow: neighbor mode (4/8), `flow_factor`, `min_water_depth`.
- Erosion: `Kc`, `max_erode_step`, `hardness_scale`.
- Deposition: optional `deposition_bias`.
- Evaporation: `evap_rate` or `evap_const`.
- Thermal: `angle_of_repose`, `thermal_rate`.
- Stability: global clamps on per-step erosion/deposition.

## Visualization (VisPy)
- Base terrain: color ramp (dark green → light green → tan → brown → gray → white) with hillshade; grayscale toggle.
- Water: blue overlay with alpha by depth; optional animated shimmer; flow arrows scaled by velocity.
- Sediment: suspended load overlay (yellow → orange → red) blended additively.
- Erosion/deposition heatmap: red (erosion) / blue (deposition) with per-frame decay.
- Combined default stack: terrain ramp + hillshade → water overlay → flow arrows → sediment overlay → optional heatmap.
- 3D option: extruded height mesh, translucent water plane, flow particles following flow field.

## Planned Code Layout (Python)
- `src/`
  - `config.py`: parameters and presets (arid/humid/flash flood).
  - `grid.py`: array creation, indexing helpers (flattened 1D), neighbor offsets.
  - `simulation/`
    - `state.py`: container for arrays and double buffers.
    - `steps.py`: pure functions for rain, flow, velocity, capacity, erosion/deposition, transport, evaporation, thermal.
    - `scheduler.py`: orchestrates per-tick pipeline; handles swaps and timing.
  - `render/`
    - `colormaps.py`: LUT generation for terrain, water, sediment, heatmap.
    - `vispy_app.py`: VisPy Canvas, texture updates, input handling.
    - `layers.py`: manages draw order and toggles (terrain, water, arrows, sediment, heatmap).
    - `geometry.py`: height mesh builder (for 3D mode).
  - `ui/`
    - `controls.py`: simple UI bindings (toggle layers, adjust rates, pause/resume).
  - `main.py`: wiring config → simulation → renderer; runs main loop.
- `tests/`: unit tests for step functions and colormap generation.
- `docs/`: this context and future algorithm notes.

## Immediate Next Steps
- Implement `config.py`, `grid.py`, and `simulation/state.py` scaffolding.
- Build minimal CPU simulation path (4-neighbor) using `steps.py`.
- Wire VisPy 2D texture renderer (`vispy_app.py`) to display terrain ramp + water overlay; add flow arrows once flow vectors exist.
- Add toggles for overlays and presets; validate mass conservation (water+sediment).
