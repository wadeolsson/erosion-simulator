# How to Run the Erosion Simulator

## Install dependencies
```
python3 -m pip install -r requirements.txt
```

## Interactive mode (with VisPy viewer)
```
python3 -m src.main --size 256 --preset default --terrain mountain
```
Flags:
- `--preset` erosion parameters: `default`, `arid`, `humid`, `flash`, `river`, `classic`
- `--terrain` heightfield: `mountain` (default), `slope`, `tectonic`
- `--size` grid width/height (square)
- `--tectonic-only-steps` override tectonic steps for the pre-pass before erosion (interactive)
- `--live-tectonic-steps` run tectonic steps in the viewer before erosion starts (movement speed set by config tectonic_velocity_min/max)

Controls (viewer):
- `space` pause/resume
- `t` rain on/off
- `+`/`-` ticks per frame
- `w` water overlay, `s` sediment overlay, `h` heatmap, `g` grayscale, `l` slope shading
- Mouse left-drag: add water (brush), `[`/`]` change brush radius

## Headless autorun (no per-tick rendering)
Runs cycles of rain on/off until `--target-ticks` reached, saves snapshots, and exits (optionally opens viewer on final state).
```
python3 -m src.main --headless --target-ticks 5000 --rain-on 50 --rain-off 200 --output-dir outputs
```
Optional:
- `--view-final` open viewer on final state after run
- `--preset`, `--terrain`, `--size` as above
Headless rain intervals are randomized between `[rain_on_min, rain_on_max]` and `[rain_off_min, rain_off_max]` if specified (see CLI flags below).

Outputs (headless):
- `<output-dir>/initial.png`, `final.png` (terrain with slope shading + water/sediment overlays)
- `<output-dir>/initial_state.npz`, `final_state.npz` (elevation, water, sediment, config)

## Tweaking presets and defaults
- `src/config.py`: adjust global defaults or preset functions (`preset_arid/humid/flash`), e.g. `rain_rate`, `evaporation_rate`, `max_outflow_fraction`, `max_erode_step`, `terrain_smooth_steps`, `vertical_exaggeration`.
- Terrain generation: `src/main.py` → `build_initial_elevation` (mountain) and `build_slope_elevation` (slope). Increase `base_scale`/reduce `octaves` for larger features, or tweak `terrain_smooth_steps` to soften extremes.
- Hardness: by default derived from initial elevation (peaks erode slower). Override by passing a custom hardness map to `initialize_state` if you wire that in.
