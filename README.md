# Erosion Simulator

Hydraulic erosion on a heightfield, in Python, fast enough to watch. Rain falls,
water runs downhill, moving water picks up rock and slowing water drops it
again. Run it long enough and a smooth noise surface turns into ridges, valleys
and branching drainage networks.

<table>
<tr>
<td align="center"><img src="docs/initial-terrain.jpg" width="100%"><br><sub><b>Initial heightfield</b> — fractal noise, no drainage</sub></td>
<td align="center"><img src="docs/hero-eroded.jpg" width="100%"><br><sub><b>After 1,500 ticks</b> — valleys, ridgelines and alluvial fans</sub></td>
</tr>
</table>

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Watch it run
.venv/bin/python -m src.main --size 256 --preset default --terrain mountain

# Or run it headless and save snapshots
.venv/bin/python -m src.main --headless --size 512 --preset default \
    --terrain mountain --target-ticks 1500 --output-dir outputs

# Render a saved state as a hillshade (the images above)
.venv/bin/python tools/render_showcase.py outputs/final_state.npz out.png --scale 2
```

The headless path does not need a GUI toolkit. The interactive viewer needs one
of PyQt6/PyQt5/PySide6/PySide2/glfw/pyglet — `--headless` works without any of
them.

---

## The step the whole thing is built around

Every field is a flat `float32` array, and every per-cell operation is a
`@njit(parallel=True)` kernel over it ([src/simulation/jit_steps.py](src/simulation/jit_steps.py)).
One tick is:

1. **Rain** — add water, uniformly or masked.
2. **Flow** — for each cell, distribute outflow to lower neighbours in
   proportion to the drop in `elevation + water`, clamped so a cell can never
   send away more water than it holds. That clamp is the whole stability story;
   without it the field oscillates and then diverges.
3. **Capacity** — how much sediment this flow *can* carry, from velocity and
   depth.
4. **Erode or deposit** — carrying less than capacity erodes the bed; carrying
   more drops the excess. This single signed comparison is what carves valleys
   in the fast water and builds fans where it slows.
5. **Transport** — move water and suspended sediment along the flow fractions,
   double-buffered so a cell is never read after it has been written.
6. **Evaporate** — multiplicative decay, plus an optional linear term.
7. **Thermal settle** — redistribute material wherever the local slope exceeds
   the angle of repose, so cliffs do not stand up forever.

Capacity has two models. The default is the usual `velocity × depth`; the
alternative is **stream power** (`compute_capacity_stream_power_flat`), which
scales with discharge and slope and produces noticeably more realistic
long-profile concavity in big channels.

## Rain comes in storms, not drizzle

`--rain-on` / `--rain-off` alternate wet and dry spells rather than raining
constantly. This matters more than it sounds. Under constant rain the water
film never thins, every cell stays above the erosion threshold, and the terrain
erodes everywhere at once into mush. With storms, the water drains between
spells and concentrates into the channels it has already cut, so the next storm
deepens existing valleys instead of flattening the whole map — which is how
drainage networks become networks.

## Tectonics first, then weather

`--terrain tectonic` runs a plate model before any rain falls: plates of
differing density, velocities, collision uplift and trench formation. The
simulator saves a `pretectonic` snapshot alongside `initial` and `final`, so a
run shows all three stages. Erosion then acts on structure that already has
mountain belts and basins rather than on undifferentiated noise.

## Presets

| preset | what changes |
| --- | --- |
| `default` | balanced |
| `arid` | little rain, fast evaporation — sharp, sparse incision |
| `humid` | heavy rain, slow evaporation, higher capacity — broad valleys |
| `flash` | brief violent rain |
| `river` | tuned for long-lived channels |
| `classic` | the textbook parameter set |

Terrain generators: `mountain`, `slope`, `tectonic`. Every constant lives in
[src/config.py](src/config.py).

## Why `tools/render_showcase.py` exists

The in-app colormaps map elevation straight onto a lookup table. That is the
right choice for live inspection — you want to read absolute height — but once
a heightfield has been cut into thousands of narrow channels, adjacent cells
land in different LUT buckets and the image dithers into noise.
`render_showcase.py` shades by **slope** instead, with a Horn hillshade and a
water overlay, so drainage reads as landform.

It also normalises on the 0.5–99.5 percentile rather than min/max. A single
boundary cell can accumulate a deposition spike orders of magnitude above the
rest of the field; normalising on the true maximum flattens the entire map to
one colour.

## Layout

| path | what it is |
| --- | --- |
| [src/simulation/jit_steps.py](src/simulation/jit_steps.py) | every numba kernel: flow, capacity, erode/deposit, transport, settle, fans |
| [src/simulation/steps.py](src/simulation/steps.py) | the pure-numpy reference implementations the kernels must match |
| [src/simulation/scheduler.py](src/simulation/scheduler.py) | tick ordering and the rain cycle |
| [src/simulation/state.py](src/simulation/state.py) | the field arrays and terrain generation |
| [src/render/vispy_app.py](src/render/vispy_app.py) | interactive 2D viewer |
| [src/render/vispy_app_3d.py](src/render/vispy_app_3d.py) | 3D surface view |
| [tools/render_showcase.py](tools/render_showcase.py) | offline hillshade renderer |
| [src/config.py](src/config.py) | every tunable, and the presets |

## Built with

Python, numpy and numba for the simulation; VisPy for the interactive viewer;
Pillow for offline rendering.
