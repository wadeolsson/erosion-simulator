"""
Entry point wiring simulation and VisPy renderer.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image
from vispy import app

from src import config as config_module
from src.config import SimulationConfig
from src.render import colormaps
from src.render.vispy_app import VispyApp
from src.render.vispy_app_3d import VispyApp3D
from src.simulation import scheduler
from src.simulation.state import initialize_state
from src.ui.controls import ControlState


def compose_image(state, config: SimulationConfig, include_water: bool = True, include_sediment: bool = True) -> np.ndarray:
    """
    Compose an RGBA image of terrain (with slope shading) and optional overlays.
    """
    elev = state.elevation
    terrain_lut = colormaps.terrain_lut()
    base = colormaps.apply_lut(elev, terrain_lut, vmin=elev.min(), vmax=elev.max() + 1e-6)
    dy, dx = np.gradient(elev)
    slope = np.sqrt(dx * dx + dy * dy)
    slope_norm = np.clip(slope / (slope.max() + 1e-6), 0.0, 1.0)
    shade = 1.0 - 0.3 * slope_norm
    composed = base.copy()
    composed[..., :3] *= shade[..., None]
    composed[..., 3] = 1.0

    if include_water:
        water_alpha = np.clip(state.water / config.max_visible_water, 0.0, 1.0)[..., None]
        water_color = np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32)
        composed[..., :3] = composed[..., :3] * (1.0 - water_alpha) + water_color[:3] * water_alpha
    if include_sediment:
        sed_norm = np.clip(state.sediment / config.max_visible_sediment, 0.0, 1.0)
        sed_rgba = colormaps.apply_lut(sed_norm, colormaps.sediment_lut(), 0.0, 1.0)
        composed[..., :3] += sed_rgba[..., :3] * 0.4
        composed[..., :3] = np.clip(composed[..., :3], 0.0, 1.0)

    return (np.clip(composed, 0.0, 1.0) * 255).astype(np.uint8)


def save_snapshot(state, config: SimulationConfig, image_path: Path, npz_path: Path) -> None:
    # Terrain + water + sediment
    img = compose_image(state, config, include_water=True, include_sediment=True)
    Image.fromarray(img).save(str(image_path))
    # Sediment view without water overlay
    img_sed = compose_image(state, config, include_water=False, include_sediment=True)
    Image.fromarray(img_sed).save(str(image_path.with_name(image_path.stem + "_sediment.png")))
    # Sediment + water view (explicit)
    img_sed_water = compose_image(state, config, include_water=True, include_sediment=True)
    Image.fromarray(img_sed_water).save(str(image_path.with_name(image_path.stem + "_sediment_water.png")))
    np.savez_compressed(
        npz_path,
        elevation=state.elevation,
        water=state.water,
        sediment=state.sediment,
        hardness=state.hardness,
        config=config.__dict__,
    )


def value_noise(width: int, height: int, scale: int, rng: np.random.Generator) -> np.ndarray:
    """
    Single-octave value noise via bilinear upsampling of a coarse random grid.
    """
    gw = max(2, width // max(1, scale))
    gh = max(2, height // max(1, scale))
    grid = rng.random((gh, gw))
    xs = np.linspace(0, gw - 1, width)
    ys = np.linspace(0, gh - 1, height)
    interp_x = np.array([np.interp(xs, np.arange(gw), row) for row in grid])
    interp_y = np.array([np.interp(ys, np.arange(gh), interp_x[:, i]) for i in range(width)]).T
    return interp_y


def fbm_value_noise(
    width: int,
    height: int,
    base_scale: int = 96,
    octaves: int = 6,
    persistence: float = 0.55,
    lacunarity: float = 2.0,
    ridge: bool = False,
) -> np.ndarray:
    """
    Fractal Brownian motion over value noise; optionally ridged (mountainous).
    """
    rng = np.random.default_rng()
    amplitude = 1.0
    frequency = base_scale
    total = np.zeros((height, width), dtype=np.float32)
    norm = 0.0
    for _ in range(octaves):
        octave = value_noise(width, height, max(1, int(frequency)), rng)
        if ridge:
            octave = 1.0 - np.abs(2.0 * octave - 1.0)  # ridged style
        total += amplitude * octave
        norm += amplitude
        amplitude *= persistence
        frequency = frequency / lacunarity
    return total / max(norm, 1e-6)


def smooth_elevation(elev: np.ndarray, iterations: int = 1) -> np.ndarray:
    """
    Simple box blur smoothing to remove extreme spikes/holes.
    """
    arr = elev
    for _ in range(max(0, iterations)):
        padded = np.pad(arr, 1, mode="edge")
        neigh = (
            padded[:-2, :-2]
            + padded[:-2, 1:-1]
            + padded[:-2, 2:]
            + padded[1:-1, :-2]
            + padded[1:-1, 1:-1]
            + padded[1:-1, 2:]
            + padded[2:, :-2]
            + padded[2:, 1:-1]
            + padded[2:, 2:]
        )
        arr = neigh / 9.0
    return arr


def tectonic_simulate(config: SimulationConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tectonic pre-pass: move plates over multiple steps, applying uplift/trench along boundaries.
    Returns elevation and hardness.
    """
    w, h = config.width, config.height
    rng = np.random.default_rng()

    # Convection cells
    cell_centers = rng.random((config.convection_count, 2))
    cell_centers[:, 0] *= w
    cell_centers[:, 1] *= h
    cell_r = config.convection_radius * np.sqrt(w * w + h * h)
    cell_dir_angles = rng.uniform(0, 2 * np.pi, size=config.convection_count)
    cell_dirs = np.stack([np.cos(cell_dir_angles), np.sin(cell_dir_angles)], axis=1)

    # Plate seeds and properties
    seeds = rng.random((config.tectonic_plate_count, 2))
    seeds[:, 0] *= w
    seeds[:, 1] *= h
    densities = rng.uniform(config.tectonic_density_min, config.tectonic_density_max, size=config.tectonic_plate_count)
    thickness = np.full(config.tectonic_plate_count, 0.2, dtype=np.float32)
    velocities = np.zeros((config.tectonic_plate_count, 2), dtype=np.float32)

    xs = np.arange(w)
    ys = np.arange(h)
    xx, yy = np.meshgrid(xs, ys)
    pts = np.stack([xx, yy], axis=2).reshape(-1, 2)

    elev = np.zeros((h, w), dtype=np.float32)
    hardness = np.ones_like(elev)

    for _ in range(config.tectonic_steps):
        # Plate IDs via Voronoi from current seeds
        dist = np.sqrt(((pts[:, None, :] - seeds[None, :, :]) ** 2).sum(axis=2))
        plate_ids = np.argmin(dist, axis=1).reshape(h, w)

        # Heat field from convection (used for growth)
        heat = np.zeros((h, w), dtype=np.float32)
        for cx, cy, (dx, dy) in zip(cell_centers[:, 0], cell_centers[:, 1], cell_dirs):
            d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            strength = np.clip(1.0 - d / cell_r, 0.0, 1.0)
            heat += strength
        heat = np.clip(heat * config.tectonic_heat_scale, 0.0, 1.0)

        # Plate velocities = average convection dir per plate
        velocities[:] = 0.0
        for pid in range(config.tectonic_plate_count):
            mask = plate_ids == pid
            if mask.any():
                v = np.zeros(2, dtype=np.float32)
                count = mask.sum()
                # Average direction from convection cells weighted by heat
                v[0] = (cell_dirs[:, 0] * (heat[mask].mean())).mean()
                v[1] = (cell_dirs[:, 1] * (heat[mask].mean())).mean()
                s = np.linalg.norm(v)
                if s < 1e-6:
                    ang = rng.uniform(0, 2 * np.pi)
                    v = np.array([np.cos(ang), np.sin(ang)]) * config.tectonic_velocity_min
                else:
                    v = v / s * rng.uniform(config.tectonic_velocity_min, config.tectonic_velocity_max)
                velocities[pid] = v
                # Growth by cooling (inverse heat)
                cool = 1.0 - heat[mask].mean()
                thickness[pid] += config.tectonic_growth * cool * config.tectonic_dt
                densities[pid] = np.clip(densities[pid] + 0.01 * cool * config.tectonic_dt, config.tectonic_density_min, config.tectonic_density_max)

        # Boundary interactions
        elev_step = np.zeros_like(elev)
        hard_step = np.zeros_like(elev)
        for y in range(h):
            for x in range(w):
                pid = plate_ids[y, x]
                for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1)]:
                    nx, ny = x + dx, y + dy
                    if nx < 0 or nx >= w or ny < 0 or ny >= h:
                        continue
                    npid = plate_ids[ny, nx]
                    if npid == pid:
                        continue
                    v_rel = velocities[pid] - velocities[npid]
                    n = np.array([dx, dy], dtype=np.float32)
                    n_norm = np.linalg.norm(n)
                    if n_norm == 0:
                        continue
                    n /= n_norm
                    v_n = np.dot(v_rel, n)
                    dens_p = densities[pid]
                    dens_n = densities[npid]
                    if v_n > 0:  # convergence
                        if dens_p < dens_n:
                            uplift = config.tectonic_uplift_scale * v_n * (dens_n - dens_p) * config.tectonic_dt
                            elev_step[y, x] += uplift
                            hard_step[y, x] += 0.05 * dens_p
                        else:
                            trench = config.tectonic_trench_scale * v_n * (dens_p - dens_n) * config.tectonic_dt
                            elev_step[y, x] -= trench
                    elif v_n < 0:  # divergence -> ridge
                        elev_step[y, x] += config.tectonic_uplift_scale * (-v_n) * 0.05 * config.tectonic_dt
        elev += elev_step
        hardness += hard_step

        # Move seeds
        seeds += velocities * config.tectonic_dt
        seeds[:, 0] = np.mod(seeds[:, 0], w)
        seeds[:, 1] = np.mod(seeds[:, 1], h)

        # Light smoothing each step
        elev = smooth_elevation(elev, iterations=1)

    elev -= elev.min()
    elev /= max(elev.max(), 1e-6)
    hardness -= hardness.min()
    hardness /= max(hardness.max(), 1e-6)
    hardness = 0.5 + 0.5 * hardness
    return elev.astype(np.float32), hardness.astype(np.float32)


def build_slope_elevation(config: SimulationConfig) -> np.ndarray:
    width, height = config.width, config.height
    x = np.linspace(0.0, 1.0, width)
    gradient = np.tile(x, (height, 1))
    noise = 0.1 * fbm_value_noise(width, height, base_scale=64, octaves=3, persistence=0.55, lacunarity=2.0, ridge=False)
    elev = gradient + noise
    elev -= elev.min()
    elev /= max(elev.max(), 1e-6)
    elev = (elev - 0.5) * config.vertical_exaggeration + 0.5
    elev = np.clip(elev, 0.0, 1.0)
    return elev.astype(np.float32)


def build_initial_elevation(config: SimulationConfig, terrain: str):
    """
    Synthetic mountainous heightfield: blended FBM and ridged noise with vertical exaggeration.
    """
    width, height = config.width, config.height
    # Emphasize large features: start with coarse scale, fewer octaves for ridged
    if terrain == "slope":
        return build_slope_elevation(config), None
    if terrain == "tectonic":
        elev, hard = tectonic_simulate(config)
        elev -= elev.min()
        elev /= max(elev.max(), 1e-6)
        elev = (elev - 0.5) * config.vertical_exaggeration + 0.5
        if config.terrain_smooth_steps > 0:
            elev = smooth_elevation(elev, iterations=config.terrain_smooth_steps)
        return elev.astype(np.float32), hard.astype(np.float32)

    scale_factor = max(width, height) / 256.0
    base_scale = max(48, int(110 * scale_factor))
    ridge_scale = max(36, int(80 * scale_factor))
    base = fbm_value_noise(width, height, base_scale=base_scale, octaves=6, persistence=0.55, lacunarity=2.0, ridge=False)
    ridged = fbm_value_noise(width, height, base_scale=ridge_scale, octaves=5, persistence=0.6, lacunarity=2.0, ridge=True)
    detail = 0.12 * fbm_value_noise(width, height, base_scale=max(24, int(40 * scale_factor)), octaves=3, persistence=0.5, lacunarity=2.2, ridge=False)
    elev = 0.55 * base + 0.35 * ridged + detail
    elev -= elev.min()
    elev /= max(elev.max(), 1e-6)
    # Apply base tilts to create a gentle slope toward an outlet
    if config.base_tilt_x != 0.0 or config.base_tilt_y != 0.0:
        gx = np.linspace(0.0, 1.0, width) * config.base_tilt_x
        gy = np.linspace(0.0, 1.0, height) * config.base_tilt_y
        tilt = gx[np.newaxis, :] + gy[:, np.newaxis]
        elev += tilt
        elev -= elev.min()
        elev /= max(elev.max(), 1e-6)
    elev = (elev - 0.5) * config.vertical_exaggeration + 0.5
    if config.terrain_smooth_steps > 0:
        elev = smooth_elevation(elev, iterations=config.terrain_smooth_steps)
    return elev.astype(np.float32), None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hydraulic erosion simulator (VisPy).")
    parser.add_argument("--preset", choices=["default", "arid", "humid", "flash", "river", "classic"], default="default")
    parser.add_argument("--size", type=int, default=256, help="Grid width/height (square).")
    parser.add_argument("--terrain", choices=["mountain", "slope", "tectonic"], default="mountain", help="Terrain generator preset.")
    parser.add_argument("--headless", action="store_true", help="Run simulation headless and save before/after snapshots.")
    parser.add_argument("--target-ticks", type=int, default=1000, help="Total ticks to run in headless mode.")
    parser.add_argument("--rain-on", type=int, default=50, help="Ticks with rain on in headless cycles.")
    parser.add_argument("--rain-off", type=int, default=200, help="Ticks with rain off in headless cycles.")
    parser.add_argument("--rain-on-min", type=int, help="Min ticks for rain-on interval (randomized).")
    parser.add_argument("--rain-on-max", type=int, help="Max ticks for rain-on interval (randomized).")
    parser.add_argument("--rain-off-min", type=int, help="Min ticks for rain-off interval (randomized).")
    parser.add_argument("--rain-off-max", type=int, help="Max ticks for rain-off interval (randomized).")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save snapshots when headless.")
    parser.add_argument("--view-final", action="store_true", help="After headless run, open viewer on final state.")
    parser.add_argument("--view-3d", action="store_true", help="Use 3D view (surface plot) in interactive mode.")
    parser.add_argument("--tectonic-only-steps", type=int, default=0, help="Run tectonic simulation only for this many steps, then start erosion viewer.")
    parser.add_argument("--live-tectonic-steps", type=int, default=0, help="Run tectonic steps in the viewer before erosion.")
    parser.add_argument("--hardness-scale", type=float, help="Override hardness scale (higher = harder terrain).")
    return parser.parse_args()


def select_config(preset: str, size: int) -> SimulationConfig:
    if preset == "arid":
        cfg = config_module.SimulationConfig.preset_arid()
    elif preset == "humid":
        cfg = config_module.SimulationConfig.preset_humid()
    elif preset == "flash":
        cfg = config_module.SimulationConfig.preset_flash_flood()
    elif preset == "river":
        cfg = config_module.SimulationConfig.preset_river()
    elif preset == "classic":
        cfg = config_module.SimulationConfig.preset_classic()
    else:
        cfg = SimulationConfig()
    cfg.width = size
    cfg.height = size
    return cfg


def main() -> None:
    args = parse_args()
    config = select_config(args.preset, args.size)
    if args.hardness_scale is not None:
        config.hardness_scale = args.hardness_scale
    live_tectonics = args.live_tectonic_steps > 0
    # Allow overriding tectonic steps for interactive run
    if args.tectonic_only_steps > 0:
        config.tectonic_steps = args.tectonic_only_steps
    if live_tectonics:
        # Start with tectonic base (0 steps) and run live
        saved_steps = config.tectonic_steps
        config.tectonic_steps = 0
        initial_elev, hardness = build_initial_elevation(config, args.terrain)
        config.tectonic_steps = saved_steps
    else:
        initial_elev, hardness = build_initial_elevation(config, args.terrain)
    state = initialize_state(config, initial_elev, hardness=hardness)
    controls = ControlState()

    if args.headless:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Save pre-erosion (tectonic) snapshot
        save_snapshot(state, config, output_dir / "pretectonic.png", output_dir / "pretectonic_state.npz")
        save_snapshot(state, config, output_dir / "initial.png", output_dir / "initial_state.npz")

        total_ticks = 0
        rain_on = True
        rng = np.random.default_rng()
        on_min = args.rain_on_min if args.rain_on_min is not None else args.rain_on
        on_max = args.rain_on_max if args.rain_on_max is not None else args.rain_on
        off_min = args.rain_off_min if args.rain_off_min is not None else args.rain_off
        off_max = args.rain_off_max if args.rain_off_max is not None else args.rain_off
        def next_interval(on: bool) -> int:
            if on:
                return int(rng.integers(on_min, on_max + 1))
            return int(rng.integers(off_min, off_max + 1))
        cycle_len = next_interval(True)
        report_interval = max(1, args.target_ticks // 20)  # ~5% steps
        next_report = report_interval

        while total_ticks < args.target_ticks:
            run_count = min(cycle_len, args.target_ticks - total_ticks)
            if run_count <= 0:
                rain_on = not rain_on
                cycle_len = next_interval(rain_on)
                continue
            scheduler.run_steps(state, config, count=run_count, rain_enabled=rain_on)
            total_ticks += run_count
            rain_on = not rain_on
            cycle_len = next_interval(rain_on)

            while total_ticks >= next_report:
                pct = 100.0 * total_ticks / args.target_ticks
                print(f"[headless] progress: {total_ticks}/{args.target_ticks} ticks ({pct:.1f}%)")
                next_report += report_interval

        save_snapshot(state, config, output_dir / "final.png", output_dir / "final_state.npz")
        if args.view_final:
            vis = VispyApp(state, config, controls)

            def on_timer(event):
                vis.canvas.update_from_state(state)

            timer = app.Timer(interval=0.0, connect=on_timer, start=True)
            vis.start()
            timer.stop()
    else:
        vis = VispyApp3D(state, config) if args.view_3d else VispyApp(state, config, controls)

        tectonic_remaining = args.live_tectonic_steps

        def on_timer(event):
            nonlocal tectonic_remaining
            if tectonic_remaining > 0:
                # Run one tectonic step and update state in-place
                config.tectonic_steps = 1
                elev, hard = tectonic_simulate(config)
                state.elevation[...] = elev
                state.hardness[...] = hard if hard is not None else state.hardness
                tectonic_remaining -= 1
            else:
                if not controls.paused:
                    scheduler.run_steps(
                        state,
                        config,
                        count=controls.ticks_per_frame,
                        rain_enabled=controls.rain_enabled,
                    )
            vis.canvas.update_from_state(state)

        timer = app.Timer(interval=0.0, connect=on_timer, start=True)
        vis.start()
        timer.stop()


if __name__ == "__main__":
    main()
