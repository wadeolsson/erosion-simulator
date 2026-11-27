"""
CPU reference implementations for hydraulic erosion steps.
"""
from __future__ import annotations

import numpy as np

from src.config import SimulationConfig
from src.simulation.state import SimulationState


def apply_rain(state: SimulationState, config: SimulationConfig, rain_mask: np.ndarray | None = None) -> None:
    # Small spatial jitter helps break perfect symmetry
    jitter = getattr(apply_rain, "_rng", None)
    if jitter is None:
        jitter = np.random.default_rng()
        apply_rain._rng = jitter  # type: ignore[attr-defined]
    noise = 1.0 + config.rain_jitter * (jitter.random(state.water.shape, dtype=state.water.dtype) - 0.5)
    if rain_mask is None:
        state.water += config.rain_rate * noise
    else:
        state.water += config.rain_rate * rain_mask * noise


def compute_total_height(state: SimulationState, config: SimulationConfig) -> None:
    total = state.elevation + state.water
    # Apply outlet strip at bottom rows to encourage drainage
    outlet_rows = int(max(1, state.height * config.outlet_fraction)) if config.outlet_fraction > 0 else 0
    if outlet_rows > 0:
        total[-outlet_rows:, :] = config.outlet_height
    state.total_height[...] = total


def compute_flow(state: SimulationState, config: SimulationConfig) -> None:
    """
    Distribute water to neighbors proportionally to downhill height differences.
    Stores per-neighbor outflow in state.flow_out (volume per step).
    """
    flow = state.flow_out
    flow.fill(0.0)
    sink_out = state.sink_out
    sink_out.fill(0.0)

    total = state.total_height
    water = state.water
    h, w = state.height, state.width
    min_depth = config.min_water_depth
    factor = config.flow_factor
    max_frac = config.max_outflow_fraction
    boundary_height = config.boundary_height if config.allow_boundary_outflow else None
    neighbors = state.neighbors

    for y in range(h):
        for x in range(w):
            depth = water[y, x]
            if depth <= min_depth:
                continue

            th = total[y, x]
            dh_sum = 0.0
            sink_dh_sum = 0.0
            positive = []
            for i, (dx, dy) in enumerate(neighbors):
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    if boundary_height is not None:
                        dh = th - boundary_height
                        if dh > 0.0:
                            dh_sum += dh
                            sink_dh_sum += dh
                    continue
                dh = th - total[ny, nx]
                if dx != 0 and dy != 0:
                    dh *= 0.70710678  # diagonal distance scaling
                if dh > 0.0:
                    dh_sum += dh
                    positive.append((i, dh, nx, ny))

            if dh_sum <= 0.0:
                continue

            out_total = 0.0
            for i, dh, _nx, _ny in positive:
                share = factor * (dh / dh_sum) * depth
                flow[y, x, i] = share
                out_total += share

            sink_share = 0.0
            if sink_dh_sum > 0.0:
                sink_share = factor * (sink_dh_sum / dh_sum) * depth
                out_total += sink_share

            # Ensure we never move more water than allowed
            allowed = depth * max_frac
            if out_total > allowed:
                scale = allowed / out_total
                flow[y, x, :] *= scale
                sink_share *= scale
                out_total = allowed

            if sink_share > 0.0:
                sink_out[y, x] = sink_share


def compute_velocity(state: SimulationState, config: SimulationConfig) -> None:
    flow_sum = np.sum(state.flow_out, axis=2) + state.sink_out
    np.divide(flow_sum, np.maximum(state.water, config.min_water_depth), out=state.velocity)


def compute_sediment_capacity(state: SimulationState, config: SimulationConfig) -> None:
    inv_hardness = 1.0 / np.maximum(state.hardness * config.hardness_scale, 1e-6)
    capacity = config.sediment_capacity_constant * state.velocity * state.water * inv_hardness
    np.copyto(state.sediment_capacity, capacity)


def erode_and_deposit(state: SimulationState, config: SimulationConfig) -> None:
    cap = state.sediment_capacity
    sed = state.sediment
    elev = state.elevation

    deficit = cap - sed

    # Erode where below capacity
    erode_mask = deficit > 0
    erode_amount = np.minimum(deficit, config.max_erode_step)
    erode_amount = np.minimum(erode_amount, elev)
    erode_amount = np.where(erode_mask, erode_amount, 0.0)

    # Deposit where above capacity
    deposit_mask = deficit < 0
    deposit_amount = np.where(deposit_mask, -deficit, 0.0)
    if config.deposition_bias != 0.0:
        deposit_amount = deposit_amount * (1.0 + config.deposition_bias)

    sed += erode_amount
    sed -= deposit_amount
    elev -= erode_amount
    elev += deposit_amount


def transport(state: SimulationState, config: SimulationConfig) -> None:
    """
    Moves water and sediment along flow_out. Uses double buffers for order-independence.
    """
    h, w = state.height, state.width
    n = len(state.neighbors)
    flow = state.flow_out
    sink_out = state.sink_out
    water = state.water
    sediment = state.sediment

    water_next = state.water_next
    sediment_next = state.sediment_next

    water_next.fill(0.0)
    sediment_next.fill(0.0)

    # Map neighbor index to opposite for inflow lookup
    opposite = {0: 1, 1: 0, 2: 3, 3: 2, 4: 7, 5: 6, 6: 5, 7: 4}

    for y in range(h):
        for x in range(w):
            outflow = flow[y, x]
            water_out = np.sum(outflow) + sink_out[y, x]
            water_here = water[y, x]
            water_residual = max(water_here - water_out, 0.0)

            # Fraction of sediment that leaves with water
            sed_here = sediment[y, x]
            sediment_out = sed_here * (water_out / water_here) if water_here > config.min_water_depth else 0.0
            sediment_residual = sed_here - sediment_out

            # Add residuals to same cell
            water_next[y, x] += water_residual
            sediment_next[y, x] += sediment_residual

            # Distribute outflow to neighbors
            for i in range(n):
                amount = outflow[i]
                if amount <= 0.0:
                    continue
                dx, dy = state.neighbors[i]
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                water_next[ny, nx] += amount
                sed_share = (amount / water_out) * sediment_out if water_out > config.min_water_depth else 0.0
                sediment_next[ny, nx] += sed_share

    # Swap buffers into primary arrays
    state.swap_buffers()


def evaporate(state: SimulationState, config: SimulationConfig) -> None:
    state.water *= (1.0 - config.evaporation_rate)
    if config.evaporation_constant > 0.0:
        state.water -= config.evaporation_constant
    if config.clamp_non_negative:
        np.maximum(state.water, 0.0, out=state.water)


def thermal_relaxation(state: SimulationState, config: SimulationConfig) -> None:
    """
    Simple thermal erosion: if local slope exceeds angle_of_repose, diffuse material to neighbors.
    """
    if config.thermal_rate <= 0.0:
        return

    h, w = state.height, state.width
    elev = state.elevation
    diffused = np.zeros_like(elev)
    neighbors = state.neighbors

    for y in range(h):
        for x in range(w):
            base = elev[y, x]
            for dx, dy in neighbors:
                nx, ny = x + dx, y + dy
                if nx < 0 or nx >= w or ny < 0 or ny >= h:
                    continue
                slope = (base - elev[ny, nx])
                if slope > config.angle_of_repose:
                    move = config.thermal_rate * (slope - config.angle_of_repose)
                    move = min(move, base)
                    diffused[y, x] -= move
                    diffused[ny, nx] += move

    elev += diffused


def clamp_non_negative(state: SimulationState) -> None:
    np.maximum(state.water, 0.0, out=state.water)
    np.maximum(state.sediment, 0.0, out=state.sediment)
    np.maximum(state.elevation, 0.0, out=state.elevation)


def carving_step(state: SimulationState, config: SimulationConfig, rain_mask=None, rain_enabled: bool = True) -> None:
    """
    Directional (D8) flow with Manning-based velocity, CFL timestep, and stream-power incision.
    """
    # Rain with jitter
    if rain_enabled:
        apply_rain(state, config, rain_mask=rain_mask)

    elev = state.elevation
    water = state.water
    sed = state.sediment
    hardness = state.hardness

    # total height
    total = elev + water

    # pad with boundary height to allow outflow
    bh = config.boundary_height if config.allow_boundary_outflow else total.max()
    padded = np.pad(total, 1, mode="constant", constant_values=bh)
    center = padded[1:-1, 1:-1]
    neighbors = [
        padded[:-2, 1:-1],   # up
        padded[2:, 1:-1],    # down
        padded[1:-1, :-2],   # left
        padded[1:-1, 2:],    # right
        padded[:-2, :-2],    # up-left
        padded[:-2, 2:],     # up-right
        padded[2:, :-2],     # down-left
        padded[2:, 2:],      # down-right
    ]
    diag_scale = 0.70710678
    slopes = np.stack(
        [
            center - neighbors[0],
            center - neighbors[1],
            center - neighbors[2],
            center - neighbors[3],
            diag_scale * (center - neighbors[4]),
            diag_scale * (center - neighbors[5]),
            diag_scale * (center - neighbors[6]),
            diag_scale * (center - neighbors[7]),
        ],
        axis=0,
    )
    max_dh = slopes.max(axis=0)
    dir_idx = slopes.argmax(axis=0)

    # Manning velocity based on slope and depth
    slope_clamped = np.maximum(max_dh, 0.0)
    vel = (np.power(np.maximum(water, config.min_water_depth), 2.0 / 3.0) / config.manning_n) * np.sqrt(
        slope_clamped + 1e-8
    )
    max_vel = np.max(vel)
    dt = config.cfl_factor / max(max_vel, 1e-6)

    discharge = vel * water
    move = np.minimum(discharge * dt, water * config.max_outflow_fraction)
    residual = water - move

    water_next = np.zeros_like(water)
    sed_next = np.zeros_like(sed)

    # distribute move to chosen neighbor
    for i, (dx, dy) in enumerate([(0, -1), (0, 1), (-1, 0), (1, 0), (-1, -1), (1, -1), (-1, 1), (1, 1)]):
        mask = dir_idx == i
        moved = move * mask
        if dx != 0:
            shifted = np.roll(moved, dx, axis=1)
        else:
            shifted = moved
        if dy != 0:
            shifted = np.roll(shifted, dy, axis=0)
        # Remove wraparound contributions at boundaries
        if dx == 1:
            shifted[:, 0] = 0
        elif dx == -1:
            shifted[:, -1] = 0
        if dy == 1:
            shifted[0, :] = 0
        elif dy == -1:
            shifted[-1, :] = 0
        water_next += shifted
        # sediment moves with water proportionally
        sed_shift = np.zeros_like(shifted)
        nonzero = moved > config.min_water_depth
        sed_shift[nonzero] = (sed[nonzero] * (moved[nonzero] / np.maximum(water[nonzero], config.min_water_depth)))
        sed_shift = np.roll(sed_shift, dx, axis=1) if dx != 0 else sed_shift
        sed_shift = np.roll(sed_shift, dy, axis=0) if dy != 0 else sed_shift
        if dx == 1:
            sed_shift[:, 0] = 0
        elif dx == -1:
            sed_shift[:, -1] = 0
        if dy == 1:
            sed_shift[0, :] = 0
        elif dy == -1:
            sed_shift[-1, :] = 0
        sed_next += sed_shift

    water = water_next + residual
    sed = sed_next + sed * (residual / np.maximum(water + 1e-12, config.min_water_depth))

    state.water[...] = water
    state.sediment[...] = sed

    # Stream power incision
    stream_power = config.stream_power_k * np.power(discharge * slope_clamped, config.stream_power_m)
    stream_power[water < config.channel_water_threshold] = 0.0
    erode = np.minimum(stream_power * dt / np.maximum(hardness, 1e-3), config.max_erode_step)
    erode = np.minimum(erode, state.elevation)
    state.elevation -= erode
    state.sediment += erode

    # Simple deposition if over capacity (use stream_power as capacity proxy)
    cap = stream_power
    excess = np.maximum(state.sediment - cap, 0.0)
    state.sediment -= excess
    state.elevation += excess * (1.0 + config.deposition_bias)

    evaporate(state, config)
    thermal_relaxation(state, config)
    clamp_non_negative(state)
