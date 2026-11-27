"""
Simulation scheduler to run one or more ticks of the erosion pipeline.
"""
from __future__ import annotations

import numpy as np

from src.config import SimulationConfig
from src.simulation.state import SimulationState
from src.simulation import steps
from src.simulation import jit_steps


def step(state: SimulationState, config: SimulationConfig, rain_mask=None, rain_enabled: bool = True) -> None:
    if config.carving_mode:
        steps.carving_step(state, config, rain_mask=rain_mask, rain_enabled=rain_enabled)
        return
    if rain_enabled:
        steps.apply_rain(state, config, rain_mask=rain_mask)
    steps.compute_total_height(state, config)
    # Numba-accelerated flow/transport using flattened buffers
    h, w = state.height, state.width
    n_count = len(state.neighbors)
    neighbors_arr = np.array(state.neighbors, dtype=np.int64)
    # Flatten views
    flow_flat = state.flow_out.reshape(-1)
    jit_steps.compute_flow_flat(
        state.total_height.reshape(-1),
        state.water.reshape(-1),
        neighbors_arr,
        flow_flat,
        state.sink_out.reshape(-1),
        config.min_water_depth,
        config.flow_factor,
        config.max_outflow_fraction,
        config.boundary_height,
        config.allow_boundary_outflow,
        w,
        h,
    )

    jit_steps.transport_flat(
        flow_flat,
        state.sink_out.reshape(-1),
        state.water.reshape(-1),
        state.sediment.reshape(-1),
        state.water_next.reshape(-1),
        state.sediment_next.reshape(-1),
        neighbors_arr,
        config.min_water_depth,
        w,
        h,
    )
    state.swap_buffers()
    # Bleed water on flats to reduce pooling
    if config.flat_bleed_rate > 0.0:
        dy, dx = np.gradient(state.elevation)
        slope_mag = np.sqrt(dx * dx + dy * dy).astype(np.float32).reshape(-1)
        water_flat = state.water.reshape(-1)
        bleed_buf = np.copy(water_flat)
        jit_steps.flat_bleed_water(
            water_flat,
            slope_mag,
            bleed_buf,
            bleed_rate=config.flat_bleed_rate,
            slope_thresh=config.flat_bleed_slope_threshold,
            width=w,
            height=h,
        )
        state.water[...] = bleed_buf.reshape(h, w)
    # Recompute flow/discharge on transported water for erosion
    steps.compute_total_height(state, config)
    jit_steps.compute_flow_flat(
        state.total_height.reshape(-1),
        state.water.reshape(-1),
        neighbors_arr,
        flow_flat,
        state.sink_out.reshape(-1),
        config.min_water_depth,
        config.flow_factor,
        config.max_outflow_fraction,
        config.boundary_height,
        config.allow_boundary_outflow,
        w,
        h,
    )
    discharge = (np.sum(state.flow_out, axis=2) + state.sink_out).astype(np.float32)
    np.divide(discharge, np.maximum(state.water, config.min_water_depth), out=state.velocity, where=True)

    if config.stream_power_mode:
        dy, dx = np.gradient(state.elevation)
        slope = np.sqrt(dx * dx + dy * dy).astype(np.float32)
        jit_steps.compute_capacity_stream_power_flat(
            slope.reshape(-1),
            discharge.reshape(-1),
            state.sediment_capacity.reshape(-1),
            config.stream_power_k,
            config.stream_power_m,
            config.channel_water_threshold,
        )
    else:
        jit_steps.compute_capacity_flat(
            discharge.reshape(-1),
            state.hardness.reshape(-1),
            state.sediment_capacity.reshape(-1),
            config.sediment_capacity_constant,
            config.hardness_scale,
        )
    jit_steps.erode_deposit_flat(
        state.sediment_capacity.reshape(-1),
        state.sediment.reshape(-1),
        state.elevation.reshape(-1),
        config.max_erode_step,
        config.deposition_bias,
        discharge.reshape(-1),
        config.deposit_discharge_threshold,
        config.erosion_time_scale,
    )
    jit_steps.settle_sediment_flat(
        state.sediment.reshape(-1),
        state.elevation.reshape(-1),
        state.velocity.reshape(-1),
        config.settle_velocity_threshold,
        config.max_settle_fraction,
    )
    # Fan-like deposition when velocity is low
    sed_flat = state.sediment.reshape(-1)
    if config.fan_sediment_fraction > 0.0:
        fan_buf = np.copy(sed_flat)
        jit_steps.fan_deposit_flat(
            sed_flat,
            state.elevation.reshape(-1),
            state.velocity.reshape(-1),
            fan_buf,
            w,
            h,
            config.fan_velocity_threshold,
            config.fan_sediment_fraction,
        )
        state.sediment[...] = fan_buf.reshape(h, w)

    jit_steps.evaporate_flat(state.water.reshape(-1), config.evaporation_rate, config.evaporation_constant)
    steps.thermal_relaxation(state, config)
    steps.clamp_non_negative(state)


def run_steps(state: SimulationState, config: SimulationConfig, count: int = 1, rain_mask=None, rain_enabled: bool = True) -> None:
    for _ in range(count):
        step(state, config, rain_mask=rain_mask, rain_enabled=rain_enabled)
