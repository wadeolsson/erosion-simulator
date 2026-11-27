"""
Numba-accelerated versions of core simulation steps (flattened arrays).
"""
from __future__ import annotations

import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True)
def compute_flow_flat(
    total_height: np.ndarray,
    water: np.ndarray,
    neighbors: np.ndarray,
    flow_out: np.ndarray,
    sink_out: np.ndarray,
    min_depth: float,
    flow_factor: float,
    max_outflow_frac: float,
    boundary_height: float,
    allow_boundary: bool,
    width: int,
    height: int,
) -> None:
    n_count = neighbors.shape[0]
    flow_out[:] = 0.0
    sink_out[:] = 0.0
    size = width * height
    for idx in prange(size):
        depth = water[idx]
        if depth <= min_depth:
            continue
        th = total_height[idx]
        y = idx // width
        x = idx - y * width
        dh_sum = 0.0
        sink_dh_sum = 0.0
        positive_idx = np.zeros(n_count, dtype=np.int64)
        positive_dh = np.zeros(n_count, dtype=np.float32)
        pos_len = 0
        for ni in range(n_count):
            dx = neighbors[ni, 0]
            dy = neighbors[ni, 1]
            nx = x + dx
            ny = y + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                if allow_boundary:
                    dh = th - boundary_height
                    if dh > 0.0:
                        dh_sum += dh
                        sink_dh_sum += dh
                continue
            n_idx = ny * width + nx
            dh = th - total_height[n_idx]
            if dx != 0 and dy != 0:
                dh *= 0.70710678
            if dh > 0.0:
                dh_sum += dh
                positive_idx[pos_len] = ni
                positive_dh[pos_len] = dh
                pos_len += 1
        if dh_sum <= 0.0:
            continue
        out_total = 0.0
        for pi in range(pos_len):
            ni = positive_idx[pi]
            dh = positive_dh[pi]
            share = flow_factor * (dh / dh_sum) * depth
            flow_out[idx * n_count + ni] = share
            out_total += share
        sink_share = 0.0
        if sink_dh_sum > 0.0:
            sink_share = flow_factor * (sink_dh_sum / dh_sum) * depth
            out_total += sink_share
        allowed = depth * max_outflow_frac
        if out_total > allowed:
            scale = allowed / out_total
            for ni in range(n_count):
                flow_out[idx * n_count + ni] *= scale
            sink_share *= scale
            out_total = allowed
        if sink_share > 0.0:
            sink_out[idx] = sink_share


@njit(fastmath=True)
def transport_flat(
    flow_out: np.ndarray,
    sink_out: np.ndarray,
    water: np.ndarray,
    sediment: np.ndarray,
    water_next: np.ndarray,
    sediment_next: np.ndarray,
    neighbors: np.ndarray,
    min_water_depth: float,
    width: int,
    height: int,
) -> None:
    n_count = neighbors.shape[0]
    size = width * height
    water_next[:] = 0.0
    sediment_next[:] = 0.0

    for idx in range(size):
        water_here = water[idx]
        sed_here = sediment[idx]
        # sum outflow
        base = idx * n_count
        water_out = 0.0
        for ni in range(n_count):
            water_out += flow_out[base + ni]
        water_out += sink_out[idx]
        water_residual = water_here - water_out
        if water_residual < 0.0:
            water_residual = 0.0
        sediment_out = 0.0
        if water_here > min_water_depth:
            sediment_out = sed_here * (water_out / water_here)
        sediment_residual = sed_here - sediment_out
        # residuals stay
        water_next[idx] += water_residual
        sediment_next[idx] += sediment_residual
        # distribute outflow
        for ni in range(n_count):
            amount = flow_out[base + ni]
            if amount <= 0.0:
                continue
            dx = neighbors[ni, 0]
            dy = neighbors[ni, 1]
            y = idx // width
            x = idx - y * width
            nx = x + dx
            ny = y + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height:
                continue
            n_idx = ny * width + nx
            water_next[n_idx] += amount
            if water_out > min_water_depth:
                sediment_next[n_idx] += (amount / water_out) * sediment_out


@njit(parallel=True, fastmath=True)
def compute_capacity_flat(
    discharge: np.ndarray,
    hardness: np.ndarray,
    out_capacity: np.ndarray,
    cap_constant: float,
    hardness_scale: float,
) -> None:
    size = discharge.shape[0]
    for i in prange(size):
        inv_hard = 1.0 / max(hardness[i] * hardness_scale, 1e-6)
        out_capacity[i] = cap_constant * discharge[i] * inv_hard


@njit(parallel=True, fastmath=True)
def compute_capacity_stream_power_flat(
    slope: np.ndarray,
    discharge: np.ndarray,
    out_capacity: np.ndarray,
    k: float,
    m_exp: float,
    channel_thresh: float,
) -> None:
    size = discharge.shape[0]
    for i in prange(size):
        q = discharge[i]
        if q < channel_thresh:
            out_capacity[i] = 0.0
            continue
        sp = k * ((q * slope[i]) ** m_exp)
        out_capacity[i] = sp


@njit(parallel=True, fastmath=True)
def flat_bleed_water(
    water: np.ndarray,
    slope: np.ndarray,
    out_water: np.ndarray,
    bleed_rate: float,
    slope_thresh: float,
    width: int,
    height: int,
) -> None:
    # Simple 4-neighbor bleed from flat cells to neighbors
    out_water[:] = water
    for y in prange(height):
        for x in range(width):
            idx = y * width + x
            if slope[idx] > slope_thresh:
                continue
            w_here = water[idx]
            if w_here <= 0.0:
                continue
            bleed = w_here * bleed_rate
            out_water[idx] -= bleed
            share = bleed * 0.25
            if x > 0:
                out_water[idx - 1] += share
            if x < width - 1:
                out_water[idx + 1] += share
            if y > 0:
                out_water[idx - width] += share
            if y < height - 1:
                out_water[idx + width] += share


@njit(parallel=True, fastmath=True)
def erode_deposit_flat(
    sediment_capacity: np.ndarray,
    sediment: np.ndarray,
    elevation: np.ndarray,
    max_erode_step: float,
    deposition_bias: float,
    discharge: np.ndarray,
    deposit_discharge_threshold: float,
    erosion_dt: float,
) -> None:
    size = sediment_capacity.shape[0]
    for i in prange(size):
        cap = sediment_capacity[i]
        sed = sediment[i]
        elev = elevation[i]
        q = discharge[i]
        deficit = cap - sed
        erode = 0.0
        deposit = 0.0
        if deficit > 0.0:
            erode = deficit * erosion_dt
            if erode > max_erode_step:
                erode = max_erode_step
            if erode > elev:
                erode = elev
        elif deficit < 0.0 and q >= deposit_discharge_threshold:
            deposit = -deficit * erosion_dt
            if deposition_bias != 0.0:
                deposit *= 1.0 + deposition_bias
        sediment[i] = sed + erode - deposit
        elevation[i] = elev - erode + deposit


@njit(parallel=True, fastmath=True)
def settle_sediment_flat(
    sediment: np.ndarray,
    elevation: np.ndarray,
    velocity: np.ndarray,
    v_thresh: float,
    max_frac: float,
) -> None:
    size = sediment.shape[0]
    for i in prange(size):
        v = velocity[i]
        if v >= v_thresh:
            continue
        frac = (v_thresh - v) / max(v_thresh, 1e-6)
        if frac > max_frac:
            frac = max_frac
        deposit = sediment[i] * frac
        sediment[i] -= deposit
        elevation[i] = elevation[i] + deposit


@njit(parallel=True, fastmath=True)
def fan_deposit_flat(
    sediment: np.ndarray,
    elevation: np.ndarray,
    velocity: np.ndarray,
    out_sed: np.ndarray,
    width: int,
    height: int,
    v_thresh: float,
    fan_frac: float,
) -> None:
    out_sed[:] = sediment
    size = sediment.shape[0]
    for idx in prange(size):
        v = velocity[idx]
        if v >= v_thresh:
            continue
        sed_here = sediment[idx]
        if sed_here <= 0.0:
            continue
        x = idx % width
        y = idx // width
        base_elev = elevation[idx]
        # Find downhill neighbors
        neighbors = []
        if x > 0 and elevation[idx - 1] < base_elev:
            neighbors.append(idx - 1)
        if x < width - 1 and elevation[idx + 1] < base_elev:
            neighbors.append(idx + 1)
        if y > 0 and elevation[idx - width] < base_elev:
            neighbors.append(idx - width)
        if y < height - 1 and elevation[idx + width] < base_elev:
            neighbors.append(idx + width)
        if not neighbors:
            continue
        deposit = sed_here * fan_frac
        out_sed[idx] -= deposit
        share = deposit / len(neighbors)
        for nidx in neighbors:
            out_sed[nidx] += share


@njit(parallel=True, fastmath=True)
def evaporate_flat(water: np.ndarray, evap_rate: float, evap_const: float) -> None:
    size = water.shape[0]
    for i in prange(size):
        w = water[i]
        w = w * (1.0 - evap_rate)
        if evap_const > 0.0:
            w -= evap_const
        if w < 0.0:
            w = 0.0
        water[i] = w
