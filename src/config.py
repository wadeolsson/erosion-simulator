"""
Simulation and rendering configuration presets for the erosion simulator.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


NeighborMode = Literal["4", "8"]


@dataclass
class SimulationConfig:
    width: int = 256
    height: int = 256
    neighbor_mode: NeighborMode = "8"

    # Rain and water
    rain_rate: float = 0.0003
    rain_jitter: float = 0.1  # random variation in rain to break symmetry
    min_water_depth: float = 1e-5
    flow_factor: float = 0.8
    max_outflow_fraction: float = 0.75  # fraction of cell water allowed to move per step
    allow_boundary_outflow: bool = True
    boundary_height: float = -1.0  # virtual height outside the map (acts as sink)
    outlet_fraction: float = 0.03  # fraction of bottom rows that act as outlet/base
    outlet_height: float = -0.2

    # Erosion/transport
    sediment_capacity_constant: float = 0.35
    max_erode_step: float = 0.0015
    hardness_scale: float = 4.0
    deposition_bias: float = 0.05  # positive values favor deposition
    erosion_time_scale: float = 0.2
    settle_velocity_threshold: float = 0.015  # below this, suspend sediment settles
    max_settle_fraction: float = 0.15
    fan_velocity_threshold: float = 0.005
    fan_sediment_fraction: float = 0.0
    flat_bleed_rate: float = 0.0
    flat_bleed_slope_threshold: float = 1e-4

    # Stream power / river carving
    stream_power_mode: bool = False
    stream_power_k: float = 0.5
    stream_power_m: float = 0.45
    channel_water_threshold: float = 0.01  # below this, erosion is damped
    deposit_discharge_threshold: float = 0.0  # below this, skip deposition
    carving_mode: bool = False  # enables directional flow with CFL and stream-power incision
    manning_n: float = 0.05
    cfl_factor: float = 0.5  # CFL safety factor (cells per tick)
    base_tilt_x: float = 0.0
    base_tilt_y: float = 0.0

    # Evaporation
    evaporation_rate: float = 0.001  # multiplicative per-step decay
    evaporation_constant: float = 0.0  # linear loss per step

    # Terrain shaping
    vertical_exaggeration: float = 1.8
    terrain_smooth_steps: int = 0
    tectonic_plate_count: int = 6
    tectonic_uplift: float = 0.2
    fault_count: int = 8
    fault_displacement: float = 0.1
    tectonic_velocity_min: float = 0.02
    tectonic_velocity_max: float = 0.1
    tectonic_density_min: float = 0.8
    tectonic_density_max: float = 1.4
    tectonic_iterations: int = 100
    convection_count: int = 8
    convection_radius: float = 0.3  # fraction of map diagonal
    tectonic_steps: int = 50
    tectonic_dt: float = 1.0
    tectonic_growth: float = 0.02
    tectonic_uplift_scale: float = 0.4
    tectonic_trench_scale: float = 0.2
    tectonic_heat_scale: float = 0.5

    # Thermal (optional)
    thermal_rate: float = 0.0
    angle_of_repose: float = 0.7  # slope threshold (tan(theta))

    # Visualization
    max_visible_water: float = 0.02
    max_visible_sediment: float = 0.02

    # Stability
    clamp_non_negative: bool = True

    @staticmethod
    def preset_arid() -> "SimulationConfig":
        return SimulationConfig(
            rain_rate=0.00008,
            evaporation_rate=0.0015,
            sediment_capacity_constant=0.35,
            max_erode_step=0.005,
            deposition_bias=0.08,
            max_outflow_fraction=0.8,
        )

    @staticmethod
    def preset_humid() -> "SimulationConfig":
        return SimulationConfig(
            rain_rate=0.0005,
            evaporation_rate=0.0006,
            sediment_capacity_constant=0.5,
            max_erode_step=0.008,
            deposition_bias=0.02,
            max_outflow_fraction=0.85,
        )

    @staticmethod
    def preset_flash_flood() -> "SimulationConfig":
        return SimulationConfig(
            rain_rate=0.0015,
            evaporation_rate=0.0005,
            sediment_capacity_constant=0.65,
            max_erode_step=0.012,
            deposition_bias=0.0,
            flow_factor=1.0,
            max_outflow_fraction=0.9,
        )

    @staticmethod
    def preset_river() -> "SimulationConfig":
        """
        Tuned to encourage long rivers: strong outflow, low evap, modest rain, gentle erosion per step.
        """
        return SimulationConfig(
            rain_rate=0.0004,
            evaporation_rate=0.0003,
            sediment_capacity_constant=0.45,
            max_erode_step=0.002,
            deposition_bias=0.05,
            flow_factor=0.9,
            max_outflow_fraction=0.9,
            terrain_smooth_steps=1,
            vertical_exaggeration=1.4,
            stream_power_mode=True,
            stream_power_k=1.2,
            stream_power_m=0.6,
            channel_water_threshold=0.0005,
            erosion_time_scale=0.4,
            carving_mode=False,
            manning_n=0.045,
            cfl_factor=0.5,
            base_tilt_x=0.01,
            base_tilt_y=0.0,
        )

    @staticmethod
    def preset_classic() -> "SimulationConfig":
        """
        Tuned to match earlier reference look: smoother terrain, modest erosion, minimal pooling.
        """
        return SimulationConfig(
            rain_rate=0.0004,
            evaporation_rate=0.0008,
            sediment_capacity_constant=0.35,
            max_erode_step=0.002,
            deposition_bias=0.05,
            erosion_time_scale=0.2,
            hardness_scale=1.0,
            stream_power_mode=True,
            stream_power_k=0.45,
            stream_power_m=0.45,
            channel_water_threshold=0.003,
            fan_sediment_fraction=0.0,
            flat_bleed_rate=0.0,
            outlet_fraction=0.02,
            outlet_height=-0.1,
            terrain_smooth_steps=1,
            vertical_exaggeration=1.5,
        )
