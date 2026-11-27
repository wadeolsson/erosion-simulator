"""
Simulation state container and factory helpers.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.config import SimulationConfig
from src.grid import create_field, create_flow_field, neighbor_offsets


@dataclass
class SimulationState:
    width: int
    height: int
    neighbors: Sequence[tuple[int, int]]

    elevation: np.ndarray
    water: np.ndarray
    sediment: np.ndarray
    hardness: np.ndarray
    total_height: np.ndarray
    velocity: np.ndarray
    sediment_capacity: np.ndarray
    flow_out: np.ndarray  # (H, W, N)
    sink_out: np.ndarray  # water leaving domain

    water_next: np.ndarray
    sediment_next: np.ndarray

    def swap_buffers(self) -> None:
        self.water, self.water_next = self.water_next, self.water
        self.sediment, self.sediment_next = self.sediment_next, self.sediment


def initialize_state(
    config: SimulationConfig,
    initial_elevation: np.ndarray | None = None,
    hardness: np.ndarray | None = None,
) -> SimulationState:
    width, height = config.width, config.height
    neighbors = neighbor_offsets(config.neighbor_mode)

    elevation = initial_elevation if initial_elevation is not None else create_field(width, height, 0.0)
    water = create_field(width, height, 0.0)
    sediment = create_field(width, height, 0.0)
    if hardness is None:
        hardness = create_field(width, height, 1.0)

    total_height = create_field(width, height, 0.0)
    velocity = create_field(width, height, 0.0)
    sediment_capacity = create_field(width, height, 0.0)
    flow_out = create_flow_field(width, height, neighbors)
    sink_out = create_field(width, height, 0.0)

    water_next = create_field(width, height, 0.0)
    sediment_next = create_field(width, height, 0.0)

    return SimulationState(
        width=width,
        height=height,
        neighbors=neighbors,
        elevation=elevation,
        water=water,
        sediment=sediment,
        hardness=hardness,
        total_height=total_height,
        velocity=velocity,
        sediment_capacity=sediment_capacity,
        flow_out=flow_out,
        sink_out=sink_out,
        water_next=water_next,
        sediment_next=sediment_next,
    )
