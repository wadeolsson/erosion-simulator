"""
Interactive controls for the simulator.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulation.state import SimulationState


@dataclass
class ControlState:
    paused: bool = False
    rain_enabled: bool = True
    show_water: bool = True
    show_sediment: bool = True
    show_heatmap: bool = True
    use_grayscale: bool = False
    show_slope_shading: bool = True
    ticks_per_frame: int = 1
    brush_radius: int = 3
    brush_strength: float = 0.02  # water depth added per stamp

    def toggle_pause(self) -> None:
        self.paused = not self.paused

    def toggle_rain(self) -> None:
        self.rain_enabled = not self.rain_enabled

    def toggle_water(self) -> None:
        self.show_water = not self.show_water

    def toggle_sediment(self) -> None:
        self.show_sediment = not self.show_sediment

    def toggle_heatmap(self) -> None:
        self.show_heatmap = not self.show_heatmap

    def adjust_ticks(self, delta: int) -> None:
        self.ticks_per_frame = max(1, self.ticks_per_frame + delta)

    def adjust_brush_radius(self, delta: int) -> None:
        self.brush_radius = max(1, self.brush_radius + delta)

    def toggle_grayscale(self) -> None:
        self.use_grayscale = not self.use_grayscale

    def toggle_slope_shading(self) -> None:
        self.show_slope_shading = not self.show_slope_shading

    def adjust_rain_rate(self, config, factor: float) -> None:
        config.rain_rate = max(0.0, config.rain_rate * factor)

    def apply_water_brush(self, state: SimulationState, x: float, y: float) -> None:
        """
        Adds water in a circular brush at grid coordinates (x, y).
        """
        cx, cy = int(round(x)), int(round(y))
        r = self.brush_radius
        x0, x1 = max(0, cx - r), min(state.width - 1, cx + r)
        y0, y1 = max(0, cy - r), min(state.height - 1, cy + r)
        if x0 >= state.width or y0 >= state.height or x1 < 0 or y1 < 0:
            return
        ys, xs = np.ogrid[y0 : y1 + 1, x0 : x1 + 1]
        mask = (xs - cx) ** 2 + (ys - cy) ** 2 <= r * r
        state.water[y0 : y1 + 1, x0 : x1 + 1][mask] += self.brush_strength
