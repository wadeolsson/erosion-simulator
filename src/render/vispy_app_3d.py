"""
VisPy 3D renderer for height surface and water.
"""
from __future__ import annotations

import numpy as np
from vispy import app, scene

from src.config import SimulationConfig
from src.render import colormaps
from src.simulation.state import SimulationState


class ErosionCanvas3D(scene.SceneCanvas):
    def __init__(self, state: SimulationState, config: SimulationConfig, **kwargs):
        super().__init__(keys="interactive", size=(900, 700), **kwargs)
        self.unfreeze()
        self.state = state
        self.config = config

        self.view = self.central_widget.add_view()
        self.view.camera = scene.cameras.TurntableCamera(elevation=45, azimuth=45, distance=3.0)

        h, w = state.height, state.width
        x = np.linspace(0, 1, w)
        y = np.linspace(0, 1, h)
        xx, yy = np.meshgrid(x, y)
        self._terrain_lut = colormaps.terrain_lut()
        self.surface = scene.visuals.SurfacePlot(
            xx,
            yy,
            np.zeros_like(xx),
            color=(1, 1, 1, 1),
            parent=self.view.scene,
            shading="smooth",
        )
        self.water_mesh = scene.visuals.SurfacePlot(
            xx,
            yy,
            np.zeros_like(xx),
            color=(0.2, 0.5, 0.9, 0.4),
            parent=self.view.scene,
            shading="smooth",
        )
        self.freeze()

    def update_from_state(self, state: SimulationState) -> None:
        elev = state.elevation
        h_scale = 0.5  # vertical scaling
        colors = colormaps.apply_lut(elev, self._terrain_lut, vmin=elev.min(), vmax=elev.max() + 1e-6)
        self.surface.set_data(z=elev * h_scale, colors=colors)

        water_z = (elev + state.water) * h_scale
        self.water_mesh.set_data(z=water_z)
        self.update()


class VispyApp3D:
    def __init__(self, state: SimulationState, config: SimulationConfig):
        self.canvas = ErosionCanvas3D(state, config)
        self.app = app

    def start(self):
        self.canvas.show()
        self.app.run()
