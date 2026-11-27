"""
VisPy renderer scaffolding for 2D heightmap visualization.
"""
from __future__ import annotations

import numpy as np

from vispy import app, scene
from vispy.visuals.transforms import STTransform

from src.config import SimulationConfig
from src.render import colormaps
from src.simulation.state import SimulationState
from src.ui.controls import ControlState

try:
    from PyQt6 import QtWidgets, QtCore
    _qt_available = True
except Exception:
    _qt_available = False


def ensure_backend() -> str:
    """
    Tries a prioritized list of VisPy backends and returns the one that works.
    Raises RuntimeError if none are available.
    """
    preferred = ["PyQt6", "PyQt5", "PySide6", "PySide2", "glfw", "pyglet", "tkinter"]
    for backend in preferred:
        try:
            app.use_app(backend, call_reuse=True)
            return backend
        except Exception:
            continue
    raise RuntimeError("No usable VisPy backend found. Install one of PyQt6/PyQt5/PySide6/PySide2/glfw/pyglet/tkinter.")


class ErosionCanvas(scene.SceneCanvas):
    def __init__(self, state: SimulationState, config: SimulationConfig, controls: ControlState, **kwargs):
        ensure_backend()
        super().__init__(keys="interactive", size=(800, 800), **kwargs)
        self.unfreeze()
        self.state = state
        self.config = config
        self.controls = controls
        self._painting = False

        self._terrain_lut = colormaps.terrain_lut()
        self._sediment_lut = colormaps.sediment_lut()

        self.view = self.central_widget.add_view()
        self.view.camera = "panzoom"

        h, w = state.height, state.width
        self.image = scene.visuals.Image(
            np.zeros((h, w, 4), dtype=np.float32),
            parent=self.view.scene,
            interpolation="nearest",
        )
        self.view.camera.set_range(x=(0, w), y=(0, h))

        self._prev_elevation = np.copy(state.elevation)

        # HUD text overlay
        self.hud = scene.visuals.Text(
            "",
            parent=self.scene,
            color="white",
            font_size=10,
            anchor_x="left",
            anchor_y="top",
            pos=(10, 10),
        )
        self.hud.transform = STTransform()
        self.freeze()

        # Input handlers
        self.events.key_press.connect(self._on_key_press)
        self.events.mouse_press.connect(self._on_mouse_press)
        self.events.mouse_release.connect(self._on_mouse_release)
        self.events.mouse_move.connect(self._on_mouse_move)

    def update_from_state(self, state: SimulationState) -> None:
        self.state = state
        if self.controls.use_grayscale:
            norm = np.clip((state.elevation - state.elevation.min()) / (state.elevation.max() - state.elevation.min() + 1e-6), 0.0, 1.0)
            base = np.dstack([norm, norm, norm, np.ones_like(norm, dtype=np.float32)])
        else:
            base = colormaps.apply_lut(state.elevation, self._terrain_lut, vmin=state.elevation.min(), vmax=state.elevation.max() + 1e-6)
        composed = base.copy()

        # Slope shading: darken steep areas
        if self.controls.show_slope_shading:
            dy, dx = np.gradient(state.elevation)
            slope = np.sqrt(dx * dx + dy * dy)
            slope_norm = np.clip(slope / (slope.max() + 1e-6), 0.0, 1.0)
            shade = 1.0 - 0.3 * slope_norm
            composed[..., :3] *= shade[..., None]

        if self.controls.show_water:
            water_alpha = np.clip(state.water / self.config.max_visible_water, 0.0, 1.0)[..., None]
            water_color = np.array([0.2, 0.5, 0.9, 1.0], dtype=np.float32)
            composed[..., :3] = composed[..., :3] * (1.0 - water_alpha) + water_color[:3] * water_alpha
            composed[..., 3] = 1.0
        else:
            composed[..., 3] = 1.0

        if self.controls.show_sediment:
            sediment_norm = np.clip(state.sediment / self.config.max_visible_sediment, 0.0, 1.0)
            sediment_rgba = colormaps.apply_lut(sediment_norm, self._sediment_lut, 0.0, 1.0)
            composed[..., :3] += sediment_rgba[..., :3] * 0.5
            composed[..., :3] = np.clip(composed[..., :3], 0.0, 1.0)

        if self.controls.show_heatmap:
            delta_elev = state.elevation - self._prev_elevation
            self._prev_elevation[...] = state.elevation
            delta_norm = np.clip(delta_elev / (self.config.max_erode_step + 1e-6), -1.0, 1.0)
            heat = colormaps.apply_lut(delta_norm, colormaps.heatmap_lut(), -1.0, 1.0)
            composed[..., :3] = np.clip(composed[..., :3] + heat[..., :3] * 0.25, 0.0, 1.0)
        else:
            self._prev_elevation[...] = state.elevation

        self.image.set_data(composed)
        self._update_hud()
        self.update()

    def _on_key_press(self, event):
        key = (event.key.name or "").lower()
        handled = True
        if key in (" ", "space"):
            self.controls.toggle_pause()
        elif key == "t":  # rain toggle
            self.controls.toggle_rain()
        elif key == "w":
            self.controls.toggle_water()
        elif key == "s":
            self.controls.toggle_sediment()
        elif key == "h":
            self.controls.toggle_heatmap()
        elif key == "g":
            self.controls.toggle_grayscale()
        elif key == "l":
            self.controls.toggle_slope_shading()
        elif key in ("+", "="):
            self.controls.adjust_ticks(1)
        elif key in ("-", "_"):
            self.controls.adjust_ticks(-1)
        elif key == "[":
            self.controls.adjust_brush_radius(-1)
        elif key == "]":
            self.controls.adjust_brush_radius(1)
        elif key == "i":  # increase rain
            self.controls.adjust_rain_rate(self.config, 1.1)
        elif key == "k":  # decrease rain
            self.controls.adjust_rain_rate(self.config, 0.9)
        else:
            handled = False
        if handled:
            event.handled = True

    def _update_hud(self):
        self.hud.text = (
            f"{'PAUSED' if self.controls.paused else 'RUN'} | "
            f"rain {'on' if self.controls.rain_enabled else 'off'} | "
            f"ticks/frame {self.controls.ticks_per_frame} | rain_rate {self.config.rain_rate:.4f} | "
            f"brush r={self.controls.brush_radius} | "
            f"layers w:{self.controls.show_water} s:{self.controls.show_sediment} h:{self.controls.show_heatmap} g:{self.controls.use_grayscale} l:{self.controls.show_slope_shading}"
        )

    def _event_to_data(self, event):
        # Map from canvas coordinates to data coordinates
        tr = self.view.scene.transform
        x, y = tr.imap(event.pos)[:2]
        return x, y

    def _on_mouse_press(self, event):
        if event.button == 1:
            x, y = self._event_to_data(event)
            self.controls.apply_water_brush(self.state, x, y)
            self._painting = True
            event.handled = True

    def _on_mouse_release(self, event):
        if event.button == 1:
            self._painting = False
            event.handled = True

    def _on_mouse_move(self, event):
        if self._painting and event.buttons and 1 in event.buttons:
            x, y = self._event_to_data(event)
            self.controls.apply_water_brush(self.state, x, y)
            event.handled = True


class VispyApp:
    def __init__(self, state: SimulationState, config: SimulationConfig, controls: ControlState):
        self.canvas = ErosionCanvas(state, config, controls)
        self.qt_window = None
        if _qt_available:
            self.qt_window = QtRainWindow(self.canvas, config, controls)
        self.app = app

    def start(self):
        if self.qt_window is not None:
            self.qt_window.show()
        else:
            self.canvas.show()
        self.app.run()


if _qt_available:
    class QtRainWindow(QtWidgets.QMainWindow):
        def __init__(self, canvas: ErosionCanvas, config: SimulationConfig, controls: ControlState):
            super().__init__()
            self.setWindowTitle("Erosion Simulator")
            self.canvas = canvas
            self.config = config
            self.controls = controls

            central = QtWidgets.QWidget()
            layout = QtWidgets.QVBoxLayout()
            central.setLayout(layout)
            layout.addWidget(canvas.native)

            slider_layout = QtWidgets.QHBoxLayout()
            label = QtWidgets.QLabel("Rain rate")
            self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            # Map slider 0-200 to rain_rate 0-0.002
            self.slider.setRange(0, 200)
            self.slider.setValue(int(self.config.rain_rate * 100000))
            self.slider.valueChanged.connect(self.on_slider)
            slider_layout.addWidget(label)
            slider_layout.addWidget(self.slider)
            layout.addLayout(slider_layout)

            self.setCentralWidget(central)

        def on_slider(self, value: int):
            # Map slider 0-200 -> 0 to 0.002
            self.config.rain_rate = max(0.0, value / 100000.0)
