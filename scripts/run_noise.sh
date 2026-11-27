#!/usr/bin/env bash
# Run the simulator with default noise-based terrain (mountain preset) in 2D viewer.
python3 -m src.main --preset default --terrain mountain --size 256 "$@"
