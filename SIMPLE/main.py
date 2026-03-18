#!/usr/bin/env python3
"""Roomba simulator — launch the PyGame visualization."""

import argparse

from src.visualization import Visualizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Roomba simulator")
    parser.add_argument(
        "-D", type=float, default=10.0, metavar="PCT",
        help="Dirt coverage as a percentage of free area (0-100, default: 10)",
    )
    args = parser.parse_args()

    viz = Visualizer(dirt_pct=args.D)
    viz.run()


if __name__ == "__main__":
    main()
