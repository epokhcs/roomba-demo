#!/usr/bin/env python3
"""Launch PyGame visualization with Action-Based JEPA.

Press '4' at the selection screen to choose Action-Based JEPA.
"""
import sys
import os

# Add SIMPLE directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.visualization import Visualizer


def main():
    print("="*70)
    print("ROOMBA JEPA VISUALIZATION")
    print("="*70)
    print("\nStarting PyGame visualization...")
    print("\nAvailable Strategies:")
    print("  [1] Random Walk")
    print("  [2] Wall Following")
    print("  [3] JEPA (Original)")
    print("  [4] JEPA Action-Based ← Try this one!")
    print("\nControls:")
    print("  Use number keys 1-4 to select strategy")
    print("  Use A/B/C to select dirt distribution")
    print("  Press ENTER to start")
    print("\nDuring simulation:")
    print("  SPACE - Pause/Resume")
    print("  R - Reset/Restart")
    print("  V - Toggle video recording")
    print("  L - Toggle LiDAR visualization")
    print("  +/- - Speed up/slow down")
    print("  Q/ESC - Quit")
    print("="*70 + "\n")

    try:
        visualizer = Visualizer(dirt_pct=10.0)
        visualizer.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    finally:
        import pygame
        pygame.quit()


if __name__ == "__main__":
    main()
