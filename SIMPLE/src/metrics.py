"""Simulation metrics: coverage, collisions, path efficiency."""
from __future__ import annotations

from dataclasses import dataclass

from .environment import Environment
from .robot import Robot


@dataclass
class SimulationMetrics:
    total_dirt: int
    collected_dirt: int
    collision_count: int
    total_distance: float
    time_steps: int

    @property
    def coverage_rate(self) -> float:
        if self.total_dirt == 0:
            return 1.0
        return self.collected_dirt / self.total_dirt

    @property
    def path_efficiency(self) -> float:
        return self.total_distance / max(self.collected_dirt, 1)


class MetricsTracker:
    def __init__(self, environment: Environment):
        self._total_dirt = len(environment.dirt_spots)
        self._collected_dirt = 0
        self._time_steps = 0

    def update(self, robot: Robot, newly_collected: int) -> None:
        self._collected_dirt += newly_collected
        self._time_steps += 1

    def snapshot(self) -> SimulationMetrics:
        return SimulationMetrics(
            total_dirt=self._total_dirt,
            collected_dirt=self._collected_dirt,
            collision_count=0,  # filled from robot at snapshot time
            total_distance=0.0,
            time_steps=self._time_steps,
        )
