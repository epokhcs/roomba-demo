"""Wheel encoder model and dead-reckoning odometry."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .kinematics import Pose, RobotParams


@dataclass
class EncoderConfig:
    ticks_per_rev: int = 360


@dataclass
class EncoderReading:
    left_ticks: int
    right_ticks: int


class Odometry:
    def __init__(
        self,
        params: RobotParams,
        encoder_config: EncoderConfig | None = None,
        initial_pose: Pose | None = None,
    ):
        self._params = params
        self._config = encoder_config or EncoderConfig()
        self._pose = Pose(
            initial_pose.x if initial_pose else 0.0,
            initial_pose.y if initial_pose else 0.0,
            initial_pose.theta if initial_pose else 0.0,
        )
        self._total_distance = 0.0

    @property
    def pose(self) -> Pose:
        return self._pose

    @property
    def total_distance(self) -> float:
        return self._total_distance

    def update(self, reading: EncoderReading) -> Pose:
        """Apply dead-reckoning using the spec formulas."""
        wheel_diameter = 2 * self._params.wheel_radius
        tpr = self._config.ticks_per_rev

        d_left = (reading.left_ticks / tpr) * math.pi * wheel_diameter
        d_right = (reading.right_ticks / tpr) * math.pi * wheel_diameter
        d_center = (d_left + d_right) / 2.0
        d_theta = (d_right - d_left) / self._params.wheel_base

        self._pose.x += d_center * math.cos(self._pose.theta + d_theta / 2.0)
        self._pose.y += d_center * math.sin(self._pose.theta + d_theta / 2.0)
        self._pose.theta += d_theta
        self._total_distance += abs(d_center)

        return self._pose

    def ticks_from_speeds(
        self, left_rps: float, right_rps: float, dt: float
    ) -> EncoderReading:
        """Convert commanded wheel speeds to encoder ticks (perfect encoders)."""
        tpr = self._config.ticks_per_rev
        left_ticks = round(left_rps * dt * tpr)
        right_ticks = round(right_rps * dt * tpr)
        return EncoderReading(left_ticks=left_ticks, right_ticks=right_ticks)

    def reset(self, pose: Pose | None = None) -> None:
        p = pose or Pose(0, 0, 0)
        self._pose.x = p.x
        self._pose.y = p.y
        self._pose.theta = p.theta
        self._total_distance = 0.0
