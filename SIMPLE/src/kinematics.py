"""Differential drive kinematics."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class WheelSpeeds:
    left_rps: float   # revolutions per second (positive = forward)
    right_rps: float


@dataclass(frozen=True)
class RobotParams:
    wheel_radius: float   # meters
    wheel_base: float     # distance between wheels, meters
    body_radius: float    # robot body radius, meters
    max_rps: float        # max revolutions per second


@dataclass
class Pose:
    x: float
    y: float
    theta: float  # radians


def forward_kinematics(
    pose: Pose, speeds: WheelSpeeds, params: RobotParams, dt: float
) -> Pose:
    """Compute new pose after dt seconds of constant wheel speeds."""
    v_left = 2 * math.pi * params.wheel_radius * speeds.left_rps
    v_right = 2 * math.pi * params.wheel_radius * speeds.right_rps

    d_left = v_left * dt
    d_right = v_right * dt
    d_center = (d_left + d_right) / 2.0
    d_theta = (d_right - d_left) / params.wheel_base

    new_x = pose.x + d_center * math.cos(pose.theta + d_theta / 2.0)
    new_y = pose.y + d_center * math.sin(pose.theta + d_theta / 2.0)
    new_theta = pose.theta + d_theta

    return Pose(new_x, new_y, new_theta)


def clamp_wheel_speeds(speeds: WheelSpeeds, params: RobotParams) -> WheelSpeeds:
    """Clamp wheel speeds to [-max_rps, +max_rps]."""
    left = max(-params.max_rps, min(params.max_rps, speeds.left_rps))
    right = max(-params.max_rps, min(params.max_rps, speeds.right_rps))
    return WheelSpeeds(left, right)
