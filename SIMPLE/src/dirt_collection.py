"""Dirt pickup logic: collect dirt within robot body perimeter."""
from __future__ import annotations

from .geometry import Vec2, distance
from .environment import Environment, DirtSpot
from .kinematics import Pose


def collect_dirt(
    robot_center: Vec2, robot_radius: float, environment: Environment
) -> list[DirtSpot]:
    """Mark and return all uncollected dirt spots within robot_radius (strict <)."""
    collected: list[DirtSpot] = []
    for spot in environment.dirt_spots:
        if spot.collected:
            continue
        if distance(robot_center, spot.position) < robot_radius:
            spot.collected = True
            collected.append(spot)
    return collected


def collection_pass(
    pose: Pose, robot_radius: float, environment: Environment
) -> int:
    """Convenience: collect dirt at current pose, return count collected."""
    collected = collect_dirt(Vec2(pose.x, pose.y), robot_radius, environment)
    return len(collected)
