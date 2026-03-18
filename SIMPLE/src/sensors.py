"""LiDAR and bump sensor simulation."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import (
    Vec2, Circle, ray_circle_intersection, ray_segment_intersection,
    distance, normalize_angle,
)
from .environment import Room
from .kinematics import Pose


@dataclass
class LidarConfig:
    num_rays: int = 360
    max_range: float = 3.0


@dataclass
class LidarReading:
    angles: list[float]     # ray angles in robot frame
    distances: list[float]  # distance per ray


class LidarSensor:
    def __init__(self, config: LidarConfig | None = None):
        self._config = config or LidarConfig()

    @property
    def config(self) -> LidarConfig:
        return self._config

    def scan(self, pose: Pose, room: Room) -> LidarReading:
        cfg = self._config
        angles: list[float] = []
        distances: list[float] = []
        origin = Vec2(pose.x, pose.y)
        walls = room.walls()

        for i in range(cfg.num_rays):
            local_angle = (2 * math.pi * i) / cfg.num_rays
            world_angle = pose.theta + local_angle
            direction = Vec2(math.cos(world_angle), math.sin(world_angle))

            min_dist = cfg.max_range

            # Check walls
            for wall in walls:
                d = ray_segment_intersection(
                    origin, direction, wall, cfg.max_range
                )
                if d is not None and d < min_dist:
                    min_dist = d

            # Check obstacles
            for obs in room.obstacles:
                d = ray_circle_intersection(
                    origin, direction, obs.shape, cfg.max_range
                )
                if d is not None and d < min_dist:
                    min_dist = d

            angles.append(local_angle)
            distances.append(min_dist)

        return LidarReading(angles=angles, distances=distances)


class BumpSensor:
    def check(self, pose: Pose, robot_radius: float, room: Room) -> bool:
        """Return True if the robot body contacts an obstacle or wall
        within the front 180-degree arc."""
        robot_center = Vec2(pose.x, pose.y)

        # Check obstacles
        for obs in room.obstacles:
            d = distance(robot_center, obs.shape.center)
            if d <= robot_radius + obs.shape.radius:
                if _contact_is_in_front(pose, obs.shape.center):
                    return True

        # Check walls (use <= / >= so that being exactly tangent counts as contact)
        b = room.bounds
        if pose.x - robot_radius <= b.x_min:
            contact_point = Vec2(b.x_min, pose.y)
            if _contact_is_in_front(pose, contact_point):
                return True
        if pose.x + robot_radius >= b.x_max:
            contact_point = Vec2(b.x_max, pose.y)
            if _contact_is_in_front(pose, contact_point):
                return True
        if pose.y - robot_radius <= b.y_min:
            contact_point = Vec2(pose.x, b.y_min)
            if _contact_is_in_front(pose, contact_point):
                return True
        if pose.y + robot_radius >= b.y_max:
            contact_point = Vec2(pose.x, b.y_max)
            if _contact_is_in_front(pose, contact_point):
                return True

        # Check internal walls
        from .collision import _circle_segment_collision
        from .geometry import Circle
        robot_circle = Circle(robot_center, robot_radius)
        for wall in room.internal_walls:
            if _circle_segment_collision(robot_circle, wall):
                # Find closest point on wall
                seg_vec = Vec2(wall.end.x - wall.start.x, wall.end.y - wall.start.y)
                to_robot = Vec2(pose.x - wall.start.x, pose.y - wall.start.y)
                seg_len_sq = seg_vec.x**2 + seg_vec.y**2
                if seg_len_sq > 1e-12:
                    t = max(0, min(1, (to_robot.x * seg_vec.x + to_robot.y * seg_vec.y) / seg_len_sq))
                    closest = Vec2(wall.start.x + t * seg_vec.x, wall.start.y + t * seg_vec.y)
                    if _contact_is_in_front(pose, closest):
                        return True

        return False


def _contact_is_in_front(pose: Pose, contact_point: Vec2) -> bool:
    """Check if a contact point is within the front 180-degree arc of the robot."""
    dx = contact_point.x - pose.x
    dy = contact_point.y - pose.y
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return True  # contact at center, count as front
    angle_to_contact = math.atan2(dy, dx)
    relative_angle = normalize_angle(angle_to_contact - pose.theta)
    return abs(relative_angle) <= math.pi / 2
