"""Collision detection and resolution for circular robot vs circular obstacles and walls."""
from __future__ import annotations

from dataclasses import dataclass

from .geometry import Vec2, Circle, AABB, LineSegment, distance, circles_intersect
from .environment import Room, Obstacle
from .kinematics import Pose


@dataclass
class CollisionResult:
    collided: bool
    obstacle_hit: Obstacle | None = None
    wall_hit: LineSegment | None = None


def check_obstacle_collision(
    robot: Circle, obstacles: list[Obstacle]
) -> CollisionResult | None:
    for obs in obstacles:
        if circles_intersect(robot, obs.shape):
            return CollisionResult(collided=True, obstacle_hit=obs)
    return None


def check_wall_collision(robot: Circle, bounds: AABB) -> CollisionResult | None:
    c = robot.center
    r = robot.radius
    walls = bounds.walls()
    labels = ["bottom", "right", "top", "left"]

    if c.x - r < bounds.x_min:
        return CollisionResult(collided=True, wall_hit=walls[3])  # left
    if c.x + r > bounds.x_max:
        return CollisionResult(collided=True, wall_hit=walls[1])  # right
    if c.y - r < bounds.y_min:
        return CollisionResult(collided=True, wall_hit=walls[0])  # bottom
    if c.y + r > bounds.y_max:
        return CollisionResult(collided=True, wall_hit=walls[2])  # top
    return None


def _circle_segment_collision(circle: Circle, segment: LineSegment) -> bool:
    """Check if a circle intersects a line segment."""
    # Vector from segment start to circle center
    to_center = Vec2(circle.center.x - segment.start.x,
                     circle.center.y - segment.start.y)

    # Segment direction vector
    seg_vec = Vec2(segment.end.x - segment.start.x,
                   segment.end.y - segment.start.y)
    seg_len_sq = seg_vec.x**2 + seg_vec.y**2

    if seg_len_sq < 1e-12:
        # Degenerate segment (point)
        return distance(circle.center, segment.start) <= circle.radius

    # Project circle center onto segment line (clamped to [0,1])
    t = max(0, min(1, (to_center.x * seg_vec.x + to_center.y * seg_vec.y) / seg_len_sq))

    # Closest point on segment
    closest = Vec2(segment.start.x + t * seg_vec.x,
                   segment.start.y + t * seg_vec.y)

    # Check distance
    return distance(circle.center, closest) <= circle.radius


def check_all_collisions(robot: Circle, room: Room) -> list[CollisionResult]:
    results: list[CollisionResult] = []

    # Check all obstacles
    for obs in room.obstacles:
        if circles_intersect(robot, obs.shape):
            results.append(CollisionResult(collided=True, obstacle_hit=obs))

    # Check all four walls individually
    c = robot.center
    r = robot.radius
    walls = room.bounds.walls()
    b = room.bounds

    if c.x - r < b.x_min:
        results.append(CollisionResult(collided=True, wall_hit=walls[3]))
    if c.x + r > b.x_max:
        results.append(CollisionResult(collided=True, wall_hit=walls[1]))
    if c.y - r < b.y_min:
        results.append(CollisionResult(collided=True, wall_hit=walls[0]))
    if c.y + r > b.y_max:
        results.append(CollisionResult(collided=True, wall_hit=walls[2]))

    # Check internal walls
    for wall in room.internal_walls:
        if _circle_segment_collision(robot, wall):
            results.append(CollisionResult(collided=True, wall_hit=wall))

    return results


def resolve_collision(pose: Pose, robot_radius: float, room: Room) -> Pose:
    """Push the robot to the nearest valid position outside all obstacles and walls."""
    x, y = pose.x, pose.y
    b = room.bounds
    r = robot_radius

    # Clamp to walls
    x = max(b.x_min + r, min(b.x_max - r, x))
    y = max(b.y_min + r, min(b.y_max - r, y))

    # Push out of obstacles
    for obs in room.obstacles:
        oc = obs.shape.center
        dist = distance(Vec2(x, y), oc)
        min_dist = r + obs.shape.radius
        if dist < min_dist:
            if dist < 1e-12:
                # On top of obstacle center — push in arbitrary direction
                x = oc.x + min_dist
            else:
                # Push along the line from obstacle center to robot center
                dx = x - oc.x
                dy = y - oc.y
                scale = min_dist / dist
                x = oc.x + dx * scale
                y = oc.y + dy * scale

    # Push out of internal walls
    for wall in room.internal_walls:
        if _circle_segment_collision(Circle(Vec2(x, y), r), wall):
            # Push perpendicular to wall
            seg_vec = Vec2(wall.end.x - wall.start.x, wall.end.y - wall.start.y)
            seg_len = (seg_vec.x**2 + seg_vec.y**2)**0.5
            if seg_len > 1e-12:
                # Normal vector (perpendicular)
                normal = Vec2(-seg_vec.y / seg_len, seg_vec.x / seg_len)

                # Determine which side to push
                to_robot = Vec2(x - wall.start.x, y - wall.start.y)
                side = to_robot.x * normal.x + to_robot.y * normal.y
                if side < 0:
                    normal = Vec2(-normal.x, -normal.y)

                # Push robot radius + small buffer away
                x += normal.x * (r + 0.01)
                y += normal.y * (r + 0.01)

    return Pose(x, y, pose.theta)
