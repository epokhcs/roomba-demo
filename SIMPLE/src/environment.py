"""Room, obstacles, dirt spots, and environment configuration."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import Enum

from .geometry import Vec2, Circle, AABB, LineSegment, distance


@dataclass
class Obstacle:
    shape: Circle


@dataclass
class DirtSpot:
    position: Vec2
    radius: float
    collected: bool = False


class DirtDistribution(Enum):
    UNIFORM = "uniform"
    CLUSTERED = "clustered"
    WALL_BIASED = "wall_biased"


@dataclass
class Room:
    bounds: AABB
    obstacles: list[Obstacle] = field(default_factory=list)
    internal_walls: list[LineSegment] = field(default_factory=list)

    def area(self) -> float:
        w = self.bounds.x_max - self.bounds.x_min
        h = self.bounds.y_max - self.bounds.y_min
        return w * h

    def free_area(self) -> float:
        obstacle_area = sum(
            math.pi * o.shape.radius ** 2 for o in self.obstacles
        )
        return self.area() - obstacle_area

    def walls(self) -> list[LineSegment]:
        return self.bounds.walls() + self.internal_walls


def create_three_room_layout() -> Room:
    """Create a 3-room layout with doorways.

    Layout:
      - Top-left room: (0, 2) to (3, 4)
      - Bottom-left room: (0, 0) to (3, 2)
      - Right room: (3, 0) to (6, 4)
      - Doorways: Top↔Bottom at y=2.0, Left↔Right at x=3.0
    """
    bounds = AABB(0, 0, 6, 4)

    internal_walls = []

    # Horizontal divider at y=2.0 from x=0 to x=3 (separates top/bottom left rooms)
    # Doorway gap: x=1.2 to x=2.2 (1.0m width)
    internal_walls.append(LineSegment(Vec2(0.0, 2.0), Vec2(1.2, 2.0)))
    internal_walls.append(LineSegment(Vec2(2.2, 2.0), Vec2(3.0, 2.0)))

    # Vertical divider at x=3.0 (separates left from right)
    # Doorway gap: y=1.5 to y=2.5 (1.0m width)
    internal_walls.append(LineSegment(Vec2(3.0, 0.0), Vec2(3.0, 1.5)))
    internal_walls.append(LineSegment(Vec2(3.0, 2.5), Vec2(3.0, 4.0)))

    # Add some obstacles in each room
    obstacles = [
        Obstacle(Circle(Vec2(1.5, 1.0), 0.3)),   # Bottom-left room
        Obstacle(Circle(Vec2(1.5, 3.0), 0.25)),  # Top-left room
        Obstacle(Circle(Vec2(4.5, 2.0), 0.4)),   # Right room center
    ]

    return Room(bounds=bounds, obstacles=obstacles, internal_walls=internal_walls)


@dataclass
class Environment:
    room: Room
    dirt_spots: list[DirtSpot] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        room: Room,
        distribution: DirtDistribution,
        seed: int | None = None,
        dirt_radius: float = 0.02,
        dirt_ratio: float = 0.10,
    ) -> Environment:
        rng = random.Random(seed)
        target_area = room.free_area() * dirt_ratio
        single_area = math.pi * dirt_radius ** 2
        num_spots = max(1, round(target_area / single_area))

        if distribution == DirtDistribution.UNIFORM:
            spots = _generate_uniform(room, num_spots, dirt_radius, rng)
        elif distribution == DirtDistribution.CLUSTERED:
            spots = _generate_clustered(room, num_spots, dirt_radius, rng)
        elif distribution == DirtDistribution.WALL_BIASED:
            spots = _generate_wall_biased(room, num_spots, dirt_radius, rng)
        else:
            raise ValueError(f"Unknown distribution: {distribution}")

        return cls(room=room, dirt_spots=spots)

    def remaining_dirt(self) -> list[DirtSpot]:
        return [s for s in self.dirt_spots if not s.collected]


def _is_valid_dirt_position(
    pos: Vec2, radius: float, room: Room
) -> bool:
    """Check that the dirt spot is inside room bounds and doesn't overlap obstacles or walls."""
    b = room.bounds
    buffer = radius + 0.05  # Add buffer to keep dirt away from walls/obstacles

    # Check perimeter bounds with buffer
    if pos.x - buffer < b.x_min or pos.x + buffer > b.x_max:
        return False
    if pos.y - buffer < b.y_min or pos.y + buffer > b.y_max:
        return False

    # Check obstacles with buffer
    for obs in room.obstacles:
        if distance(pos, obs.shape.center) <= obs.shape.radius + buffer:
            return False

    # Check internal walls with buffer
    from .collision import _circle_segment_collision
    dirt_circle = Circle(pos, buffer)
    for wall in room.internal_walls:
        if _circle_segment_collision(dirt_circle, wall):
            return False

    return True


def _generate_uniform(
    room: Room, count: int, dirt_radius: float, rng: random.Random
) -> list[DirtSpot]:
    spots: list[DirtSpot] = []
    b = room.bounds
    max_attempts = count * 100
    attempts = 0
    while len(spots) < count and attempts < max_attempts:
        x = rng.uniform(b.x_min + dirt_radius, b.x_max - dirt_radius)
        y = rng.uniform(b.y_min + dirt_radius, b.y_max - dirt_radius)
        pos = Vec2(x, y)
        if _is_valid_dirt_position(pos, dirt_radius, room):
            spots.append(DirtSpot(position=pos, radius=dirt_radius))
        attempts += 1
    return spots


def _generate_clustered(
    room: Room, count: int, dirt_radius: float, rng: random.Random,
    num_clusters: int = 4, cluster_spread: float = 0.5,
) -> list[DirtSpot]:
    b = room.bounds
    margin = cluster_spread + dirt_radius
    centers = [
        Vec2(
            rng.uniform(b.x_min + margin, b.x_max - margin),
            rng.uniform(b.y_min + margin, b.y_max - margin),
        )
        for _ in range(num_clusters)
    ]

    spots: list[DirtSpot] = []
    max_attempts = count * 100
    attempts = 0
    while len(spots) < count and attempts < max_attempts:
        center = rng.choice(centers)
        x = rng.gauss(center.x, cluster_spread)
        y = rng.gauss(center.y, cluster_spread)
        x = max(b.x_min + dirt_radius, min(b.x_max - dirt_radius, x))
        y = max(b.y_min + dirt_radius, min(b.y_max - dirt_radius, y))
        pos = Vec2(x, y)
        if _is_valid_dirt_position(pos, dirt_radius, room):
            spots.append(DirtSpot(position=pos, radius=dirt_radius))
        attempts += 1
    return spots


def _generate_wall_biased(
    room: Room, count: int, dirt_radius: float, rng: random.Random
) -> list[DirtSpot]:
    b = room.bounds
    w = b.x_max - b.x_min
    h = b.y_max - b.y_min

    spots: list[DirtSpot] = []
    max_attempts = count * 100
    attempts = 0
    while len(spots) < count and attempts < max_attempts:
        x = rng.uniform(b.x_min + dirt_radius, b.x_max - dirt_radius)
        y = rng.uniform(b.y_min + dirt_radius, b.y_max - dirt_radius)
        # Bias toward walls: accept with probability proportional to
        # closeness to nearest wall
        wall_dist = min(
            x - b.x_min, b.x_max - x,
            y - b.y_min, b.y_max - y,
        )
        max_possible = min(w, h) / 2
        # Higher acceptance near walls
        acceptance = 1.0 - (wall_dist / max_possible) * 0.8
        if rng.random() < acceptance:
            pos = Vec2(x, y)
            if _is_valid_dirt_position(pos, dirt_radius, room):
                spots.append(DirtSpot(position=pos, radius=dirt_radius))
        attempts += 1
    return spots
