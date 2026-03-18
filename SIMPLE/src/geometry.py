"""Pure geometry primitives for the 2D simulator."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Vec2:
    x: float
    y: float

    def __add__(self, other: Vec2) -> Vec2:
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: Vec2) -> Vec2:
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> Vec2:
        return Vec2(self.x * scalar, self.y * scalar)

    def __rmul__(self, scalar: float) -> Vec2:
        return self.__mul__(scalar)

    def length(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y)

    def normalized(self) -> Vec2:
        ln = self.length()
        if ln == 0:
            return Vec2(0, 0)
        return Vec2(self.x / ln, self.y / ln)

    def dot(self, other: Vec2) -> float:
        return self.x * other.x + self.y * other.y


@dataclass(frozen=True)
class Circle:
    center: Vec2
    radius: float


@dataclass(frozen=True)
class LineSegment:
    start: Vec2
    end: Vec2


@dataclass(frozen=True)
class AABB:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def walls(self) -> list[LineSegment]:
        return [
            LineSegment(Vec2(self.x_min, self.y_min), Vec2(self.x_max, self.y_min)),  # bottom
            LineSegment(Vec2(self.x_max, self.y_min), Vec2(self.x_max, self.y_max)),  # right
            LineSegment(Vec2(self.x_max, self.y_max), Vec2(self.x_min, self.y_max)),  # top
            LineSegment(Vec2(self.x_min, self.y_max), Vec2(self.x_min, self.y_min)),  # left
        ]


def distance(a: Vec2, b: Vec2) -> float:
    return (a - b).length()


def circles_intersect(c1: Circle, c2: Circle) -> bool:
    return distance(c1.center, c2.center) <= c1.radius + c2.radius


def ray_circle_intersection(
    origin: Vec2, direction: Vec2, circle: Circle, max_range: float
) -> float | None:
    """Return distance along ray to nearest intersection with circle, or None.

    If origin is inside the circle, returns distance to the exit point.
    """
    d = direction.normalized()
    oc = origin - circle.center
    a = d.dot(d)  # always 1 for normalized
    b = 2.0 * oc.dot(d)
    c = oc.dot(oc) - circle.radius * circle.radius
    discriminant = b * b - 4 * a * c
    if discriminant < 0:
        return None

    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2 * a)
    t2 = (-b + sqrt_disc) / (2 * a)

    # We want the nearest positive t
    if t1 >= 0:
        t = t1
    elif t2 >= 0:
        t = t2
    else:
        return None  # circle entirely behind ray

    if t > max_range:
        return None
    return t


def ray_segment_intersection(
    origin: Vec2, direction: Vec2, seg: LineSegment, max_range: float
) -> float | None:
    """Return distance along ray to intersection with line segment, or None."""
    d = direction.normalized()
    # Segment vector
    sx = seg.end.x - seg.start.x
    sy = seg.end.y - seg.start.y

    denom = d.x * sy - d.y * sx
    if abs(denom) < 1e-12:
        return None  # parallel

    ox = seg.start.x - origin.x
    oy = seg.start.y - origin.y

    t = (ox * sy - oy * sx) / denom  # distance along ray
    u = (ox * d.y - oy * d.x) / denom  # parameter along segment [0,1]

    if t < 0 or u < 0 or u > 1:
        return None
    if t > max_range:
        return None
    return t


def normalize_angle(theta: float) -> float:
    """Normalize angle to [-pi, pi]."""
    theta = theta % (2 * math.pi)
    if theta > math.pi:
        theta -= 2 * math.pi
    return theta


def point_in_aabb(p: Vec2, box: AABB) -> bool:
    return box.x_min <= p.x <= box.x_max and box.y_min <= p.y <= box.y_max
