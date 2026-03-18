import math
import pytest
from src.geometry import (
    Vec2, Circle, LineSegment, AABB,
    distance, circles_intersect, ray_circle_intersection,
    ray_segment_intersection, normalize_angle, point_in_aabb,
)


# --- Vec2 arithmetic ---

class TestVec2:
    def test_addition(self):
        assert Vec2(1, 2) + Vec2(3, 4) == Vec2(4, 6)

    def test_subtraction(self):
        assert Vec2(5, 7) - Vec2(2, 3) == Vec2(3, 4)

    def test_scalar_multiply(self):
        assert Vec2(1, 2) * 3 == Vec2(3, 6)

    def test_scalar_multiply_float(self):
        r = Vec2(1, 0) * 0.5
        assert r.x == pytest.approx(0.5)
        assert r.y == pytest.approx(0.0)

    def test_length(self):
        assert Vec2(3, 4).length() == pytest.approx(5.0)

    def test_length_zero(self):
        assert Vec2(0, 0).length() == pytest.approx(0.0)

    def test_normalized(self):
        n = Vec2(3, 4).normalized()
        assert n.length() == pytest.approx(1.0)
        assert n.x == pytest.approx(3 / 5)
        assert n.y == pytest.approx(4 / 5)

    def test_dot(self):
        assert Vec2(1, 0).dot(Vec2(0, 1)) == pytest.approx(0.0)
        assert Vec2(2, 3).dot(Vec2(4, 5)) == pytest.approx(23.0)

    def test_negation(self):
        v = Vec2(3, -2)
        neg = Vec2(-v.x, -v.y)
        assert neg == Vec2(-3, 2)


# --- Distance ---

class TestDistance:
    def test_distance_basic(self):
        assert distance(Vec2(0, 0), Vec2(3, 4)) == pytest.approx(5.0)

    def test_distance_same_point(self):
        assert distance(Vec2(1, 1), Vec2(1, 1)) == pytest.approx(0.0)

    def test_distance_symmetric(self):
        a, b = Vec2(1, 2), Vec2(4, 6)
        assert distance(a, b) == pytest.approx(distance(b, a))


# --- Circle intersection ---

class TestCirclesIntersect:
    def test_overlapping(self):
        c1 = Circle(Vec2(0, 0), 1.0)
        c2 = Circle(Vec2(1, 0), 1.0)
        assert circles_intersect(c1, c2) is True

    def test_separate(self):
        c1 = Circle(Vec2(0, 0), 1.0)
        c2 = Circle(Vec2(5, 0), 1.0)
        assert circles_intersect(c1, c2) is False

    def test_tangent(self):
        c1 = Circle(Vec2(0, 0), 1.0)
        c2 = Circle(Vec2(2, 0), 1.0)
        # Exactly touching — treat as intersecting
        assert circles_intersect(c1, c2) is True

    def test_concentric(self):
        c1 = Circle(Vec2(0, 0), 2.0)
        c2 = Circle(Vec2(0, 0), 1.0)
        assert circles_intersect(c1, c2) is True


# --- Ray-circle intersection ---

class TestRayCircleIntersection:
    def test_hit_direct(self):
        # Ray from origin toward circle at (3,0) radius 1
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        circle = Circle(Vec2(3, 0), 1.0)
        d = ray_circle_intersection(origin, direction, circle, max_range=10.0)
        assert d is not None
        assert d == pytest.approx(2.0)  # hits near edge at x=2

    def test_miss(self):
        origin = Vec2(0, 0)
        direction = Vec2(0, 1)  # shooting up, circle is to the right
        circle = Circle(Vec2(5, 0), 1.0)
        d = ray_circle_intersection(origin, direction, circle, max_range=10.0)
        assert d is None

    def test_beyond_max_range(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        circle = Circle(Vec2(10, 0), 1.0)
        d = ray_circle_intersection(origin, direction, circle, max_range=5.0)
        assert d is None

    def test_ray_inside_circle(self):
        # Origin is inside the circle — should return 0 or the exit point
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        circle = Circle(Vec2(0, 0), 2.0)
        d = ray_circle_intersection(origin, direction, circle, max_range=10.0)
        # When inside, nearest intersection behind, far intersection ahead
        assert d is not None
        assert d == pytest.approx(2.0)

    def test_ray_at_45_degrees(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 1).normalized()
        circle = Circle(Vec2(3, 3), 0.5)
        d = ray_circle_intersection(origin, direction, circle, max_range=10.0)
        assert d is not None
        expected_center_dist = math.sqrt(18)  # distance to (3,3)
        assert d == pytest.approx(expected_center_dist - 0.5, abs=0.01)


# --- Ray-segment intersection ---

class TestRaySegmentIntersection:
    def test_hit(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        seg = LineSegment(Vec2(3, -2), Vec2(3, 2))  # vertical wall at x=3
        d = ray_segment_intersection(origin, direction, seg, max_range=10.0)
        assert d is not None
        assert d == pytest.approx(3.0)

    def test_miss_parallel(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        seg = LineSegment(Vec2(0, 5), Vec2(10, 5))  # horizontal segment far above
        d = ray_segment_intersection(origin, direction, seg, max_range=10.0)
        assert d is None

    def test_miss_behind(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        seg = LineSegment(Vec2(-3, -1), Vec2(-3, 1))  # wall behind
        d = ray_segment_intersection(origin, direction, seg, max_range=10.0)
        assert d is None

    def test_beyond_max_range(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 0)
        seg = LineSegment(Vec2(20, -1), Vec2(20, 1))
        d = ray_segment_intersection(origin, direction, seg, max_range=5.0)
        assert d is None

    def test_diagonal_ray(self):
        origin = Vec2(0, 0)
        direction = Vec2(1, 1).normalized()
        seg = LineSegment(Vec2(2, 0), Vec2(2, 4))  # vertical wall at x=2
        d = ray_segment_intersection(origin, direction, seg, max_range=10.0)
        assert d is not None
        # Ray hits x=2 at y=2, distance = sqrt(8)
        assert d == pytest.approx(math.sqrt(8), abs=0.01)


# --- AABB ---

class TestAABB:
    def test_walls_count(self):
        box = AABB(0, 0, 6, 4)
        assert len(box.walls()) == 4

    def test_walls_form_rectangle(self):
        box = AABB(0, 0, 6, 4)
        walls = box.walls()
        # Each wall should be a LineSegment
        for w in walls:
            assert isinstance(w, LineSegment)


# --- normalize_angle ---

class TestNormalizeAngle:
    def test_already_normal(self):
        assert normalize_angle(0.5) == pytest.approx(0.5)

    def test_positive_wrap(self):
        assert normalize_angle(3 * math.pi) == pytest.approx(math.pi, abs=1e-9)

    def test_negative_wrap(self):
        assert normalize_angle(-3 * math.pi) == pytest.approx(math.pi, abs=1e-9)

    def test_pi(self):
        # pi should stay as pi (or -pi, both valid)
        result = normalize_angle(math.pi)
        assert abs(result) == pytest.approx(math.pi)

    def test_two_pi(self):
        assert normalize_angle(2 * math.pi) == pytest.approx(0.0, abs=1e-9)


# --- point_in_aabb ---

class TestPointInAABB:
    def test_inside(self):
        box = AABB(0, 0, 6, 4)
        assert point_in_aabb(Vec2(3, 2), box) is True

    def test_outside(self):
        box = AABB(0, 0, 6, 4)
        assert point_in_aabb(Vec2(7, 2), box) is False

    def test_on_boundary(self):
        box = AABB(0, 0, 6, 4)
        # Boundary counts as inside
        assert point_in_aabb(Vec2(0, 0), box) is True
        assert point_in_aabb(Vec2(6, 4), box) is True
