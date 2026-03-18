import math
import pytest
from src.geometry import Vec2, Circle, AABB, distance
from src.environment import (
    Room, Obstacle, DirtSpot, DirtDistribution, Environment,
)


class TestRoom:
    def test_default_dimensions(self, default_room_bounds):
        room = Room(bounds=default_room_bounds, obstacles=[])
        assert room.bounds.x_max - room.bounds.x_min == pytest.approx(6.0)
        assert room.bounds.y_max - room.bounds.y_min == pytest.approx(4.0)

    def test_area(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        assert room.area() == pytest.approx(24.0)

    def test_free_area_no_obstacles(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        assert room.free_area() == pytest.approx(24.0)

    def test_free_area_with_obstacles(self):
        obs = [Obstacle(Circle(Vec2(3, 2), 0.5))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        expected = 24.0 - math.pi * 0.5 * 0.5
        assert room.free_area() == pytest.approx(expected)

    def test_walls_count(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        assert len(room.walls()) == 4


class TestObstacle:
    def test_creation(self):
        obs = Obstacle(Circle(Vec2(1, 1), 0.25))
        assert obs.shape.center == Vec2(1, 1)
        assert obs.shape.radius == pytest.approx(0.25)


class TestDirtSpot:
    def test_creation(self):
        d = DirtSpot(position=Vec2(2, 3), radius=0.02)
        assert d.collected is False

    def test_mark_collected(self):
        d = DirtSpot(position=Vec2(2, 3), radius=0.02)
        d.collected = True
        assert d.collected is True


class TestEnvironment:
    def test_create_uniform_no_overlap_with_obstacles(self):
        obs = [Obstacle(Circle(Vec2(3, 2), 0.5))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        for spot in env.dirt_spots:
            for ob in room.obstacles:
                d = distance(spot.position, ob.shape.center)
                assert d > ob.shape.radius + spot.radius

    def test_create_uniform_dirt_area_approximately_10_percent(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        total_dirt_area = sum(math.pi * s.radius ** 2 for s in env.dirt_spots)
        target = room.free_area() * 0.10
        assert total_dirt_area == pytest.approx(target, rel=0.15)

    def test_create_uniform_within_room_bounds(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        for spot in env.dirt_spots:
            assert 0 <= spot.position.x <= 6
            assert 0 <= spot.position.y <= 4

    def test_create_clustered(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.CLUSTERED, seed=42)
        assert len(env.dirt_spots) > 0

    def test_create_wall_biased_near_walls(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env_wall = Environment.create(room, DirtDistribution.WALL_BIASED, seed=42)
        env_uniform = Environment.create(room, DirtDistribution.UNIFORM, seed=42)

        def avg_wall_dist(spots):
            dists = []
            for s in spots:
                d = min(
                    s.position.x, 6 - s.position.x,
                    s.position.y, 4 - s.position.y,
                )
                dists.append(d)
            return sum(dists) / len(dists)

        assert avg_wall_dist(env_wall.dirt_spots) < avg_wall_dist(env_uniform.dirt_spots)

    def test_seeded_reproducibility(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env1 = Environment.create(room, DirtDistribution.UNIFORM, seed=123)
        env2 = Environment.create(room, DirtDistribution.UNIFORM, seed=123)
        assert len(env1.dirt_spots) == len(env2.dirt_spots)
        for s1, s2 in zip(env1.dirt_spots, env2.dirt_spots):
            assert s1.position.x == pytest.approx(s2.position.x)
            assert s1.position.y == pytest.approx(s2.position.y)

    def test_remaining_dirt(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        total = len(env.dirt_spots)
        env.dirt_spots[0].collected = True
        assert len(env.remaining_dirt()) == total - 1

    def test_create_empty_room(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        assert len(env.dirt_spots) > 0

    def test_no_dirt_initially_collected(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment.create(room, DirtDistribution.UNIFORM, seed=42)
        for spot in env.dirt_spots:
            assert spot.collected is False
