import pytest
from src.geometry import Vec2, Circle, AABB
from src.environment import Room, Obstacle
from src.kinematics import Pose
from src.collision import (
    check_obstacle_collision, check_wall_collision,
    check_all_collisions, resolve_collision,
)


@pytest.fixture
def empty_6x4():
    return Room(bounds=AABB(0, 0, 6, 4), obstacles=[])


@pytest.fixture
def room_one_obstacle():
    obs = [Obstacle(Circle(Vec2(3, 2), 0.25))]
    return Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)


class TestObstacleCollision:
    def test_no_collision_open_space(self, room_one_obstacle):
        robot = Circle(Vec2(1, 1), 0.15)
        result = check_obstacle_collision(robot, room_one_obstacle.obstacles)
        assert result is None

    def test_collision_overlap(self, room_one_obstacle):
        # Robot at (3, 2) with radius 0.15 overlaps obstacle at (3, 2) radius 0.25
        robot = Circle(Vec2(3, 2), 0.15)
        result = check_obstacle_collision(robot, room_one_obstacle.obstacles)
        assert result is not None
        assert result.collided is True

    def test_near_miss(self, room_one_obstacle):
        # Distance between centers = 0.5, sum of radii = 0.15+0.25 = 0.40
        robot = Circle(Vec2(3.5, 2), 0.15)
        result = check_obstacle_collision(robot, room_one_obstacle.obstacles)
        assert result is None

    def test_tangent(self, room_one_obstacle):
        # Place robot so distance = r_robot + r_obs = 0.40
        robot = Circle(Vec2(3.4, 2), 0.15)
        result = check_obstacle_collision(robot, room_one_obstacle.obstacles)
        assert result is not None
        assert result.collided is True


class TestWallCollision:
    def test_no_collision_interior(self, empty_6x4):
        robot = Circle(Vec2(3, 2), 0.15)
        result = check_wall_collision(robot, empty_6x4.bounds)
        assert result is None

    def test_left_wall(self, empty_6x4):
        robot = Circle(Vec2(0.1, 2), 0.15)
        result = check_wall_collision(robot, empty_6x4.bounds)
        assert result is not None
        assert result.collided is True

    def test_right_wall(self, empty_6x4):
        robot = Circle(Vec2(5.9, 2), 0.15)
        result = check_wall_collision(robot, empty_6x4.bounds)
        assert result is not None
        assert result.collided is True

    def test_bottom_wall(self, empty_6x4):
        robot = Circle(Vec2(3, 0.1), 0.15)
        result = check_wall_collision(robot, empty_6x4.bounds)
        assert result is not None
        assert result.collided is True

    def test_top_wall(self, empty_6x4):
        robot = Circle(Vec2(3, 3.9), 0.15)
        result = check_wall_collision(robot, empty_6x4.bounds)
        assert result is not None
        assert result.collided is True

    def test_corner_two_walls(self, empty_6x4):
        robot = Circle(Vec2(0.05, 0.05), 0.15)
        results = check_all_collisions(robot, empty_6x4)
        wall_hits = [r for r in results if r.wall_hit is not None]
        assert len(wall_hits) >= 2


class TestCheckAll:
    def test_obstacle_and_wall(self):
        obs = [Obstacle(Circle(Vec2(0.3, 2), 0.2))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        robot = Circle(Vec2(0.1, 2), 0.15)
        results = check_all_collisions(robot, room)
        assert len(results) >= 2  # wall + obstacle


class TestResolveCollision:
    def test_pushes_out_of_wall(self, empty_6x4):
        pose = Pose(0.05, 2, 0)
        new_pose = resolve_collision(pose, 0.15, empty_6x4)
        assert new_pose.x >= 0.15  # pushed away from left wall

    def test_pushes_out_of_obstacle(self, room_one_obstacle):
        # Robot overlapping obstacle at (3,2) r=0.25
        pose = Pose(3.1, 2, 0)
        new_pose = resolve_collision(pose, 0.15, room_one_obstacle)
        # After resolve, robot circle should not intersect obstacle
        from src.geometry import distance
        d = distance(Vec2(new_pose.x, new_pose.y), Vec2(3, 2))
        assert d >= 0.15 + 0.25 - 0.001

    def test_no_change_when_clear(self, empty_6x4):
        pose = Pose(3, 2, 0.5)
        new_pose = resolve_collision(pose, 0.15, empty_6x4)
        assert new_pose.x == pytest.approx(3.0)
        assert new_pose.y == pytest.approx(2.0)
        assert new_pose.theta == pytest.approx(0.5)
