import math
import pytest
from src.geometry import Vec2, Circle, AABB
from src.environment import Room, Obstacle
from src.kinematics import Pose
from src.sensors import LidarSensor, LidarConfig, BumpSensor


@pytest.fixture
def empty_6x4():
    return Room(bounds=AABB(0, 0, 6, 4), obstacles=[])


@pytest.fixture
def lidar():
    return LidarSensor(LidarConfig(num_rays=36, max_range=3.0))


@pytest.fixture
def bump():
    return BumpSensor()


class TestLidar:
    def test_empty_room_center(self, empty_6x4, lidar):
        pose = Pose(3, 2, 0)
        reading = lidar.scan(pose, empty_6x4)
        # At center of 6x4 room: min wall distance is 2m (top/bottom)
        assert len(reading.distances) == 36
        for d in reading.distances:
            assert d <= 3.0

    def test_near_wall_short_distance(self, empty_6x4, lidar):
        # Robot near left wall, facing left (theta=pi)
        pose = Pose(0.5, 2, math.pi)
        reading = lidar.scan(pose, empty_6x4)
        # The forward ray (index 0) should show ~0.5m to left wall
        assert reading.distances[0] == pytest.approx(0.5, abs=0.1)

    def test_max_range_clamp(self):
        # Very small max range
        lidar = LidarSensor(LidarConfig(num_rays=4, max_range=0.5))
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        pose = Pose(3, 2, 0)
        reading = lidar.scan(pose, room)
        for d in reading.distances:
            assert d <= 0.5

    def test_obstacle_blocks_ray(self, empty_6x4):
        lidar = LidarSensor(LidarConfig(num_rays=36, max_range=3.0))
        # Obstacle at (2, 2) radius 0.25, robot at (1, 2) facing right (theta=0)
        obs = [Obstacle(Circle(Vec2(2, 2), 0.25))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        pose = Pose(1, 2, 0)
        reading = lidar.scan(pose, room)
        # Forward ray should hit obstacle at ~0.75 (1.0 - 0.25)
        assert reading.distances[0] == pytest.approx(0.75, abs=0.1)

    def test_ray_count(self, empty_6x4, lidar):
        reading = lidar.scan(Pose(3, 2, 0), empty_6x4)
        assert len(reading.distances) == 36
        assert len(reading.angles) == 36

    def test_angles_span_360(self, empty_6x4, lidar):
        reading = lidar.scan(Pose(3, 2, 0), empty_6x4)
        # Angles should span [0, 2*pi) with uniform spacing
        expected_step = 2 * math.pi / 36
        for i in range(36):
            assert reading.angles[i] == pytest.approx(i * expected_step, abs=0.01)

    def test_heading_affects_rays(self, empty_6x4):
        lidar = LidarSensor(LidarConfig(num_rays=4, max_range=3.0))
        # 4 rays: 0, 90, 180, 270 degrees in robot frame
        # Robot facing right (theta=0): forward ray hits right wall
        r0 = lidar.scan(Pose(3, 2, 0), empty_6x4)
        # Robot facing up (theta=pi/2): forward ray hits top wall
        r1 = lidar.scan(Pose(3, 2, math.pi / 2), empty_6x4)
        # The forward-ray distances should differ
        assert r0.distances[0] != pytest.approx(r1.distances[0], abs=0.1)

    def test_multiple_obstacles_nearest(self):
        lidar = LidarSensor(LidarConfig(num_rays=36, max_range=3.0))
        obs = [
            Obstacle(Circle(Vec2(2, 2), 0.2)),  # closer
            Obstacle(Circle(Vec2(4, 2), 0.2)),  # farther (on same ray from (1,2))
        ]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        pose = Pose(1, 2, 0)
        reading = lidar.scan(pose, room)
        # Forward ray should hit the closer obstacle
        assert reading.distances[0] == pytest.approx(0.8, abs=0.1)


class TestBumpSensor:
    def test_no_contact(self, empty_6x4, bump):
        pose = Pose(3, 2, 0)
        assert bump.check(pose, 0.15, empty_6x4) is False

    def test_front_wall_contact(self, empty_6x4, bump):
        # Robot near right wall, facing right
        pose = Pose(5.9, 2, 0)
        assert bump.check(pose, 0.15, empty_6x4) is True

    def test_rear_contact_no_trigger(self, empty_6x4, bump):
        # Robot near left wall, facing right (wall is behind)
        pose = Pose(0.1, 2, 0)
        assert bump.check(pose, 0.15, empty_6x4) is False

    def test_obstacle_front_contact(self, bump):
        obs = [Obstacle(Circle(Vec2(2, 2), 0.25))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        # Robot facing right, obstacle to the right
        pose = Pose(1.65, 2, 0)
        assert bump.check(pose, 0.15, room) is True

    def test_obstacle_behind_no_trigger(self, bump):
        obs = [Obstacle(Circle(Vec2(1, 2), 0.25))]
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obs)
        # Robot facing right, obstacle to the left (behind)
        pose = Pose(1.35, 2, 0)
        result = bump.check(pose, 0.15, room)
        assert result is False
