import math
import pytest
from src.geometry import Vec2, Circle, AABB
from src.environment import Room, Obstacle
from src.kinematics import Pose, RobotParams
from src.robot import Robot
from src.sensors import LidarConfig
from src.odometry import EncoderConfig


@pytest.fixture
def params():
    return RobotParams(
        wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0,
    )


@pytest.fixture
def empty_room():
    return Room(bounds=AABB(0, 0, 6, 4), obstacles=[])


class TestRobot:
    def test_initial_pose(self, params):
        robot = Robot(params, Pose(1, 1, 0.5))
        assert robot.pose.x == pytest.approx(1.0)
        assert robot.pose.y == pytest.approx(1.0)
        assert robot.pose.theta == pytest.approx(0.5)

    def test_circle_property(self, params):
        robot = Robot(params, Pose(2, 3, 0))
        c = robot.circle
        assert isinstance(c, Circle)
        assert c.center.x == pytest.approx(2.0)
        assert c.center.y == pytest.approx(3.0)
        assert c.radius == pytest.approx(0.15)

    def test_step_forward(self, params, empty_room):
        robot = Robot(params, Pose(3, 2, 0))
        robot.set_wheel_speeds(2.0, 2.0)
        robot.step(empty_room, dt=0.1)
        assert robot.pose.x > 3.0

    def test_step_no_speed_no_movement(self, params, empty_room):
        robot = Robot(params, Pose(3, 2, 0.5))
        robot.step(empty_room, dt=0.1)
        assert robot.pose.x == pytest.approx(3.0)
        assert robot.pose.y == pytest.approx(2.0)

    def test_collision_sets_stuck(self, params, empty_room):
        # Robot near right wall, driving into it
        robot = Robot(params, Pose(5.9, 2, 0))
        robot.set_wheel_speeds(3.0, 3.0)
        robot.step(empty_room, dt=0.1)
        assert robot.is_stuck is True

    def test_collision_increments_count(self, params, empty_room):
        robot = Robot(params, Pose(5.9, 2, 0))
        robot.set_wheel_speeds(3.0, 3.0)
        assert robot.collision_count == 0
        robot.step(empty_room, dt=0.1)
        assert robot.collision_count == 1

    def test_stuck_blocks_forward(self, params, empty_room):
        robot = Robot(params, Pose(5.9, 2, 0))
        robot.set_wheel_speeds(3.0, 3.0)
        robot.step(empty_room, dt=0.1)
        assert robot.is_stuck is True
        x_after_stuck = robot.pose.x
        robot.set_wheel_speeds(3.0, 3.0)
        robot.step(empty_room, dt=0.1)
        # Should not advance further into wall
        assert robot.pose.x == pytest.approx(x_after_stuck, abs=0.01)

    def test_reverse_from_stuck(self, params, empty_room):
        robot = Robot(params, Pose(5.9, 2, 0))
        robot.set_wheel_speeds(3.0, 3.0)
        robot.step(empty_room, dt=0.1)
        assert robot.is_stuck is True
        # Reverse
        robot.set_wheel_speeds(-2.0, -2.0)
        robot.step(empty_room, dt=0.1)
        assert robot.is_stuck is False
        assert robot.pose.x < 5.85

    def test_odometry_tracks_pose(self, params, empty_room):
        robot = Robot(params, Pose(3, 2, 0))
        robot.set_wheel_speeds(2.0, 2.0)
        for _ in range(10):
            robot.step(empty_room, dt=0.05)
        # Odometry pose should approximately match true pose
        assert robot.odometry.pose.x == pytest.approx(robot.pose.x, abs=0.05)
        assert robot.odometry.pose.y == pytest.approx(robot.pose.y, abs=0.05)

    def test_speed_clamping(self, params, empty_room):
        robot = Robot(params, Pose(3, 2, 0))
        robot.set_wheel_speeds(100.0, 100.0)  # way over max_rps=5.0
        assert robot.wheel_speeds.left_rps == pytest.approx(5.0)
        assert robot.wheel_speeds.right_rps == pytest.approx(5.0)

    def test_step_returns_sensor_data(self, params, empty_room):
        robot = Robot(params, Pose(3, 2, 0))
        result = robot.step(empty_room, dt=0.1)
        assert "lidar" in result
        assert "bump" in result
        assert isinstance(result["bump"], bool)
