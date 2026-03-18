import math
import pytest
from src.kinematics import (
    Pose, WheelSpeeds, RobotParams,
    forward_kinematics, clamp_wheel_speeds,
)


@pytest.fixture
def params():
    return RobotParams(
        wheel_radius=0.035,
        wheel_base=0.25,
        body_radius=0.15,
        max_rps=5.0,
    )


class TestForwardKinematics:
    def test_straight_forward(self, params):
        pose = Pose(0, 0, 0)
        speeds = WheelSpeeds(1.0, 1.0)
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        # Both wheels equal -> straight forward along x (theta=0)
        assert new.x > 0
        assert new.y == pytest.approx(0.0, abs=1e-9)
        assert new.theta == pytest.approx(0.0, abs=1e-9)

    def test_straight_backward(self, params):
        pose = Pose(0, 0, 0)
        speeds = WheelSpeeds(-1.0, -1.0)
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        assert new.x < 0
        assert new.y == pytest.approx(0.0, abs=1e-9)

    def test_spin_in_place_left(self, params):
        pose = Pose(1, 1, 0)
        speeds = WheelSpeeds(-1.0, 1.0)
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        # x,y should stay approximately the same
        assert new.x == pytest.approx(1.0, abs=1e-6)
        assert new.y == pytest.approx(1.0, abs=1e-6)
        # theta should increase (turn left / counterclockwise)
        assert new.theta > 0

    def test_spin_in_place_right(self, params):
        pose = Pose(1, 1, 0)
        speeds = WheelSpeeds(1.0, -1.0)
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        assert new.x == pytest.approx(1.0, abs=1e-6)
        assert new.y == pytest.approx(1.0, abs=1e-6)
        assert new.theta < 0

    def test_arc_left(self, params):
        pose = Pose(0, 0, 0)
        speeds = WheelSpeeds(0.5, 1.0)  # right faster -> curves left
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        assert new.theta > 0  # turned left

    def test_arc_right(self, params):
        pose = Pose(0, 0, 0)
        speeds = WheelSpeeds(1.0, 0.5)  # left faster -> curves right
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        assert new.theta < 0

    def test_zero_speeds_no_movement(self, params):
        pose = Pose(3, 2, 0.5)
        speeds = WheelSpeeds(0, 0)
        new = forward_kinematics(pose, speeds, params, dt=1.0)
        assert new.x == pytest.approx(3.0)
        assert new.y == pytest.approx(2.0)
        assert new.theta == pytest.approx(0.5)

    def test_forward_distance_correct(self, params):
        pose = Pose(0, 0, 0)
        rps = 2.0
        speeds = WheelSpeeds(rps, rps)
        dt = 1.0
        new = forward_kinematics(pose, speeds, params, dt)
        # distance = 2*pi*wheel_radius * rps * dt
        expected_dist = 2 * math.pi * params.wheel_radius * rps * dt
        actual_dist = math.sqrt((new.x - pose.x) ** 2 + (new.y - pose.y) ** 2)
        assert actual_dist == pytest.approx(expected_dist, rel=1e-6)

    def test_full_rotation(self, params):
        pose = Pose(0, 0, 0)
        # Spinning: left=-rps, right=+rps
        # d_theta per second = (v_right - v_left) / wheel_base
        # v = 2*pi*wheel_radius*rps
        # We want total d_theta = 2*pi
        v = 2 * math.pi * params.wheel_radius * 1.0  # rps=1
        dtheta_per_sec = (v - (-v)) / params.wheel_base  # = 2v / wb
        dt_for_full = 2 * math.pi / dtheta_per_sec
        speeds = WheelSpeeds(-1.0, 1.0)
        new = forward_kinematics(pose, speeds, params, dt_for_full)
        # After full rotation, theta should be ~2*pi (or ~0 normalized)
        assert abs(new.theta % (2 * math.pi)) == pytest.approx(0.0, abs=0.05)

    def test_returns_pose(self, params):
        pose = Pose(0, 0, 0)
        result = forward_kinematics(pose, WheelSpeeds(1, 1), params, 0.1)
        assert isinstance(result, Pose)

    def test_small_dt_accuracy(self, params):
        pose = Pose(0, 0, 0)
        speeds = WheelSpeeds(1.0, 0.8)
        # One big step
        big = forward_kinematics(Pose(0, 0, 0), speeds, params, dt=1.0)
        # Many small steps
        small_pose = Pose(0, 0, 0)
        for _ in range(1000):
            small_pose = forward_kinematics(small_pose, speeds, params, dt=0.001)
        assert small_pose.x == pytest.approx(big.x, abs=0.01)
        assert small_pose.y == pytest.approx(big.y, abs=0.01)
        assert small_pose.theta == pytest.approx(big.theta, abs=0.01)


class TestClampWheelSpeeds:
    def test_within_limits(self, params):
        speeds = WheelSpeeds(2.0, 3.0)
        clamped = clamp_wheel_speeds(speeds, params)
        assert clamped.left_rps == pytest.approx(2.0)
        assert clamped.right_rps == pytest.approx(3.0)

    def test_exceeds_max(self, params):
        speeds = WheelSpeeds(10.0, -10.0)
        clamped = clamp_wheel_speeds(speeds, params)
        assert clamped.left_rps == pytest.approx(params.max_rps)
        assert clamped.right_rps == pytest.approx(-params.max_rps)
