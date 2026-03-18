import math
import pytest
from src.kinematics import RobotParams, Pose
from src.odometry import Odometry, EncoderConfig, EncoderReading


@pytest.fixture
def params():
    return RobotParams(
        wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0,
    )


@pytest.fixture
def odom(params):
    return Odometry(params, EncoderConfig(ticks_per_rev=360))


class TestTicksFromSpeeds:
    def test_forward(self, odom):
        reading = odom.ticks_from_speeds(1.0, 1.0, dt=1.0)
        assert reading.left_ticks == 360
        assert reading.right_ticks == 360

    def test_zero(self, odom):
        reading = odom.ticks_from_speeds(0.0, 0.0, dt=1.0)
        assert reading.left_ticks == 0
        assert reading.right_ticks == 0

    def test_fractional_rounds(self, odom):
        reading = odom.ticks_from_speeds(0.5, 0.5, dt=1.0)
        assert isinstance(reading.left_ticks, int)
        assert reading.left_ticks == 180


class TestDeadReckoning:
    def test_straight_line(self, odom, params):
        # 360 ticks = 1 revolution on each wheel
        reading = EncoderReading(left_ticks=360, right_ticks=360)
        pose = odom.update(reading)
        expected_d = math.pi * (2 * params.wheel_radius)  # circumference
        assert pose.x == pytest.approx(expected_d, abs=0.001)
        assert pose.y == pytest.approx(0.0, abs=1e-9)
        assert pose.theta == pytest.approx(0.0, abs=1e-9)

    def test_pure_rotation(self, odom):
        reading = EncoderReading(left_ticks=-180, right_ticks=180)
        pose = odom.update(reading)
        assert pose.x == pytest.approx(0.0, abs=1e-6)
        assert pose.y == pytest.approx(0.0, abs=1e-6)
        assert pose.theta != pytest.approx(0.0)

    def test_matches_spec_formula(self, params):
        cfg = EncoderConfig(ticks_per_rev=360)
        odom = Odometry(params, cfg, initial_pose=Pose(1.0, 2.0, 0.0))
        # 100 ticks on left, 120 on right
        reading = EncoderReading(left_ticks=100, right_ticks=120)
        pose = odom.update(reading)

        # Manual computation
        d_left = (100 / 360) * math.pi * (2 * params.wheel_radius)
        d_right = (120 / 360) * math.pi * (2 * params.wheel_radius)
        d_center = (d_left + d_right) / 2
        d_theta = (d_right - d_left) / params.wheel_base
        exp_x = 1.0 + d_center * math.cos(0.0 + d_theta / 2)
        exp_y = 2.0 + d_center * math.sin(0.0 + d_theta / 2)
        exp_theta = 0.0 + d_theta

        assert pose.x == pytest.approx(exp_x, abs=1e-9)
        assert pose.y == pytest.approx(exp_y, abs=1e-9)
        assert pose.theta == pytest.approx(exp_theta, abs=1e-9)

    def test_total_distance_accumulates(self, odom):
        r1 = EncoderReading(left_ticks=360, right_ticks=360)
        odom.update(r1)
        d1 = odom.total_distance
        odom.update(r1)
        assert odom.total_distance > d1

    def test_reset(self, odom):
        odom.update(EncoderReading(100, 100))
        odom.reset()
        assert odom.pose.x == pytest.approx(0.0)
        assert odom.pose.y == pytest.approx(0.0)
        assert odom.pose.theta == pytest.approx(0.0)
        assert odom.total_distance == pytest.approx(0.0)

    def test_custom_initial_pose(self, params):
        odom = Odometry(params, EncoderConfig(), initial_pose=Pose(5, 3, 1.0))
        assert odom.pose.x == pytest.approx(5.0)
        assert odom.pose.y == pytest.approx(3.0)
        assert odom.pose.theta == pytest.approx(1.0)

    def test_many_small_vs_one_large(self, params):
        cfg = EncoderConfig(ticks_per_rev=360)
        # One large update: 360 ticks
        odom1 = Odometry(params, cfg)
        odom1.update(EncoderReading(360, 300))

        # Many small updates: 36 ticks x 10
        odom2 = Odometry(params, cfg)
        for _ in range(10):
            odom2.update(EncoderReading(36, 30))

        assert odom2.pose.x == pytest.approx(odom1.pose.x, abs=0.01)
        assert odom2.pose.y == pytest.approx(odom1.pose.y, abs=0.01)
        assert odom2.pose.theta == pytest.approx(odom1.pose.theta, abs=0.01)
