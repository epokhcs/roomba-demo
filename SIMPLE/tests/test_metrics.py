import pytest
from src.metrics import SimulationMetrics, MetricsTracker
from src.geometry import Vec2, AABB
from src.environment import Room, Environment, DirtSpot
from src.kinematics import Pose, RobotParams
from src.robot import Robot


@pytest.fixture
def params():
    return RobotParams(
        wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0,
    )


class TestSimulationMetrics:
    def test_coverage_rate_zero(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=0, collision_count=0,
                              total_distance=0.0, time_steps=0)
        assert m.coverage_rate == pytest.approx(0.0)

    def test_coverage_rate_full(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=10, collision_count=0,
                              total_distance=5.0, time_steps=100)
        assert m.coverage_rate == pytest.approx(1.0)

    def test_coverage_rate_partial(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=5, collision_count=0,
                              total_distance=5.0, time_steps=50)
        assert m.coverage_rate == pytest.approx(0.5)

    def test_path_efficiency_computed(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=5, collision_count=0,
                              total_distance=10.0, time_steps=50)
        assert m.path_efficiency == pytest.approx(2.0)

    def test_path_efficiency_no_dirt(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=0, collision_count=0,
                              total_distance=5.0, time_steps=50)
        # Should not raise, returns distance / 1
        assert m.path_efficiency == pytest.approx(5.0)

    def test_collision_count(self):
        m = SimulationMetrics(total_dirt=10, collected_dirt=3, collision_count=7,
                              total_distance=5.0, time_steps=50)
        assert m.collision_count == 7


class TestMetricsTracker:
    def test_update_accumulates_time_steps(self, params):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        dirt = [DirtSpot(position=Vec2(1, 1), radius=0.02) for _ in range(5)]
        env = Environment(room=room, dirt_spots=dirt)
        robot = Robot(params, Pose(3, 2, 0))

        tracker = MetricsTracker(env)
        tracker.update(robot, newly_collected=0)
        tracker.update(robot, newly_collected=0)
        snap = tracker.snapshot()
        assert snap.time_steps == 2

    def test_snapshot_reflects_collection(self, params):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        dirt = [DirtSpot(position=Vec2(1, 1), radius=0.02) for _ in range(5)]
        env = Environment(room=room, dirt_spots=dirt)
        robot = Robot(params, Pose(3, 2, 0))

        tracker = MetricsTracker(env)
        tracker.update(robot, newly_collected=3)
        snap = tracker.snapshot()
        assert snap.total_dirt == 5
        assert snap.collected_dirt == 3

    def test_snapshot_is_independent(self, params):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        dirt = [DirtSpot(position=Vec2(1, 1), radius=0.02)]
        env = Environment(room=room, dirt_spots=dirt)
        robot = Robot(params, Pose(3, 2, 0))

        tracker = MetricsTracker(env)
        tracker.update(robot, newly_collected=0)
        snap1 = tracker.snapshot()
        tracker.update(robot, newly_collected=1)
        snap2 = tracker.snapshot()
        # snap1 should not have changed
        assert snap1.collected_dirt == 0
        assert snap2.collected_dirt == 1
