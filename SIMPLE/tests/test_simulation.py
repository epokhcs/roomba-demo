import pytest
from src.geometry import Vec2, AABB
from src.environment import Room, DirtDistribution, DirtSpot, Environment
from src.kinematics import Pose, RobotParams
from src.robot import Robot
from src.strategies import RandomWalkStrategy, WallFollowingStrategy
from src.metrics import SimulationMetrics
from src.simulation import Simulation, SimConfig


@pytest.fixture
def params():
    return RobotParams(
        wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0,
    )


class TestSimulation:
    def test_creation(self, params):
        config = SimConfig(seed=42, max_steps=100)
        robot = Robot(params, Pose(3, 2, 0))
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        assert sim.is_done is False

    def test_single_step(self, params):
        config = SimConfig(seed=42, max_steps=100)
        robot = Robot(params, Pose(3, 2, 0))
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        metrics = sim.step()
        assert isinstance(metrics, SimulationMetrics)
        assert metrics.time_steps == 1

    def test_terminates_on_all_dirt_collected(self, params):
        # Place one dirt spot right under the robot
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        dirt = [DirtSpot(position=Vec2(3.0, 2.0), radius=0.02)]
        env = Environment(room=room, dirt_spots=dirt)
        config = SimConfig(max_steps=1000)
        robot = Robot(params, Pose(3.0, 2.0, 0))
        strategy = RandomWalkStrategy(seed=0)
        sim = Simulation(config, robot, strategy, environment=env)
        sim.step()
        assert sim.is_done is True

    def test_terminates_on_max_steps(self, params):
        config = SimConfig(seed=42, max_steps=5)
        robot = Robot(params, Pose(3, 2, 0))
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        metrics = sim.run()
        assert metrics.time_steps == 5

    def test_run_returns_final_metrics(self, params):
        config = SimConfig(seed=42, max_steps=10)
        robot = Robot(params, Pose(3, 2, 0))
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        metrics = sim.run()
        assert isinstance(metrics, SimulationMetrics)
        assert metrics.time_steps > 0

    def test_robot_moves(self, params):
        config = SimConfig(seed=42, max_steps=20)
        robot = Robot(params, Pose(3, 2, 0))
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        sim.run()
        # Robot should have moved from initial position
        assert robot.pose.x != pytest.approx(3.0, abs=0.001) or \
               robot.pose.y != pytest.approx(2.0, abs=0.001)

    def test_dirt_gets_collected(self, params):
        # Robot starts on top of some dirt
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        dirt = [
            DirtSpot(position=Vec2(3.0, 2.0), radius=0.02),
            DirtSpot(position=Vec2(3.05, 2.0), radius=0.02),
        ]
        env = Environment(room=room, dirt_spots=dirt)
        config = SimConfig(max_steps=10)
        robot = Robot(params, Pose(3.0, 2.0, 0))
        strategy = RandomWalkStrategy(seed=0)
        sim = Simulation(config, robot, strategy, environment=env)
        metrics = sim.run()
        assert metrics.collected_dirt > 0

    def test_collision_counted(self, params):
        config = SimConfig(seed=42, max_steps=50)
        # Robot near wall facing into it
        robot = Robot(params, Pose(5.9, 2, 0))
        robot.set_wheel_speeds(3.0, 3.0)
        strategy = RandomWalkStrategy(seed=42)
        sim = Simulation(config, robot, strategy)
        metrics = sim.run()
        assert metrics.collision_count > 0

    def test_config_defaults(self):
        c = SimConfig()
        assert c.room_width == pytest.approx(6.0)
        assert c.room_height == pytest.approx(4.0)
        assert c.dt > 0
        assert c.max_steps > 0

    def test_seeded_reproducibility(self, params):
        def run_sim(seed):
            config = SimConfig(seed=seed, max_steps=50)
            robot = Robot(params, Pose(3, 2, 0))
            strategy = RandomWalkStrategy(seed=seed)
            sim = Simulation(config, robot, strategy)
            return sim.run()

        m1 = run_sim(123)
        m2 = run_sim(123)
        assert m1.collected_dirt == m2.collected_dirt
        assert m1.collision_count == m2.collision_count
