"""Main simulation loop orchestrator."""
from __future__ import annotations

from dataclasses import dataclass

from .geometry import AABB
from .environment import Room, Environment, DirtDistribution
from .kinematics import Pose, RobotParams
from .robot import Robot
from .strategies import Strategy
from .metrics import MetricsTracker, SimulationMetrics
from .dirt_collection import collection_pass


@dataclass
class SimConfig:
    room_width: float = 6.0
    room_height: float = 4.0
    dt: float = 0.05
    max_steps: int = 10000
    dirt_distribution: DirtDistribution = DirtDistribution.UNIFORM
    dirt_ratio: float = 0.10
    seed: int | None = None


class Simulation:
    def __init__(
        self,
        config: SimConfig,
        robot: Robot,
        strategy: Strategy,
        environment: Environment | None = None,
    ):
        self._config = config
        self._robot = robot
        self._strategy = strategy

        if environment is not None:
            self._environment = environment
        else:
            room = Room(
                bounds=AABB(0, 0, config.room_width, config.room_height),
                obstacles=[],
            )
            self._environment = Environment.create(
                room, config.dirt_distribution, seed=config.seed,
                dirt_ratio=config.dirt_ratio,
            )

        self._tracker = MetricsTracker(self._environment)
        self._steps = 0
        self._done = False

    @property
    def environment(self) -> Environment:
        return self._environment

    @property
    def is_done(self) -> bool:
        return self._done

    def step(self) -> SimulationMetrics:
        if self._done:
            return self._snapshot()

        # 1. Read sensors and decide
        room = self._environment.room
        lidar = self._robot.get_lidar(room)
        bump = self._robot.get_bump(room)
        speeds = self._strategy.decide(lidar, bump, self._robot.is_stuck)

        # 2. Apply commands
        self._robot.set_wheel_speeds(speeds.left_rps, speeds.right_rps)

        # 3. Step robot physics
        self._robot.step(room, self._config.dt)

        # 4. Collect dirt
        collected = collection_pass(
            self._robot.pose, self._robot.params.body_radius, self._environment
        )

        # 5. Update metrics
        self._tracker.update(self._robot, collected)
        self._steps += 1

        # 6. Check termination
        if not self._environment.remaining_dirt():
            self._done = True
        elif self._steps >= self._config.max_steps:
            self._done = True

        return self._snapshot()

    def run(self) -> SimulationMetrics:
        while not self._done:
            self.step()
        return self._snapshot()

    def _snapshot(self) -> SimulationMetrics:
        return SimulationMetrics(
            total_dirt=len(self._environment.dirt_spots),
            collected_dirt=len(self._environment.dirt_spots) - len(self._environment.remaining_dirt()),
            collision_count=self._robot.collision_count,
            total_distance=self._robot.odometry.total_distance,
            time_steps=self._steps,
        )
