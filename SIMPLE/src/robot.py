"""Robot aggregate: pose, body, sensors, collision, odometry."""
from __future__ import annotations

from .geometry import Vec2, Circle
from .kinematics import (
    Pose, WheelSpeeds, RobotParams,
    forward_kinematics, clamp_wheel_speeds,
)
from .odometry import Odometry, EncoderConfig
from .sensors import LidarSensor, LidarConfig, LidarReading, BumpSensor
from .collision import check_all_collisions, resolve_collision
from .environment import Room


class Robot:
    def __init__(
        self,
        params: RobotParams,
        pose: Pose,
        lidar_config: LidarConfig | None = None,
        encoder_config: EncoderConfig | None = None,
    ):
        self.params = params
        self.pose = Pose(pose.x, pose.y, pose.theta)
        self.wheel_speeds = WheelSpeeds(0.0, 0.0)
        self.odometry = Odometry(params, encoder_config or EncoderConfig(), pose)
        self.lidar = LidarSensor(lidar_config or LidarConfig())
        self.bump = BumpSensor()
        self.is_stuck = False
        self.collision_count = 0

    @property
    def circle(self) -> Circle:
        return Circle(Vec2(self.pose.x, self.pose.y), self.params.body_radius)

    def set_wheel_speeds(self, left_rps: float, right_rps: float) -> None:
        self.wheel_speeds = clamp_wheel_speeds(
            WheelSpeeds(left_rps, right_rps), self.params
        )

    def step(self, room: Room, dt: float) -> dict:
        """Advance one time step. Returns dict with sensor readings."""
        # If stuck and trying to move forward, only allow reverse
        if self.is_stuck:
            if self.wheel_speeds.left_rps >= 0 and self.wheel_speeds.right_rps >= 0:
                # Not reversing — stay stuck, return current sensors
                return self._read_sensors(room)

        # Compute candidate new pose
        candidate = forward_kinematics(
            self.pose, self.wheel_speeds, self.params, dt
        )

        # Check collisions at candidate position
        candidate_circle = Circle(
            Vec2(candidate.x, candidate.y), self.params.body_radius
        )
        collisions = check_all_collisions(candidate_circle, room)

        if collisions:
            # Don't move - stay at current position (no bouncing)
            # Only update theta if it was a pure rotation
            if abs(self.wheel_speeds.left_rps + self.wheel_speeds.right_rps) < 1e-6:
                # Pure rotation (left = -right), allow theta update
                self.pose.theta = candidate.theta

            if not self.is_stuck:
                self.collision_count += 1
            self.is_stuck = True
        else:
            self.pose.x = candidate.x
            self.pose.y = candidate.y
            self.pose.theta = candidate.theta
            self.is_stuck = False

        # Update odometry
        encoder_reading = self.odometry.ticks_from_speeds(
            self.wheel_speeds.left_rps, self.wheel_speeds.right_rps, dt
        )
        self.odometry.update(encoder_reading)

        return self._read_sensors(room)

    def get_lidar(self, room: Room) -> LidarReading:
        return self.lidar.scan(self.pose, room)

    def get_bump(self, room: Room) -> bool:
        return self.bump.check(self.pose, self.params.body_radius, room)

    def _read_sensors(self, room: Room) -> dict:
        return {
            "lidar": self.get_lidar(room),
            "bump": self.get_bump(room),
        }
