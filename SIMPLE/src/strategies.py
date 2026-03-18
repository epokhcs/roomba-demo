"""Control strategies: random walk and wall-following."""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from enum import Enum, auto

from .kinematics import WheelSpeeds
from .sensors import LidarReading


class Strategy(ABC):
    @abstractmethod
    def decide(
        self, lidar: LidarReading, bump: bool, is_stuck: bool
    ) -> WheelSpeeds:
        ...


# ---------------------------------------------------------------------------
# Random Walk — bump-driven Roomba-style
# ---------------------------------------------------------------------------

class _RWState(Enum):
    FORWARD = auto()
    BUMPED = auto()
    TURNING = auto()
    REVERSING = auto()


class RandomWalkStrategy(Strategy):
    """Bump-based navigation mimicking a classic Roomba.

    1. Drive straight until a bump (or stuck) is detected.
    2. Stop motors for one step.
    3. Read LiDAR, pick the direction with the most free space.
    4. Spin in place toward that direction until the front sector is clear.
    5. Resume driving straight.
    """

    def __init__(
        self,
        seed: int | None = None,
        forward_speed: float = 2.0,
        turn_speed: float = 2.0,
        clear_threshold: float = 0.4,
    ):
        self._rng = random.Random(seed)
        self._forward = forward_speed
        self._turn = turn_speed
        self._clear_threshold = clear_threshold
        self._state = _RWState.FORWARD
        self._turn_dir: int = 1  # +1 = left (CCW), -1 = right (CW)
        self._reverse_steps: int = 0

    def decide(
        self, lidar: LidarReading, bump: bool, is_stuck: bool
    ) -> WheelSpeeds:
        # ---- Handle stuck: reverse briefly then scan ----
        if is_stuck and self._state != _RWState.REVERSING:
            self._state = _RWState.REVERSING
            self._reverse_steps = 6
            return WheelSpeeds(-self._forward, -self._forward)

        if self._state == _RWState.REVERSING:
            self._reverse_steps -= 1
            if self._reverse_steps <= 0:
                self._state = _RWState.BUMPED
            return WheelSpeeds(-self._forward, -self._forward)

        # ---- FORWARD: drive straight, react to bump ----
        if self._state == _RWState.FORWARD:
            if bump:
                self._state = _RWState.BUMPED
                return WheelSpeeds(0.0, 0.0)  # stop motors
            return WheelSpeeds(self._forward, self._forward)

        # ---- BUMPED: motors stopped, scan lidar, pick direction ----
        if self._state == _RWState.BUMPED:
            self._turn_dir = self._pick_turn_direction(lidar)
            self._state = _RWState.TURNING
            # Start spinning immediately
            return WheelSpeeds(
                self._turn * self._turn_dir,
                -self._turn * self._turn_dir,
            )

        # ---- TURNING: spin in place until front is clear ----
        if self._state == _RWState.TURNING:
            n = len(lidar.distances)
            front = _front_sector_indices(n, half_angle_deg=30)
            min_front = min(lidar.distances[i] for i in front)

            if min_front >= self._clear_threshold:
                self._state = _RWState.FORWARD
                return WheelSpeeds(self._forward, self._forward)

            return WheelSpeeds(
                self._turn * self._turn_dir,
                -self._turn * self._turn_dir,
            )

        # Fallback
        return WheelSpeeds(0.0, 0.0)

    def _pick_turn_direction(self, lidar: LidarReading) -> int:
        """Determine which way to turn away from the contact.

        Analyzes LiDAR to find which side (left or right) has the closest obstacle,
        then turns the opposite direction.
        """
        n = len(lidar.distances)

        # Split rays into left (0-180°) and right (180-360°) hemispheres
        left_rays = range(0, n // 2)
        right_rays = range(n // 2, n)

        # Find minimum distance on each side
        left_min = min(lidar.distances[i] for i in left_rays)
        right_min = min(lidar.distances[i] for i in right_rays)

        # Turn away from the closer obstacle
        # If left side is closer, turn right (clockwise = -1)
        # If right side is closer, turn left (counter-clockwise = +1)
        if left_min < right_min:
            return -1  # Turn right (away from left obstacle)
        else:
            return 1   # Turn left (away from right obstacle)


class WallFollowingStrategy(Strategy):
    def __init__(
        self,
        follow_distance: float = 0.4,
        forward_speed: float = 2.0,
        tolerance: float = 0.15,
        obstacle_threshold: float = 0.2,
    ):
        self._follow_dist = follow_distance
        self._forward = forward_speed
        self._tolerance = tolerance
        self._threshold = obstacle_threshold

    def decide(
        self, lidar: LidarReading, bump: bool, is_stuck: bool
    ) -> WheelSpeeds:
        if is_stuck or bump:
            return WheelSpeeds(-self._forward, -self._forward * 0.5)

        n = len(lidar.distances)

        # Check front for obstacles
        front_indices = _front_sector_indices(n, half_angle_deg=30)
        min_front = min(lidar.distances[i] for i in front_indices)

        if min_front < self._threshold:
            # Turn left (away from obstacle ahead)
            return WheelSpeeds(-self._forward * 0.3, self._forward)

        # Measure distance to right wall (270 degrees in robot frame)
        right_idx = round(n * 270 / 360) % n
        right_dist = lidar.distances[right_idx]

        if right_dist > self._follow_dist + self._tolerance:
            # Wall too far — turn right to find it
            return WheelSpeeds(self._forward, self._forward * 0.5)
        elif right_dist < self._follow_dist - self._tolerance:
            # Wall too close — turn left
            return WheelSpeeds(self._forward * 0.5, self._forward)
        else:
            # Good distance — go straight
            return WheelSpeeds(self._forward, self._forward)


def _front_sector_indices(num_rays: int, half_angle_deg: float = 30) -> list[int]:
    """Return indices of rays within +/- half_angle_deg of the forward direction."""
    half = half_angle_deg / 360.0 * num_rays
    indices = []
    for i in range(num_rays):
        if i <= half or i >= num_rays - half:
            indices.append(i)
    return indices if indices else [0]
