"""Configurable noise wrappers for sensors and odometry. Zero by default."""
from __future__ import annotations

import random
from dataclasses import dataclass

from .sensors import LidarReading
from .odometry import EncoderReading


@dataclass
class NoiseConfig:
    lidar_stddev: float = 0.0
    encoder_stddev: float = 0.0
    seed: int | None = None


class NoiseModel:
    def __init__(self, config: NoiseConfig):
        self._config = config
        self._rng = random.Random(config.seed)

    def apply_lidar_noise(self, reading: LidarReading) -> LidarReading:
        if self._config.lidar_stddev == 0.0:
            return reading
        noisy_distances = [
            max(0.0, d + self._rng.gauss(0, self._config.lidar_stddev))
            for d in reading.distances
        ]
        return LidarReading(angles=reading.angles, distances=noisy_distances)

    def apply_encoder_noise(self, reading: EncoderReading) -> EncoderReading:
        if self._config.encoder_stddev == 0.0:
            return reading
        left = round(reading.left_ticks + self._rng.gauss(0, self._config.encoder_stddev))
        right = round(reading.right_ticks + self._rng.gauss(0, self._config.encoder_stddev))
        return EncoderReading(left_ticks=left, right_ticks=right)
