import math
import pytest
from src.sensors import LidarReading
from src.odometry import EncoderReading
from src.noise import NoiseConfig, NoiseModel


def _make_lidar_reading(n=36, dist=2.0):
    angles = [(2 * math.pi * i) / n for i in range(n)]
    distances = [dist] * n
    return LidarReading(angles=angles, distances=distances)


class TestZeroNoise:
    def test_lidar_passthrough(self):
        model = NoiseModel(NoiseConfig(lidar_stddev=0.0))
        reading = _make_lidar_reading()
        noisy = model.apply_lidar_noise(reading)
        assert noisy.distances == reading.distances

    def test_encoder_passthrough(self):
        model = NoiseModel(NoiseConfig(encoder_stddev=0.0))
        reading = EncoderReading(left_ticks=100, right_ticks=200)
        noisy = model.apply_encoder_noise(reading)
        assert noisy.left_ticks == 100
        assert noisy.right_ticks == 200


class TestLidarNoise:
    def test_changes_values(self):
        model = NoiseModel(NoiseConfig(lidar_stddev=0.5, seed=42))
        reading = _make_lidar_reading(dist=2.0)
        noisy = model.apply_lidar_noise(reading)
        assert any(
            noisy.distances[i] != pytest.approx(reading.distances[i])
            for i in range(len(reading.distances))
        )

    def test_statistical_properties(self):
        model = NoiseModel(NoiseConfig(lidar_stddev=0.1, seed=42))
        base = _make_lidar_reading(n=1000, dist=2.0)
        noisy = model.apply_lidar_noise(base)
        diffs = [noisy.distances[i] - base.distances[i] for i in range(1000)]
        mean = sum(diffs) / len(diffs)
        assert mean == pytest.approx(0.0, abs=0.02)

    def test_non_negative_distances(self):
        model = NoiseModel(NoiseConfig(lidar_stddev=1.0, seed=42))
        reading = _make_lidar_reading(dist=0.1)
        noisy = model.apply_lidar_noise(reading)
        for d in noisy.distances:
            assert d >= 0.0


class TestEncoderNoise:
    def test_changes_values(self):
        model = NoiseModel(NoiseConfig(encoder_stddev=5.0, seed=42))
        reading = EncoderReading(left_ticks=100, right_ticks=100)
        noisy = model.apply_encoder_noise(reading)
        assert noisy.left_ticks != 100 or noisy.right_ticks != 100

    def test_integer_output(self):
        model = NoiseModel(NoiseConfig(encoder_stddev=3.0, seed=42))
        reading = EncoderReading(left_ticks=100, right_ticks=200)
        noisy = model.apply_encoder_noise(reading)
        assert isinstance(noisy.left_ticks, int)
        assert isinstance(noisy.right_ticks, int)


class TestSeeded:
    def test_reproducibility(self):
        r = _make_lidar_reading()
        m1 = NoiseModel(NoiseConfig(lidar_stddev=0.5, seed=99))
        m2 = NoiseModel(NoiseConfig(lidar_stddev=0.5, seed=99))
        n1 = m1.apply_lidar_noise(r)
        n2 = m2.apply_lidar_noise(r)
        assert n1.distances == n2.distances
