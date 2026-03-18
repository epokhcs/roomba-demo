import math
import pytest
from src.kinematics import WheelSpeeds
from src.sensors import LidarReading
from src.strategies import Strategy, RandomWalkStrategy, WallFollowingStrategy


def _make_lidar(num_rays: int = 36, default_dist: float = 3.0,
                overrides: dict[int, float] | None = None) -> LidarReading:
    """Helper to create a LidarReading with controllable ray distances."""
    angles = [(2 * math.pi * i) / num_rays for i in range(num_rays)]
    distances = [default_dist] * num_rays
    if overrides:
        for idx, dist in overrides.items():
            distances[idx] = dist
    return LidarReading(angles=angles, distances=distances)


class TestStrategy:
    def test_abc_not_instantiable(self):
        with pytest.raises(TypeError):
            Strategy()  # type: ignore

    def test_decide_returns_wheel_speeds(self):
        s = RandomWalkStrategy(seed=0)
        lidar = _make_lidar()
        result = s.decide(lidar, bump=False, is_stuck=False)
        assert isinstance(result, WheelSpeeds)


class TestRandomWalk:
    def test_moves_forward_when_clear(self):
        s = RandomWalkStrategy(seed=0, forward_speed=2.0)
        lidar = _make_lidar(default_dist=3.0)  # everything far
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Both wheels should be positive (forward)
        assert result.left_rps > 0
        assert result.right_rps > 0

    def test_stops_on_bump(self):
        s = RandomWalkStrategy(seed=0)
        lidar = _make_lidar(default_dist=3.0)
        result = s.decide(lidar, bump=True, is_stuck=False)
        # Motors stop on bump
        assert result.left_rps == pytest.approx(0.0)
        assert result.right_rps == pytest.approx(0.0)

    def test_turns_after_bump(self):
        s = RandomWalkStrategy(seed=0)
        lidar_bump = _make_lidar(default_dist=3.0)
        # Step 1: bump detected → stop
        s.decide(lidar_bump, bump=True, is_stuck=False)
        # Step 2: BUMPED state → scan lidar, start turning
        lidar_scan = _make_lidar(default_dist=3.0, overrides={0: 0.15})
        result = s.decide(lidar_scan, bump=False, is_stuck=False)
        # Should spin in place: opposite wheel speeds
        assert result.left_rps == pytest.approx(-result.right_rps, abs=0.01)
        assert abs(result.left_rps) > 0

    def test_resumes_forward_after_turning(self):
        s = RandomWalkStrategy(seed=0)
        # Step 1: bump → stop
        s.decide(_make_lidar(), bump=True, is_stuck=False)
        # Step 2: scan → start turning
        s.decide(_make_lidar(overrides={0: 0.15}), bump=False, is_stuck=False)
        # Step 3: front is now clear → forward
        result = s.decide(_make_lidar(default_dist=3.0), bump=False, is_stuck=False)
        assert result.left_rps > 0
        assert result.right_rps > 0
        assert result.left_rps == pytest.approx(result.right_rps)

    def test_picks_best_direction(self):
        s = RandomWalkStrategy(seed=0)
        # Bump first
        s.decide(_make_lidar(), bump=True, is_stuck=False)
        # Scan: best distance is behind (ray 18 in 36-ray = 180 deg)
        # Left half (rays 1-17) mostly blocked, right half (19-35) mostly blocked
        overrides = {i: 0.1 for i in range(36)}
        overrides[18] = 3.0  # behind is clear
        lidar = _make_lidar(overrides=overrides)
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Should spin (opposite wheel speeds)
        assert result.left_rps == pytest.approx(-result.right_rps, abs=0.01)

    def test_reverses_when_stuck(self):
        s = RandomWalkStrategy(seed=0)
        lidar = _make_lidar()
        result = s.decide(lidar, bump=False, is_stuck=True)
        # Both wheels negative (reversing)
        assert result.left_rps < 0
        assert result.right_rps < 0

    def test_seeded_determinism(self):
        s1 = RandomWalkStrategy(seed=42)
        s2 = RandomWalkStrategy(seed=42)
        lidar = _make_lidar(default_dist=3.0)
        # Both should produce identical forward speeds
        r1 = s1.decide(lidar, bump=False, is_stuck=False)
        r2 = s2.decide(lidar, bump=False, is_stuck=False)
        assert r1.left_rps == pytest.approx(r2.left_rps)
        assert r1.right_rps == pytest.approx(r2.right_rps)


class TestWallFollowing:
    def test_follows_wall_on_right(self):
        s = WallFollowingStrategy(follow_distance=0.4)
        # Wall on the right side (ray index 27 in 36-ray = 270 deg = right)
        lidar = _make_lidar(num_rays=36, overrides={27: 0.4})
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Should go forward (both positive, roughly equal)
        assert result.left_rps > 0
        assert result.right_rps > 0

    def test_turns_toward_lost_wall(self):
        s = WallFollowingStrategy(follow_distance=0.4)
        # Wall too far on right
        lidar = _make_lidar(num_rays=36, default_dist=3.0)
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Should turn right (left faster than right) to find wall
        assert result.left_rps > result.right_rps

    def test_turns_away_from_close_wall(self):
        s = WallFollowingStrategy(follow_distance=0.4)
        # Wall very close on right
        lidar = _make_lidar(num_rays=36, overrides={27: 0.1})
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Should turn left (right faster than left)
        assert result.right_rps > result.left_rps

    def test_obstacle_ahead_turns(self):
        s = WallFollowingStrategy(follow_distance=0.4)
        # Short front reading
        lidar = _make_lidar(num_rays=36, overrides={0: 0.15, 1: 0.2, 35: 0.2})
        result = s.decide(lidar, bump=False, is_stuck=False)
        # Should turn
        assert abs(result.left_rps - result.right_rps) > 0.1

    def test_reverses_when_stuck(self):
        s = WallFollowingStrategy(follow_distance=0.4)
        lidar = _make_lidar()
        result = s.decide(lidar, bump=False, is_stuck=True)
        assert result.left_rps < 0 or result.right_rps < 0
