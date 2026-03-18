import pytest
from src.geometry import Vec2, AABB
from src.environment import Room, Environment, DirtSpot
from src.kinematics import Pose
from src.dirt_collection import collect_dirt, collection_pass


@pytest.fixture
def env_with_dirt():
    room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
    dirt = [
        DirtSpot(position=Vec2(1.0, 1.0), radius=0.02),
        DirtSpot(position=Vec2(1.05, 1.0), radius=0.02),  # very close to first
        DirtSpot(position=Vec2(5.0, 3.0), radius=0.02),
    ]
    return Environment(room=room, dirt_spots=dirt)


class TestCollectDirt:
    def test_within_radius(self, env_with_dirt):
        # Robot at (1.0, 1.0) radius 0.15 should collect dirt at (1.0, 1.0)
        collected = collect_dirt(Vec2(1.0, 1.0), 0.15, env_with_dirt)
        assert len(collected) >= 1
        assert env_with_dirt.dirt_spots[0].collected is True

    def test_outside_radius(self, env_with_dirt):
        collected = collect_dirt(Vec2(3.0, 3.0), 0.15, env_with_dirt)
        assert len(collected) == 0

    def test_boundary_not_collected(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        # Place dirt just beyond r_robot distance (0.16 > 0.15)
        dirt = [DirtSpot(position=Vec2(1.16, 1.0), radius=0.02)]
        env = Environment(room=room, dirt_spots=dirt)
        collected = collect_dirt(Vec2(1.0, 1.0), 0.15, env)
        assert len(collected) == 0  # strict less-than

    def test_multiple_at_once(self, env_with_dirt):
        # Both (1.0,1.0) and (1.05,1.0) are within 0.15 of (1.0,1.0)
        collected = collect_dirt(Vec2(1.0, 1.0), 0.15, env_with_dirt)
        assert len(collected) == 2

    def test_already_collected_ignored(self, env_with_dirt):
        env_with_dirt.dirt_spots[0].collected = True
        collected = collect_dirt(Vec2(1.0, 1.0), 0.15, env_with_dirt)
        # Only the second one (1.05, 1.0) should be newly collected
        assert len(collected) == 1

    def test_collection_pass_returns_count(self, env_with_dirt):
        count = collection_pass(Pose(1.0, 1.0, 0), 0.15, env_with_dirt)
        assert count == 2

    def test_collect_modifies_environment(self, env_with_dirt):
        remaining_before = len(env_with_dirt.remaining_dirt())
        collection_pass(Pose(1.0, 1.0, 0), 0.15, env_with_dirt)
        remaining_after = len(env_with_dirt.remaining_dirt())
        assert remaining_after < remaining_before

    def test_no_dirt(self):
        room = Room(bounds=AABB(0, 0, 6, 4), obstacles=[])
        env = Environment(room=room, dirt_spots=[])
        count = collection_pass(Pose(3, 2, 0), 0.15, env)
        assert count == 0
