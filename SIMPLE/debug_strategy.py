#!/usr/bin/env python3
"""Debug script to understand RandomWalkStrategy behavior."""

from src.geometry import Vec2, Circle, AABB
from src.environment import Room, Obstacle, Environment, DirtDistribution
from src.kinematics import Pose, RobotParams
from src.robot import Robot
from src.sensors import LidarConfig
from src.strategies import RandomWalkStrategy
from src.simulation import Simulation, SimConfig

# Create room with one obstacle in front
obstacles = [
    Obstacle(Circle(Vec2(2.0, 2.0), 0.5)),  # Obstacle 1.5m in front
]
room = Room(bounds=AABB(0, 0, 6, 4), obstacles=obstacles)
env = Environment.create(room, DirtDistribution.UNIFORM, seed=42, dirt_ratio=0.05)

# Robot at left-mid, facing right (toward obstacle)
params = RobotParams(
    wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0
)
robot = Robot(
    params,
    Pose(0.5, 2.0, 0.0),  # Left-mid, facing right (+x direction)
    lidar_config=LidarConfig(num_rays=72, max_range=3.0),
)

# Create strategy
strategy = RandomWalkStrategy(seed=42)

# Create sim
config = SimConfig(dt=0.05, max_steps=100)
sim = Simulation(config, robot, strategy, environment=env)

print("=" * 60)
print("DEBUG: RandomWalkStrategy Behavior")
print("=" * 60)
print(f"\nInitial robot pose: ({robot.pose.x:.2f}, {robot.pose.y:.2f}, θ={robot.pose.theta:.2f})")
print(f"Obstacle at: (2.0, 2.0), radius=0.5")
print(f"Distance to obstacle center: ~1.5m")
print()

# Run first 20 steps
for step in range(20):
    # Get sensor readings BEFORE step
    lidar = robot.get_lidar(room)
    bump = robot.get_bump(room)

    # Find minimum front distance
    n = len(lidar.distances)
    front_half = int(n * 60 / 360)  # Front ±30° is ~12 rays out of 72
    front_distances = [lidar.distances[i] for i in range(n) if i <= front_half or i >= n - front_half]
    min_front = min(front_distances)

    # Print state
    print(f"Step {step:3d}: pos=({robot.pose.x:.2f}, {robot.pose.y:.2f}), "
          f"θ={robot.pose.theta:.2f}, "
          f"min_front={min_front:.2f}m, "
          f"bump={bump}, stuck={robot.is_stuck}")

    # Step simulation
    metrics = sim.step()

    # Stop if collision occurred
    if robot.is_stuck or bump:
        print(f"\n⚠️  COLLISION at step {step}!")
        print(f"   Robot was at ({robot.pose.x:.2f}, {robot.pose.y:.2f})")
        print(f"   Min front distance was {min_front:.2f}m before collision")
        break

print("\n" + "=" * 60)
print("ANALYSIS:")
print("=" * 60)
print("RandomWalkStrategy is BUMP-REACTIVE, not LiDAR-reactive.")
print("In FORWARD state, it drives straight and IGNORES LiDAR readings.")
print("It only uses LiDAR AFTER a bump to pick a new direction.")
print("\nThis is classic Roomba behavior: bump → stop → scan → turn → resume")
print("=" * 60)
