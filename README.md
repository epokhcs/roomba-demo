# MUJEPA — Roomba-like Dirt-Collecting Robot Simulator

## Project Goal

Develop a simulated Roomba-like robot that autonomously collects dirt spots and avoids obstacles in an unknown 2D planar environment. The project proceeds in two phases:

1. **Ad-hoc simulator** — a lightweight, purpose-built 2D physics simulation.
2. **MuJoCo transfer** — port the robot and environment to the MuJoCo physics engine for higher-fidelity simulation and eventual sim-to-real transfer.

---

## Environment Specification

| Parameter | Value |
|---|---|
| Room shape | Rectangle |
| Room dimensions | 6 m x 4 m |
| Obstacle shape | Circle (simplifies collision with circular robot) |
| Obstacle size range | 10 cm to 1 m (diameter) |
| Obstacle placement | Unknown to the robot at start time |
| Obstacle mobility | Immovable — the robot cannot push or displace them |
| Dirt total area | ~10% of room free area |
| Dirt distributions | Uniform random, clustered, wall-biased |

The environment is fully unknown to the robot. No map is provided ahead of time; the robot must discover obstacles and dirt through its sensors.

Dirt spots are guaranteed to never overlap with obstacles. The total dirt area is approximately 10% of the room's free area (room area minus obstacle area). Three placement distributions are supported:

- **Uniform random:** dirt spots placed uniformly across all free space.
- **Clustered:** dirt concentrated in a small number of random pockets.
- **Wall-biased:** dirt probability increases near walls and corners (realistic for actual rooms).

---

## Robot Specification

### Locomotion — Differential Drive

The robot uses a differential drive with two independently controlled wheels:

- **Control inputs per wheel:** direction (clockwise / anticlockwise) and speed (0 to a maximum rotation rate in revolutions per second).
- **Resulting motion:** forward, backward, turn-in-place, and arc trajectories are all achievable by varying the two wheel speeds.

### Sensors

| Sensor | Type | Range | Field of View |
|---|---|---|---|
| Long-range | LiDAR | 3 m | Full 360 degrees |
| Short-range | Bump sensor | Contact (binary) | Half-circle (front-facing, 180 degrees) |
| Wheel encoders | Rotary encoder (x2) | N/A | N/A |

### Odometry — Wheel Encoders

Each wheel is equipped with a rotary encoder that reports incremental rotation (ticks per revolution). This provides:

- **Dead-reckoning localization:** Integrate left and right wheel displacements over time to estimate the robot's pose `(x, y, theta)` relative to its starting position.
- **Velocity estimation:** Differentiate encoder counts to get actual wheel speeds, enabling closed-loop speed control.
- **Travel distance tracking:** Accumulate total distance traveled for coverage metrics.

**Encoder model:**
- Resolution: configurable ticks per revolution (e.g., 360 ticks/rev).
- Output: incremental tick count per simulation time step, per wheel.
- In the ad-hoc simulator, encoders are derived directly from commanded wheel speeds (perfect encoders). Noise can be added via a configurable Gaussian error on tick counts to simulate real encoder imprecision and wheel slip.

**Dead-reckoning update (per time step):**
```
d_left  = (left_ticks  / ticks_per_rev) * pi * wheel_diameter
d_right = (right_ticks / ticks_per_rev) * pi * wheel_diameter
d_center = (d_left + d_right) / 2
d_theta  = (d_right - d_left) / wheel_base

x     += d_center * cos(theta + d_theta / 2)
y     += d_center * sin(theta + d_theta / 2)
theta += d_theta
```

**Limitations:** Dead reckoning drifts over time due to accumulated error. For longer missions, combining encoder odometry with LiDAR-based landmark matching (a lightweight SLAM approach) can correct drift.

### Collision Behavior

When the robot collides with an obstacle or wall:

- The robot's **velocity is set to zero** instantly on contact — no restitution, no sliding.
- The robot remains stuck at the contact point until a **recovery command** is issued (reverse, then rotate).
- The bump sensor fires (returns `true`) for the duration of the contact.
- No damage model — collisions are penalized only through the success metrics (collision count).

### Dirt Collection

The robot detects and collects dirt when a dirt spot falls within its circular body perimeter. A dirt spot at position `(dx, dy)` is collected when `distance(robot_center, (dx, dy)) < r_robot`. The spot is then removed from the environment. No separate suction sensor or mechanism is modeled — if the dirt is under the robot, it is collected.

---

## Simulator Design (Ad-hoc, Phase 1)

### Core Loop

```
initialize environment (walls, obstacles, dirt, robot pose)
while not done:
    read sensors (lidar, bump sensor, wheel encoders)
    update odometry from encoder ticks
    run control policy (output: left wheel speed, right wheel speed)
    apply differential drive kinematics
    detect collisions (robot-obstacle, robot-wall)
    resolve collisions (stop robot, flag stuck state)
    check dirt collection (dirt within robot radius → remove)
    update visualization
    advance time step
```

### Physics Model

- **Kinematics only** (no full rigid-body dynamics) for the ad-hoc simulator.
- Differential drive forward kinematics to compute `(dx, dy, dtheta)` from wheel speeds.
- Circle-circle collision detection between the robot and circular obstacles: collision when `distance(centers) < r_robot + r_obstacle`.
- Circle-line collision for walls (axis-aligned boundaries): collision when robot center is within `r_robot` of a wall edge.

### Sensor Simulation

- **LiDAR:** cast N rays uniformly over 360 degrees, return distance to first intersection with obstacle or wall, capped at 3 m.
- **Bump sensor:** binary signal — `true` when the robot body is in contact with an obstacle or wall, `false` otherwise. Contact is detected from the front half-circle (180-degree arc). In practice this is a byproduct of the collision detection step rather than a separate raycast.

### Visualization

- 2D top-down rendering (e.g., matplotlib, pygame, or similar).
- Show robot pose, sensor readings, obstacle outlines, collected/remaining dirt.

---

## MuJoCo Transfer (Phase 2)

- Model the robot as a rigid body with two actuated hinge joints (wheels) and a **passive caster wheel** at the rear for static stability.
- Model obstacles as fixed circular `geom` bodies in the MuJoCo XML (MJCF).
- Use MuJoCo's built-in contact model for collision handling (zero-velocity response matching Phase 1 behavior).
- Attach simulated sensor plugins or implement raycasting via `mj_ray` for LiDAR (3 m range).
- The control policy developed in Phase 1 should transfer with minimal changes since the interface (sensor readings in, wheel commands out) stays the same.
