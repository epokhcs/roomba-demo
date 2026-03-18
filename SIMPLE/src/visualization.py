"""PyGame visualization for the Roomba simulator."""
from __future__ import annotations

import math
import random
import json
import os
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import pygame

from .geometry import Vec2, Circle
from .environment import Room, Obstacle, Environment, DirtDistribution, DirtSpot
from .kinematics import Pose, RobotParams, WheelSpeeds
from .robot import Robot
from .sensors import LidarConfig, LidarReading
from .odometry import EncoderConfig
from .strategies import Strategy, RandomWalkStrategy, WallFollowingStrategy
from .simulation import Simulation, SimConfig
from .metrics import SimulationMetrics
from .dirt_collection import collection_pass
from .sounds import SoundEngine
from .recorder import VideoRecorder


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------

class Colors:
    BG = (30, 30, 30)
    ROOM_BG = (245, 245, 240)
    WALL = (60, 60, 60)
    OBSTACLE = (150, 150, 155)
    OBSTACLE_BORDER = (100, 100, 105)
    DIRT = (180, 120, 50)
    DIRT_COLLECTED = (210, 210, 205)
    ROBOT_BODY = (55, 120, 200)
    ROBOT_HEADING = (20, 60, 140)
    ROBOT_STUCK = (220, 60, 60)
    BUMP_RING = (255, 40, 40)
    LIDAR_HIT = (40, 200, 80, 80)
    LIDAR_MAX = (40, 200, 80, 25)
    TRAIL = (130, 180, 230, 100)
    PANEL_BG = (38, 38, 42)
    PANEL_TEXT = (210, 210, 210)
    PANEL_HEADER = (130, 180, 230)
    PANEL_VALUE = (255, 255, 255)
    PANEL_WARN = (255, 100, 80)
    CONTROLS_BG = (25, 25, 28)
    CONTROLS_TEXT = (160, 160, 160)
    SELECT_BG = (30, 30, 30)
    SELECT_TITLE = (130, 180, 230)
    SELECT_TEXT = (200, 200, 200)
    SELECT_HIGHLIGHT = (255, 220, 80)
    SELECT_DIM = (100, 100, 100)


# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

ROOM_VIEW_W = 800
ROOM_VIEW_H = 750  # Increased from 533 to 750 for plenty of space
PANEL_W = 340      # Increased from 280 to 340 for wider text area
CONTROLS_H = 32
WINDOW_W = ROOM_VIEW_W + PANEL_W
WINDOW_H = ROOM_VIEW_H + CONTROLS_H
FPS = 30
TRAIL_MAX = 500


# ---------------------------------------------------------------------------
# Coordinate transform
# ---------------------------------------------------------------------------

class CoordTransform:
    """Convert world meters to screen pixels and vice versa."""

    def __init__(self, room_bounds, view_rect: pygame.Rect):
        self._bx = room_bounds.x_min
        self._by = room_bounds.y_min
        self._rw = room_bounds.x_max - room_bounds.x_min
        self._rh = room_bounds.y_max - room_bounds.y_min
        self._vx = view_rect.x
        self._vy = view_rect.y
        self._vw = view_rect.width
        self._vh = view_rect.height
        # Uniform scale with padding
        self._scale = min(self._vw / self._rw, self._vh / self._rh)
        # Center the room in the view
        self._ox = self._vx + (self._vw - self._rw * self._scale) / 2
        self._oy = self._vy + (self._vh - self._rh * self._scale) / 2

    @property
    def scale(self) -> float:
        return self._scale

    def world_to_screen(self, x: float, y: float) -> tuple[int, int]:
        sx = int(self._ox + (x - self._bx) * self._scale)
        sy = int(self._oy + (self._rh - (y - self._by)) * self._scale)  # flip Y
        return sx, sy

    def meters_to_px(self, m: float) -> int:
        return max(1, int(m * self._scale))


# ---------------------------------------------------------------------------
# Room renderer
# ---------------------------------------------------------------------------

class RoomRenderer:
    def __init__(self, transform: CoordTransform):
        self._t = transform

    def draw(self, surface: pygame.Surface, environment: Environment) -> None:
        room = environment.room
        b = room.bounds

        # Room background
        tl = self._t.world_to_screen(b.x_min, b.y_max)
        br = self._t.world_to_screen(b.x_max, b.y_min)
        rect = pygame.Rect(tl[0], tl[1], br[0] - tl[0], br[1] - tl[1])
        pygame.draw.rect(surface, Colors.ROOM_BG, rect)
        pygame.draw.rect(surface, Colors.WALL, rect, 3)

        # Internal walls
        for wall in room.internal_walls:
            p1 = self._t.world_to_screen(wall.start.x, wall.start.y)
            p2 = self._t.world_to_screen(wall.end.x, wall.end.y)
            pygame.draw.line(surface, Colors.WALL, p1, p2, 3)

        # Obstacles
        for obs in room.obstacles:
            cx, cy = self._t.world_to_screen(obs.shape.center.x, obs.shape.center.y)
            r = self._t.meters_to_px(obs.shape.radius)
            pygame.draw.circle(surface, Colors.OBSTACLE, (cx, cy), r)
            pygame.draw.circle(surface, Colors.OBSTACLE_BORDER, (cx, cy), r, 2)

        # Dirt
        for spot in environment.dirt_spots:
            cx, cy = self._t.world_to_screen(spot.position.x, spot.position.y)
            r = max(2, self._t.meters_to_px(spot.radius))
            color = Colors.DIRT_COLLECTED if spot.collected else Colors.DIRT
            pygame.draw.circle(surface, color, (cx, cy), r)


# ---------------------------------------------------------------------------
# Robot renderer
# ---------------------------------------------------------------------------

class RobotRenderer:
    def __init__(self, transform: CoordTransform):
        self._t = transform

    def draw_trail(self, surface: pygame.Surface, trail: deque) -> None:
        if len(trail) < 2:
            return
        points = [self._t.world_to_screen(p[0], p[1]) for p in trail]
        # Draw with alpha via a temp surface
        trail_surface = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        pygame.draw.lines(trail_surface, Colors.TRAIL, False, points, 1)
        surface.blit(trail_surface, (0, 0))

    def draw_lidar(
        self, surface: pygame.Surface, pose: Pose, reading: LidarReading, max_range: float = 3.0
    ) -> None:
        lidar_surface = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        ox, oy = self._t.world_to_screen(pose.x, pose.y)
        for angle, dist in zip(reading.angles, reading.distances):
            world_angle = pose.theta + angle
            ex = pose.x + dist * math.cos(world_angle)
            ey = pose.y + dist * math.sin(world_angle)
            esx, esy = self._t.world_to_screen(ex, ey)
            # Color based on whether ray hit max range (adjust threshold slightly below max)
            color = Colors.LIDAR_MAX if dist >= (max_range * 0.97) else Colors.LIDAR_HIT
            pygame.draw.line(lidar_surface, color, (ox, oy), (esx, esy), 1)
        surface.blit(lidar_surface, (0, 0))

    def draw_robot(
        self, surface: pygame.Surface, robot: Robot, bump: bool
    ) -> None:
        cx, cy = self._t.world_to_screen(robot.pose.x, robot.pose.y)
        r = self._t.meters_to_px(robot.params.body_radius)

        # Body fill
        body_color = Colors.ROBOT_STUCK if robot.is_stuck else Colors.ROBOT_BODY
        pygame.draw.circle(surface, body_color, (cx, cy), r)

        # Bump ring
        if bump:
            pygame.draw.circle(surface, Colors.BUMP_RING, (cx, cy), r, 3)
        else:
            pygame.draw.circle(surface, Colors.ROBOT_HEADING, (cx, cy), r, 2)

        # Heading line
        hx = robot.pose.x + robot.params.body_radius * math.cos(robot.pose.theta)
        hy = robot.pose.y + robot.params.body_radius * math.sin(robot.pose.theta)
        hsx, hsy = self._t.world_to_screen(hx, hy)
        pygame.draw.line(surface, Colors.PANEL_VALUE, (cx, cy), (hsx, hsy), 2)


# ---------------------------------------------------------------------------
# Telemetry panel
# ---------------------------------------------------------------------------

class TelemetryPanel:
    def __init__(self, rect: pygame.Rect, font: pygame.font.Font, small_font: pygame.font.Font):
        self._rect = rect
        self._font = font
        self._small = small_font

    def draw(
        self,
        surface: pygame.Surface,
        robot: Robot,
        metrics: SimulationMetrics,
        lidar: LidarReading | None,
        bump: bool,
        speed_mult: int,
        paused: bool,
        muted: bool = False,
        recording: bool = False,
        strategy: Strategy | None = None,  # Added strategy parameter
    ) -> None:
        pygame.draw.rect(surface, Colors.PANEL_BG, self._rect)
        x = self._rect.x + 12
        y = self._rect.y + 10
        lh = 18  # line height

        def header(text: str):
            nonlocal y
            y += 4
            surface.blit(self._font.render(text, True, Colors.PANEL_HEADER), (x, y))
            y += lh + 2

        def row(label: str, value: str, warn: bool = False):
            nonlocal y
            color = Colors.PANEL_WARN if warn else Colors.PANEL_VALUE
            surface.blit(self._small.render(label, True, Colors.PANEL_TEXT), (x, y))
            surface.blit(self._small.render(value, True, color), (x + 120, y))
            y += lh

        ws = robot.wheel_speeds
        header("Motor")
        row("L wheel:", f"{ws.left_rps:+.2f} rps")
        row("R wheel:", f"{ws.right_rps:+.2f} rps")

        header("Odometry")
        op = robot.odometry.pose
        row("odom x:", f"{op.x:.2f} m")
        row("odom y:", f"{op.y:.2f} m")
        row("odom th:", f"{op.theta:.2f} rad")

        header("True Pose")
        row("x:", f"{robot.pose.x:.2f} m")
        row("y:", f"{robot.pose.y:.2f} m")
        row("th:", f"{robot.pose.theta:.2f} rad")

        header("Sensors")
        row("Bump:", "YES" if bump else "NO", warn=bump)
        if lidar:
            row("LiDAR min:", f"{min(lidar.distances):.2f} m",
                warn=min(lidar.distances) < 0.3)
            row("LiDAR max:", f"{max(lidar.distances):.2f} m")

        header("Status")
        row("Stuck:", "YES" if robot.is_stuck else "NO", warn=robot.is_stuck)
        row("Collisions:", str(metrics.collision_count),
            warn=metrics.collision_count > 0)

        header("Metrics")
        row("Coverage:", f"{metrics.coverage_rate * 100:.1f}%")
        row("Dirt left:",
            f"{metrics.total_dirt - metrics.collected_dirt} / {metrics.total_dirt}")
        row("Distance:", f"{metrics.total_distance:.1f} m")
        row("Efficiency:", f"{metrics.path_efficiency:.2f} m/dirt")
        row("Steps:", str(metrics.time_steps))

        header("Simulation")
        state = "PAUSED" if paused else f"{speed_mult}x"
        row("Speed:", state, warn=paused)
        row("Audio:", "MUTED" if muted else "ON", warn=muted)
        row("Record:", "REC" if recording else "OFF", warn=recording)


# ---------------------------------------------------------------------------
# Controls bar
# ---------------------------------------------------------------------------

class ControlsBar:
    def __init__(self, rect: pygame.Rect, font: pygame.font.Font):
        self._rect = rect
        self._font = font

    def draw(self, surface: pygame.Surface) -> None:
        pygame.draw.rect(surface, Colors.CONTROLS_BG, self._rect)
        text = "SPACE=pause  +/-=speed  L=lidar  M=mute  S=snapshot  V=record  R=restart  Q=quit"
        rendered = self._font.render(text, True, Colors.CONTROLS_TEXT)
        tx = self._rect.x + (self._rect.width - rendered.get_width()) // 2
        ty = self._rect.y + (self._rect.height - rendered.get_height()) // 2
        surface.blit(rendered, (tx, ty))


# ---------------------------------------------------------------------------
# Selection screen
# ---------------------------------------------------------------------------

class SelectionScreen:
    STRATEGIES = [
        ("Random Walk", RandomWalkStrategy),
        ("Wall Following", WallFollowingStrategy),
    ]
    DISTRIBUTIONS = [
        ("Uniform", DirtDistribution.UNIFORM),
        ("Clustered", DirtDistribution.CLUSTERED),
        ("Wall-biased", DirtDistribution.WALL_BIASED),
    ]

    def __init__(self, screen_size: tuple[int, int]):
        self._w, self._h = screen_size
        self._strat_idx = 0
        self._dist_idx = 0
        self._ready = False

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.KEYDOWN:
            return False
        if event.key == pygame.K_1:
            self._strat_idx = 0
        elif event.key == pygame.K_2:
            self._strat_idx = 1
        elif event.key == pygame.K_3:
            self._strat_idx = 2
        elif event.key == pygame.K_4:
            self._strat_idx = 3
        elif event.key == pygame.K_5:
            self._strat_idx = 4
        elif event.key == pygame.K_a:
            self._dist_idx = 0
        elif event.key == pygame.K_b:
            self._dist_idx = 1
        elif event.key == pygame.K_c:
            self._dist_idx = 2
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._ready = True
            return True
        return False

    @property
    def ready(self) -> bool:
        return self._ready

    def get_selection(self) -> tuple[type, DirtDistribution]:
        return (
            self.STRATEGIES[self._strat_idx][1],
            self.DISTRIBUTIONS[self._dist_idx][1],
        )

    def draw(self, surface: pygame.Surface) -> None:
        surface.fill(Colors.SELECT_BG)
        title_font = pygame.font.SysFont("monospace", 32, bold=True)
        heading_font = pygame.font.SysFont("monospace", 20, bold=True)
        item_font = pygame.font.SysFont("monospace", 18)
        hint_font = pygame.font.SysFont("monospace", 14)

        cx = self._w // 2
        y = 80

        # Title
        title = title_font.render("ROOMBA AGENTIC WITH JEPA", True, Colors.SELECT_TITLE)
        surface.blit(title, (cx - title.get_width() // 2, y))
        y += 70

        # Strategy section
        heading = heading_font.render("Choose a strategy:", True, Colors.SELECT_TEXT)
        surface.blit(heading, (cx - heading.get_width() // 2, y))
        y += 35

        for i, (name, _) in enumerate(self.STRATEGIES):
            selected = i == self._strat_idx
            color = Colors.SELECT_HIGHLIGHT if selected else Colors.SELECT_DIM
            marker = ">" if selected else " "
            text = item_font.render(f" {marker} [{i+1}] {name}", True, color)
            surface.blit(text, (cx - 120, y))
            y += 28

        y += 25

        # Distribution section
        heading = heading_font.render("Choose dirt distribution:", True, Colors.SELECT_TEXT)
        surface.blit(heading, (cx - heading.get_width() // 2, y))
        y += 35

        keys = "ABC"
        for i, (name, _) in enumerate(self.DISTRIBUTIONS):
            selected = i == self._dist_idx
            color = Colors.SELECT_HIGHLIGHT if selected else Colors.SELECT_DIM
            marker = ">" if selected else " "
            text = item_font.render(f" {marker} [{keys[i]}] {name}", True, color)
            surface.blit(text, (cx - 120, y))
            y += 28

        y += 40
        hint = hint_font.render("Press ENTER to start", True, Colors.SELECT_DIM)
        surface.blit(hint, (cx - hint.get_width() // 2, y))


# ---------------------------------------------------------------------------
# Visualizer — top-level orchestrator
# ---------------------------------------------------------------------------

class Visualizer:
    def __init__(self, dirt_pct: float = 10.0):
        pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.init()
        self._screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
        pygame.display.set_caption("Roomba Agentic with JEPA")
        self._clock = pygame.time.Clock()
        self._font = pygame.font.SysFont("monospace", 15, bold=True)
        self._small_font = pygame.font.SysFont("monospace", 14)
        self._dirt_ratio = max(0.0, min(1.0, dirt_pct / 100.0))

    def run(self) -> None:
        running = True
        while running:
            # --- Selection phase ---
            selection = SelectionScreen((WINDOW_W, WINDOW_H))
            while not selection.ready and running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key in (pygame.K_q, pygame.K_ESCAPE):
                            running = False
                        else:
                            selection.handle_event(event)
                if not running:
                    break
                selection.draw(self._screen)
                pygame.display.flip()
                self._clock.tick(FPS)

            if not running:
                break

            # --- Build simulation ---
            strat_class, dirt_dist = selection.get_selection()
            running = self._run_simulation(strat_class, dirt_dist)

        pygame.quit()

    def _run_simulation(
        self, strat_class: type, dirt_dist: DirtDistribution
    ) -> bool:
        """Run one simulation session. Returns False if user quit, True if restart."""
        seed = random.randint(0, 999999)
        params = RobotParams(
            wheel_radius=0.035, wheel_base=0.25, body_radius=0.15, max_rps=5.0
        )

        # Create 3-room layout
        from .environment import create_three_room_layout
        room = create_three_room_layout()
        environment = Environment.create(room, dirt_dist, seed=seed, dirt_ratio=self._dirt_ratio)

        robot = Robot(
            params, Pose(0.5, 3.0, 0.0),  # Start in top-left room, clear of walls
            lidar_config=LidarConfig(num_rays=72, max_range=1.0),
        )

        # Create strategy based on type
        env = environment  # Store reference before creating strategy
        if strat_class == RandomWalkStrategy:
            strategy = strat_class(seed=seed)
        else:
            strategy = strat_class()

        config = SimConfig(
            dt=0.05,
            max_steps=50000,
            dirt_distribution=dirt_dist,
            dirt_ratio=self._dirt_ratio,
            seed=seed,
        )
        sim = Simulation(config, robot, strategy, environment=environment)

        # Renderers
        view_rect = pygame.Rect(0, 0, ROOM_VIEW_W, ROOM_VIEW_H)
        transform = CoordTransform(room.bounds, view_rect)
        room_renderer = RoomRenderer(transform)
        robot_renderer = RobotRenderer(transform)
        panel_rect = pygame.Rect(ROOM_VIEW_W, 0, PANEL_W, ROOM_VIEW_H)
        telemetry = TelemetryPanel(panel_rect, self._font, self._small_font)
        controls_rect = pygame.Rect(0, ROOM_VIEW_H, WINDOW_W, CONTROLS_H)
        controls_bar = ControlsBar(controls_rect, self._small_font)
        sound = SoundEngine()
        recorder = VideoRecorder(fps=FPS)

        # State
        paused = False
        speed_mult = 1
        show_lidar = True
        trail: deque[tuple[float, float]] = deque(maxlen=TRAIL_MAX)
        last_lidar: LidarReading | None = None
        last_bump = False
        was_stuck = False
        completion_sound_played = False
        last_metrics = SimulationMetrics(
            total_dirt=len(environment.dirt_spots),
            collected_dirt=0, collision_count=0,
            total_distance=0.0, time_steps=0,
        )

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    if recorder.recording:
                        recorder.stop(sound.get_samples())
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_q, pygame.K_ESCAPE):
                        if recorder.recording:
                            recorder.stop(sound.get_samples())
                        return False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        old = speed_mult
                        speed_mult = min(16, speed_mult * 2)
                        if speed_mult != old:
                            sound.play("speed_up")
                            recorder.note_sound("speed_up")
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        old = speed_mult
                        speed_mult = max(1, speed_mult // 2)
                        if speed_mult != old:
                            sound.play("speed_down")
                            recorder.note_sound("speed_down")
                    elif event.key == pygame.K_l:
                        show_lidar = not show_lidar
                    elif event.key == pygame.K_r:
                        if recorder.recording:
                            recorder.stop(sound.get_samples())
                        return True  # restart
                    elif event.key == pygame.K_m:
                        sound.toggle_mute()
                    elif event.key == pygame.K_s:
                        paused = True
                        # Handle both class and string strategy names
                        strat_name = strat_class if isinstance(strat_class, str) else strat_class.__name__
                        self._save_snapshot(
                            robot, last_metrics, last_lidar,
                            last_bump, environment, room, seed,
                            strat_name, dirt_dist.value,
                            speed_mult,
                        )
                    elif event.key == pygame.K_v:
                        if recorder.recording:
                            path = recorder.stop(sound.get_samples())
                            if path:
                                print(f"Video saved: {path}")
                        else:
                            recorder.start(self._screen.get_size())

            # Simulation steps
            if not paused and not sim.is_done:
                prev_collisions = last_metrics.collision_count
                prev_dirt = last_metrics.collected_dirt

                for _ in range(speed_mult):
                    if sim.is_done:
                        break
                    last_metrics = sim.step()
                    trail.append((robot.pose.x, robot.pose.y))

                last_lidar = robot.get_lidar(room)
                last_bump = robot.get_bump(room)

                # Sound events (once per frame, not per sub-step)
                if last_metrics.collision_count > prev_collisions:
                    sound.play("bump")
                    recorder.note_sound("bump")
                if last_metrics.collected_dirt > prev_dirt:
                    sound.play("dirt")
                    recorder.note_sound("dirt")
                if robot.is_stuck and not was_stuck:
                    sound.play("stuck")
                    recorder.note_sound("stuck")
                was_stuck = robot.is_stuck
                if sim.is_done and last_metrics.coverage_rate >= 1.0 and not completion_sound_played:
                    sound.play("complete")
                    recorder.note_sound("complete")
                    completion_sound_played = True

            # --- Draw ---
            self._screen.fill(Colors.BG)

            # Room view
            room_renderer.draw(self._screen, environment)
            robot_renderer.draw_trail(self._screen, trail)
            if show_lidar and last_lidar:
                robot_renderer.draw_lidar(self._screen, robot.pose, last_lidar, robot.lidar.config.max_range)
            robot_renderer.draw_robot(self._screen, robot, last_bump)

            # Telemetry
            telemetry.draw(
                self._screen, robot, last_metrics,
                last_lidar, last_bump, speed_mult, paused,
                sound.muted, recorder.recording,
                strategy,  # Pass strategy for JEPA metrics
            )

            # Controls bar
            controls_bar.draw(self._screen)

            # Done overlay
            if sim.is_done:
                self._draw_done_overlay(last_metrics)

            # Recording indicator
            if recorder.recording:
                self._draw_rec_indicator()

            pygame.display.flip()

            # Capture frame for video recording (after flip so we get the
            # complete composited image)
            recorder.capture_frame(self._screen)

            self._clock.tick(FPS)

    def _draw_done_overlay(self, metrics: SimulationMetrics) -> None:
        overlay = pygame.Surface((ROOM_VIEW_W, 60), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 180))
        self._screen.blit(overlay, (0, ROOM_VIEW_H // 2 - 30))

        font = pygame.font.SysFont("monospace", 20, bold=True)
        if metrics.coverage_rate >= 1.0:
            text = f"ALL DIRT COLLECTED in {metrics.time_steps} steps!"
            color = (80, 255, 80)
        else:
            text = f"MAX STEPS REACHED  -  Coverage: {metrics.coverage_rate*100:.1f}%"
            color = (255, 200, 80)
        rendered = font.render(text, True, color)
        x = (ROOM_VIEW_W - rendered.get_width()) // 2
        y = ROOM_VIEW_H // 2 - rendered.get_height() // 2
        self._screen.blit(rendered, (x, y))

        hint = self._small_font.render("Press R to restart, Q to quit", True, (180, 180, 180))
        self._screen.blit(hint, ((ROOM_VIEW_W - hint.get_width()) // 2, y + 28))

    def _draw_rec_indicator(self) -> None:
        """Draw a pulsing red REC dot in the top-right of the room view."""
        # Blink based on time
        ticks = pygame.time.get_ticks()
        if (ticks // 500) % 2 == 0:
            pygame.draw.circle(self._screen, (220, 30, 30), (ROOM_VIEW_W - 30, 20), 8)
            label = self._small_font.render("REC", True, (220, 30, 30))
            self._screen.blit(label, (ROOM_VIEW_W - 70, 12))

    def _save_snapshot(
        self,
        robot: Robot,
        metrics: SimulationMetrics,
        lidar: LidarReading | None,
        bump: bool,
        environment: Environment,
        room: Room,
        seed: int,
        strategy_name: str,
        dirt_dist_name: str,
        speed_mult: int,
    ) -> None:
        """Save a screenshot and JSON status dump to the logs/ folder."""
        logs_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")
        os.makedirs(logs_dir, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_path = os.path.join(logs_dir, f"snapshot_{stamp}.png")
        json_path = os.path.join(logs_dir, f"snapshot_{stamp}.json")

        # Save screenshot
        pygame.image.save(self._screen, img_path)

        # Build status dict
        op = robot.odometry.pose
        status = {
            "timestamp": stamp,
            "seed": seed,
            "strategy": strategy_name,
            "dirt_distribution": dirt_dist_name,
            "dirt_ratio": self._dirt_ratio,
            "speed_multiplier": speed_mult,
            "robot": {
                "true_pose": {"x": robot.pose.x, "y": robot.pose.y, "theta": robot.pose.theta},
                "odom_pose": {"x": op.x, "y": op.y, "theta": op.theta},
                "wheel_speeds": {
                    "left_rps": robot.wheel_speeds.left_rps,
                    "right_rps": robot.wheel_speeds.right_rps,
                },
                "is_stuck": robot.is_stuck,
                "collision_count": robot.collision_count,
                "body_radius": robot.params.body_radius,
            },
            "sensors": {
                "bump": bump,
                "lidar_min": min(lidar.distances) if lidar else None,
                "lidar_max": max(lidar.distances) if lidar else None,
                "lidar_num_rays": len(lidar.distances) if lidar else 0,
            },
            "metrics": {
                "total_dirt": metrics.total_dirt,
                "collected_dirt": metrics.collected_dirt,
                "coverage_rate": metrics.coverage_rate,
                "collision_count": metrics.collision_count,
                "total_distance": metrics.total_distance,
                "path_efficiency": metrics.path_efficiency,
                "time_steps": metrics.time_steps,
            },
            "environment": {
                "room_bounds": {
                    "x_min": room.bounds.x_min, "y_min": room.bounds.y_min,
                    "x_max": room.bounds.x_max, "y_max": room.bounds.y_max,
                },
                "num_obstacles": len(room.obstacles),
                "obstacles": [
                    {"x": o.shape.center.x, "y": o.shape.center.y, "radius": o.shape.radius}
                    for o in room.obstacles
                ],
                "dirt_remaining": len(environment.remaining_dirt()),
                "dirt_total": len(environment.dirt_spots),
            },
            "files": {
                "screenshot": os.path.basename(img_path),
            },
        }

        with open(json_path, "w") as f:
            json.dump(status, f, indent=2)
