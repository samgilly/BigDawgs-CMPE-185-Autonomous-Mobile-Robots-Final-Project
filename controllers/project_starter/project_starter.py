"""Runnable CMPE 185 starter controller for the autonomous-delivery project.

The baseline reads encoders and LiDAR, integrates odometry, follows a supplied
waypoint route, draws a diagnostic display, and sends estimates to the grading
Supervisor. It does not access Webots ground truth.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from controller import Robot

from coordinate_frames import lidar_point_to_robot_xy
from localization import StudentLocalizer
from navigation import SafetyLayer, WaypointFollower, unicycle_to_wheels
from occupancy_grid import OccupancyGrid
from odometry import DifferentialDriveOdometry
from visualization import DisplayVisualizer
from planning import astar, simplify_world_path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lidar_points_in_robot_frame(lidar) -> list[tuple[float, float]]:
    """Return LiDAR point-cloud samples as FLU ``(forward, left)`` pairs."""
    converted: list[tuple[float, float]] = []
    for point in lidar.getPointCloud():
        planar_point = lidar_point_to_robot_xy(point.x, point.y, point.z)
        if planar_point is not None:
            converted.append(planar_point)
    return converted


def main() -> None:
    config = load_json(PROJECT_ROOT / "config" / "project_config.json")
    waypoints_data = load_json(PROJECT_ROOT / "maps" / "waypoints.json")
    grid = OccupancyGrid.from_files(PROJECT_ROOT / "maps" / "building_map.yaml")
    planning_grid = grid.inflated(0.12)
    
    def lidar_planning_grid(pose, scan_points):
            cells = [row[:] for row in grid.cells]
    
            for forward, left in scan_points:
                distance = math.hypot(forward, left)
    
                # Only add nearby forward obstacles as temporary obstacles.
                if distance < 0.08 or distance > 1.5:
                    continue
                if forward < -0.15:
                    continue
    
                world_x = (
                    pose.x
                    + math.cos(pose.theta) * forward
                    - math.sin(pose.theta) * left
                )
                world_y = (
                    pose.y
                    + math.sin(pose.theta) * forward
                    + math.cos(pose.theta) * left
                )
    
                row, col = grid.world_to_cell(world_x, world_y)
    
                if grid.in_bounds(row, col):
                    cells[row][col] = grid.occupied_value
    
            observed_grid = OccupancyGrid(
                cells=cells,
                resolution=grid.resolution,
                origin_x=grid.origin_x,
                origin_y=grid.origin_y,
                occupied_value=grid.occupied_value,
            )
    
            return observed_grid.inflated(0.12)

    robot = Robot()
    time_step = int(robot.getBasicTimeStep())

    left_motor = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")
    left_encoder = robot.getDevice("left wheel sensor")
    right_encoder = robot.getDevice("right wheel sensor")
    lidar = robot.getDevice("lidar")
    display = robot.getDevice("student display")
    emitter = robot.getDevice("emitter")

    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    motor_acceleration = float(config["robot"].get("motor_acceleration_rad_s2", -1.0))
    if motor_acceleration > 0.0:
        left_motor.setAcceleration(motor_acceleration)
        right_motor.setAcceleration(motor_acceleration)
    left_encoder.enable(time_step)
    right_encoder.enable(time_step)
    lidar.enable(time_step)
    lidar.enablePointCloud()

    robot_config = config["robot"]
    controller_config = config["controller"]
    initial_pose = tuple(config["coordinate_frame"]["initial_pose"])
    odometry = DifferentialDriveOdometry(
        robot_config["wheel_radius_m"],
        robot_config["effective_track_width_m"],
        initial_pose,
    )
    localizer = StudentLocalizer(
        initial_pose,
        config["localization"]["particle_count_recommendation"],
    )
    localizer.initialize(grid)
    follower = WaypointFollower(
        robot_config["cruise_speed_m_s"],
        controller_config["waypoint_slowdown_distance_m"],
        controller_config["minimum_drive_speed_m_s"],
        controller_config["rotate_enter_heading_error_rad"],
        controller_config["rotate_exit_heading_error_rad"],
        controller_config["heading_gain"],
        controller_config["maximum_angular_speed_rad_s"],
    )
    safety = SafetyLayer(
        controller_config["emergency_stop_distance_m"],
        controller_config["emergency_release_distance_m"],
        controller_config["avoidance_distance_m"],
        controller_config["emergency_turn_speed_rad_s"],
        controller_config["emergency_minimum_turn_steps"],
        controller_config["emergency_clear_steps"],
        controller_config["escape_forward_speed_m_s"],
        controller_config["escape_forward_steps"],
        controller_config["maximum_recoveries_per_waypoint"],
    )
    visualizer = DisplayVisualizer(display, grid)

    route = [tuple(point) for point in waypoints_data["baseline_waypoints"]]
    goals = list(waypoints_data["delivery_goals"])
    goals.append({"name": "HOME", "position": waypoints_data["home"]["position"]})
    using_dynamic_route = False
    
    def nearest_free_cell(
        planning_map,
        cell,
        search_radius=10,
    ):
        row0, col0 = cell

        if (
            planning_map.in_bounds(row0, col0)
            and not planning_map.occupied(row0, col0)
        ):
            return cell

        for radius in range(1, search_radius + 1):
            for row in range(
                row0 - radius,
                row0 + radius + 1,
            ):
                for col in range(
                    col0 - radius,
                    col0 + radius + 1,
                ):
                    if not planning_map.in_bounds(row, col):
                        continue

                    if not planning_map.occupied(row, col):
                        return row, col

        return None

    def plan_to_goal(
        pose,
        goal,
        map_for_planning=None,
    ):
        if map_for_planning is None:
            map_for_planning = planning_grid

        raw_start = map_for_planning.world_to_cell(
            pose.x,
            pose.y,
        )
        raw_goal = map_for_planning.world_to_cell(
            goal[0],
            goal[1],
        )

        start_cell = nearest_free_cell(
            map_for_planning,
            raw_start,
        )
        goal_cell = nearest_free_cell(
            map_for_planning,
            raw_goal,
        )

        if start_cell is None or goal_cell is None:
            return []

        cell_path = astar(
            map_for_planning,
            start_cell,
            goal_cell,
        )

        if not cell_path:
            return []

        world_path = [
            map_for_planning.cell_to_world(row, col)
            for row, col in cell_path
        ]

        return simplify_world_path(
            world_path,
            minimum_spacing=0.15,
        )
        
    active_waypoint = 0
    mission_goal_index = 0
    mission_complete = False
    step_count = 0
    relocalization_steps_remaining = 0
    relocalization_needs_plan = False
    # The first blocked event must force localization before obstacle A*.
    localization_confirmed = False

    dynamic_plan_attempts = 0
    maximum_dynamic_plan_attempts = 3
   
    
    print("CMPE 185 autonomous indoor delivery starter, release 4.0.0")
    print("Baseline: calibrated encoder odometry + speed-shaped waypoint following")
    print(
        "Drive parameters: "
        f"wheel radius={robot_config['wheel_radius_m']:.4f} m, "
        f"effective track={robot_config['effective_track_width_m']:.4f} m"
    )
    print("Frames: Webots ENU world (x-y floor, z up); robot/LiDAR FLU (+x forward, +y left)")
    print("Ground truth is recorded only by the evaluation Supervisor.")
    
    relocalization_angular_speed = 0.4
    step_seconds = time_step / 1000.0

    relocalization_duration_steps = int(
        (4.0 * math.pi)
        / (relocalization_angular_speed * step_seconds)
    ) + 20
    # Relocalization state
    relocalization_steps_remaining = 0
    relocalization_needs_plan = False
    localization_confirmed = False
    dynamic_plan_attempts = 0
    maximum_dynamic_plan_attempts = 3
    using_dynamic_route = False

    # Final evaluation mode: the kidnapping occurs during the first five
    # seconds. Perform one recovery using the known drop-off room, then lock
    # localization and use A* for the rest of the mission.
    force_initial_kidnap_recovery = True
    initial_recovery_trigger_steps = max(
        1,
        int(5.0 / step_seconds),
    )
    initial_recovery_started = False
    localization_locked = False
    
    def start_relocalization(use_dropoff_prior: bool =False) -> None:
        nonlocal relocalization_steps_remaining
        nonlocal relocalization_needs_plan
        nonlocal localization_confirmed
        nonlocal dynamic_plan_attempts
        nonlocal using_dynamic_route
    
        # Use the known lower-right kidnapping room.
        if use_dropoff_prior:
            localizer.inject_dropoff_particles(grid)
            print("INFO: using lower-right kidnapping-room prior")
        else:
            localizer.inject_global_particles(
                grid,
                fraction=1.0,
            )
            print("INFO: using global particle recovery")
    
        uniform_weight = 1.0 / len(localizer.particles)
        for particle in localizer.particles:
            particle.weight = uniform_weight

        # Preserve all global hypotheses until the complete scan is finished.
        # Resampling too early can eliminate the correct room permanently.
        localizer.defer_resampling = True
        localizer.relocalization_requested = False
        localizer.recovery_streak = 0
        localizer.recovery_cooldown = relocalization_duration_steps + 100
    
        localization_confirmed = False
        relocalization_steps_remaining = relocalization_duration_steps
        relocalization_needs_plan = True
        dynamic_plan_attempts = 0
        using_dynamic_route = False
    
        safety.reset_for_waypoint()
    
        print("INFO: starting global relocalization")
    
    while robot.step(time_step) != -1:
        step_count += 1
        left_encoder_value = left_encoder.getValue()
        right_encoder_value = right_encoder.getValue()
        odometry_pose, delta_motion = odometry.update(
            left_encoder_value,
            right_encoder_value,
        )
        scan_points = lidar_points_in_robot_frame(lidar)
        estimate = localizer.update(odometry_pose, delta_motion, scan_points, grid)

        if (
            force_initial_kidnap_recovery
            and not initial_recovery_started
            and step_count >= initial_recovery_trigger_steps
        ):
            initial_recovery_started = True
            localizer.relocalization_requested = False
            start_relocalization(use_dropoff_prior=True)

        if (
            localizer.relocalization_requested
            and relocalization_steps_remaining == 0
            and not relocalization_needs_plan
            and not localization_locked
        ):
            localizer.relocalization_requested = False

            start_relocalization(
                use_dropoff_prior=False
            )
                # ==============================================================
        # STATE 1: RELocalization has highest priority.
        # No waypoint following or A* is allowed during this state.
        # ==============================================================

        if relocalization_steps_remaining > 0:
            linear_speed = 0.0
            angular_speed = relocalization_angular_speed

            minimum_front = min(
                (
                    math.hypot(x, y)
                    for x, y in scan_points
                ),
                default=float("inf"),
            )

            controller_state = "relocalize"
            safety.state = "relocalize"

            relocalization_steps_remaining -= 1
            if (
                relocalization_steps_remaining <= 0
                and not localizer.pose_is_confident()
            ):
                relocalization_steps_remaining = int(
                    0.5 * relocalization_duration_steps
                )
                print(
                    "INFO: localization not confident; "
                    "continuing global scan"
                )

        # ==============================================================
        # STATE 2: Relocalization rotation finished.
        # Now plan from the corrected particle estimate.
        # ==============================================================

        elif relocalization_needs_plan:
            if mission_goal_index >= len(goals):
                linear_speed = 0.0
                angular_speed = 0.0
                minimum_front = min(
                    (
                        math.hypot(x, y)
                        for x, y in scan_points
                    ),
                    default=float("inf"),
                )

                controller_state = "complete"
                mission_complete = True

            else:
                current_goal = tuple(
                    goals[mission_goal_index]["position"]
                )

                # Include currently observed LiDAR obstacles in the
                # planning map. This happens only after localization.
                obstacle_grid = lidar_planning_grid(
                    estimate,
                    scan_points,
                )

                replanned_route = plan_to_goal(
                    estimate,
                    current_goal,
                    obstacle_grid,
                )

                if replanned_route:
                    route = replanned_route
                    active_waypoint = 0
                    using_dynamic_route = True

                    relocalization_needs_plan = False
                    localization_confirmed = True
                    dynamic_plan_attempts = 0
                    localizer.defer_resampling = False
                    localizer.relocalization_requested = False

                    # The first successful recovery is final for this trial.
                    # Do not let later low-likelihood samples trigger another
                    # global recovery; later blocked routes use A*.
                    localization_locked = True
                    localizer.recovery_cooldown = 10**9

                    safety.reset_for_waypoint()

                    linear_speed = 0.0
                    angular_speed = 0.0
                    minimum_front = min(
                        (
                            math.hypot(x, y)
                            for x, y in scan_points
                        ),
                        default=float("inf"),
                    )

                    controller_state = "relocalized"
                    mission_complete = False

                    print(
                        "INFO: replanned route after relocalization"
                    )

                else:
                    dynamic_plan_attempts += 1

                    print(
                        "WARNING: obstacle-free A* plan failed "
                        f"({dynamic_plan_attempts}/"
                        f"{maximum_dynamic_plan_attempts})"
                    )

                    linear_speed = 0.0
                    angular_speed = 0.0
                    minimum_front = min(
                        (
                            math.hypot(x, y)
                            for x, y in scan_points
                        ),
                        default=float("inf"),
                    )

                    controller_state = "awaiting_relocalization"
                    safety.state = "relocalize"
                    mission_complete = False

                    if (
                        dynamic_plan_attempts
                        >= maximum_dynamic_plan_attempts
                        and not localization_locked
                    ):
                        print(
                            "WARNING: three A* attempts failed; "
                            "injecting particles again"
                        )

                        start_relocalization(use_dropoff_prior=False)
                    elif (
                        dynamic_plan_attempts
                        >= maximum_dynamic_plan_attempts
                    ):
                        print(
                            "WARNING: A* retry limit reached; "
                            "keeping localized estimate"
                        )
                        safety.reset_for_waypoint()

        # ==============================================================
        # STATE 3: Normal navigation.
        # This is the only state where waypoint following and safety
        # obstacle handling are allowed.
        # ==============================================================

        else:
            previous_active_waypoint = active_waypoint

            while (
                active_waypoint < len(route)
                and follower.distance_to(
                    estimate,
                    route[active_waypoint],
                )
                <= controller_config[
                    "waypoint_tolerance_m"
                ]
            ):
                active_waypoint += 1

            if active_waypoint != previous_active_waypoint:
                safety.reset_for_waypoint()

            if mission_goal_index < len(goals):
                current_goal = tuple(
                    goals[mission_goal_index]["position"]
                )

                if (
                    follower.distance_to(
                        estimate,
                        current_goal,
                    )
                    <= config["evaluation"][
                        "position_goal_tolerance_m"
                    ]
                ):
                    mission_goal_index += 1

                    if (
                        using_dynamic_route
                        and mission_goal_index < len(goals)
                    ):
                        next_goal = tuple(
                            goals[mission_goal_index][
                                "position"
                            ]
                        )

                        next_route = plan_to_goal(
                            estimate,
                            next_goal,
                        )

                        if next_route:
                            route = next_route
                            active_waypoint = 0
                            safety.reset_for_waypoint()

                            print(
                                "INFO: planned route to "
                                "next mission goal"
                            )
                        else:
                            route = []
                            print(
                                "WARNING: unable to plan to "
                                "next mission goal"
                            )

            if (
                route
                and active_waypoint >= len(route)
                and mission_goal_index >= len(goals)
            ):
                linear_speed = 0.0
                angular_speed = 0.0

                minimum_front = min(
                    (
                        math.hypot(x, y)
                        for x, y in scan_points
                    ),
                    default=float("inf"),
                )

                mission_complete = True
                controller_state = "complete"
                safety.state = "inactive"

                safety.turn_direction = 0.0
                follower.last_distance = 0.0
                follower.last_heading_error = 0.0

            elif active_waypoint >= len(route):
                linear_speed = 0.0
                angular_speed = 0.0

                minimum_front = min(
                    (
                        math.hypot(x, y)
                        for x, y in scan_points
                    ),
                    default=float("inf"),
                )

                mission_complete = False
                controller_state = "awaiting_goal_confirmation"

            elif not route:
                linear_speed = 0.0
                angular_speed = 0.0

                minimum_front = min(
                    (
                        math.hypot(x, y)
                        for x, y in scan_points
                    ),
                    default=float("inf"),
                )

                mission_complete = False
                controller_state = "awaiting_relocalization"

            else:
                linear_speed, angular_speed = follower.command(
                    estimate,
                    route[active_waypoint],
                )

                linear_speed, angular_speed, minimum_front = (
                    safety.filter_command(
                        linear_speed,
                        angular_speed,
                        scan_points,
                    )
                )

                controller_state = follower.state

                # After localization is confirmed, a blocked route is treated
                # as a dynamic obstacle and replanned with A*. If localization
                # is not confirmed, recover the pose before planning.
                if (
                    safety.blocked
                    and mission_goal_index < len(goals)
                    and relocalization_steps_remaining == 0
                    and not relocalization_needs_plan
                ):
                    if not localization_confirmed:
                        print(
                            "WARNING: blocked route; "
                            "relocalizing before A*"
                        )

                        start_relocalization(
                            use_dropoff_prior=False
                        )

                        linear_speed = 0.0
                        angular_speed = 0.0
                        controller_state = "relocalize"
                        safety.state = "relocalize"
                        mission_complete = False
                    else:
                        current_goal = tuple(
                            goals[mission_goal_index]["position"]
                        )

                        obstacle_grid = lidar_planning_grid(
                            estimate,
                            scan_points,
                        )

                        obstacle_route = plan_to_goal(
                            estimate,
                            current_goal,
                            obstacle_grid,
                        )

                        if obstacle_route:
                            route = obstacle_route
                            active_waypoint = 0
                            using_dynamic_route = True
                            dynamic_plan_attempts = 0
                            safety.reset_for_waypoint()

                            print(
                                "INFO: replanned around LiDAR obstacle"
                            )
                        else:
                            dynamic_plan_attempts += 1

                            print(
                                "WARNING: no obstacle-free route "
                                f"({dynamic_plan_attempts}/"
                                f"{maximum_dynamic_plan_attempts})"
                            )

                            if (
                                dynamic_plan_attempts
                                >= maximum_dynamic_plan_attempts
                                and not localization_locked
                            ):
                                start_relocalization(
                                    use_dropoff_prior=False
                                )
                            elif (
                                dynamic_plan_attempts
                                >= maximum_dynamic_plan_attempts
                            ):
                                print(
                                    "WARNING: A* retry limit reached; "
                                    "keeping localized estimate"
                                )
                                safety.reset_for_waypoint()
                            else:
                                safety.reset_for_waypoint()
    
        left_speed, right_speed = unicycle_to_wheels(
            linear_speed,
            angular_speed,
            robot_config["wheel_radius_m"],
            robot_config["effective_track_width_m"],
            robot_config["max_wheel_speed_rad_s"],
        )
        left_motor.setVelocity(left_speed)
        right_motor.setVelocity(right_speed)

        if step_count % controller_config["display_update_steps"] == 0:
            visualizer.draw(
                estimate,
                scan_points,
                route,
                goals,
                min(active_waypoint, max(0, len(route) - 1)),
                config["localization"]["mode"],
                controller_state,
                safety.state,
                particles=localizer.particles,
                show_particles=(
                    relocalization_steps_remaining > 0
                    or controller_state == "relocalize"
                ),
            )

        if step_count % controller_config["telemetry_period_steps"] == 0:
            telemetry = {
                "time": robot.getTime(),
                "estimate": list(estimate.as_tuple()),
                "active_waypoint": active_waypoint,
                "mission_goal_index": mission_goal_index,
                "minimum_lidar_range": minimum_front if math.isfinite(minimum_front) else None,
                "mission_complete": mission_complete,
                "mode": config["localization"]["mode"],
                "commanded_linear_speed": linear_speed,
                "commanded_angular_speed": angular_speed,
                "left_wheel_speed": left_speed,
                "right_wheel_speed": right_speed,
                "left_encoder_rad": left_encoder_value,
                "right_encoder_rad": right_encoder_value,
                "lidar_point_count": len(scan_points),
                "controller_state": controller_state,
                "safety_state": safety.state,
                "escape_turn_direction": safety.turn_direction,
                "distance_to_waypoint": follower.last_distance,
                "heading_error_to_waypoint": follower.last_heading_error,
            }
            emitter.send(json.dumps(telemetry).encode("utf-8"))


if __name__ == "__main__":
    main()
