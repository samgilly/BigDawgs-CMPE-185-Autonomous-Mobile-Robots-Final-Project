"""Localization interface and student implementation scaffold."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from odometry import Pose2D,wrap_angle

from math import cos, exp, hypot, inf, pi, sin

import math


@dataclass
class Particle:
    x: float
    y: float
    theta: float
    weight: float


class StudentLocalizer:
    """Replace the odometry pass-through with Monte Carlo Localization.

    The runnable baseline returns the odometry pose. The class already defines
    the data flow that the main controller expects, so teams can implement the
    particle-filter stages without rewriting the Webots device code.
    """

    def __init__(self, initial_pose: tuple[float, float, float], particle_count: int = 300) -> None:
        self.initial_pose = initial_pose
        self.particle_count = particle_count
        self.random = Random(185)
        self.particles: list[Particle] = []
        self.recovery_streak = 0
        self.recovery_cooldown = 600
        self.relocalization_requested = False
        self.last_position_spread_m = float("inf")
        self.last_heading_concentration = 0.0
        self.last_effective_sample_size = float("inf")
        self.last_max_weight = 0.0
        self.defer_resampling = False
        
    def inject_global_particles(self, occupancy_grid, fraction=0.25):
        count = int(fraction * len(self.particles))
    
        for index in range(count):
            while True:
                row = self.random.randrange(occupancy_grid.height)
                col = self.random.randrange(occupancy_grid.width)
                x, y = occupancy_grid.cell_to_world(row, col)
    
                if not occupancy_grid.world_occupied(x, y):
                    break
    
            particle = self.particles[-(index + 1)]
            particle.x = x
            particle.y = y
            particle.theta = self.random.uniform(-pi, pi)
            particle.weight = 1.0 / len(self.particles)
            
        self.recovery_cooldown = 600
    def inject_dropoff_particles(self, occupancy_grid) -> None:
        """Spread particles within the known lower-right kidnapping room."""

        if not self.particles:
            self.initialize(occupancy_grid)

        for particle in self.particles:
            while True:
                # Known kidnapping pose is approximately (0.9, -2.1).
                x = self.random.gauss(0.9, 0.20)
                y = self.random.gauss(-2.1, 0.20)
                theta = self.random.uniform(-pi, pi)

                # Lower-right room bounds.
                if (
                    0.10 < x < 3.80
                    and -2.85 < y < -0.70
                    and not occupancy_grid.world_occupied(x, y)
                ):
                    break

            particle.x = x
            particle.y = y
            particle.theta = theta
            particle.weight = 1.0 / len(self.particles)
    def initialize(self, occupancy_grid) -> None:
        """Initialize particles over a region or the free space.

        STUDENT TODO:
        1. Select an initial belief for each required test scenario.
        2. Reject particles that fall in occupied cells.
        3. Give valid particles normalized weights.
        """
        self.particles = []
        x0, y0, theta0 = self.initial_pose

        while len(self.particles) < self.particle_count:
            # Most particles represent the known initial region.
            if len(self.particles) < int(0.8 * self.particle_count):
                x = self.random.gauss(x0, 0.20)
                y = self.random.gauss(y0, 0.20)
                theta = self.random.gauss(theta0, 0.25)
            else:
                # A smaller global component supports uncertain-start recovery.
                row = self.random.randrange(occupancy_grid.height)
                col = self.random.randrange(occupancy_grid.width)
                x, y = occupancy_grid.cell_to_world(row, col)
                theta = self.random.uniform(-pi, pi)
        
            if not occupancy_grid.world_occupied(x, y):
                self.particles.append(
                    Particle(
                        x=x,
                        y=y,
                        theta=theta,
                        weight=1.0 / self.particle_count,
                    )
                )
    @staticmethod
    def measurement_likelihood(
        particle: Particle,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        if not scan_points_robot:
            return 1e-12

        resolution = getattr(occupancy_grid, "resolution", 0.1)
        # Use more endpoints so small asymmetric landmarks affect the score.
        stride = max(1, len(scan_points_robot) // 48)

        total_score = 0.0
        used_points = 0

        for forward, left in scan_points_robot[::stride]:
            measured_range = hypot(forward, left)

            if measured_range < 0.05:
                continue

            cos_theta = cos(particle.theta)
            sin_theta = sin(particle.theta)

            endpoint_x = (
                particle.x
                + cos_theta * forward
                - sin_theta * left
            )
            endpoint_y = (
                particle.y
                + sin_theta * forward
                + cos_theta * left
            )

            endpoint_row, endpoint_col = occupancy_grid.world_to_cell(
                endpoint_x,
                endpoint_y,
            )

            if not occupancy_grid.in_bounds(
                endpoint_row,
                endpoint_col,
            ):
                total_score -= 3.0
                continue

            used_points += 1

            # Allow a one-cell tolerance for map/LiDAR discretization.
            endpoint_hit = False

            for row_offset in (-1, 0, 1):
                for col_offset in (-1, 0, 1):
                    row = endpoint_row + row_offset
                    col = endpoint_col + col_offset

                    if occupancy_grid.occupied(row, col):
                        endpoint_hit = True

            # Check that the ray was unobstructed before reaching its endpoint.
            ray_steps = min(
                16,
                max(2, int(measured_range / (2.0 * resolution))),
            )

            free_count = 0

            for step in range(1, ray_steps + 1):
                fraction = step / (ray_steps + 1)

                sample_forward = fraction * forward
                sample_left = fraction * left

                sample_x = (
                    particle.x
                    + cos_theta * sample_forward
                    - sin_theta * sample_left
                )
                sample_y = (
                    particle.y
                    + sin_theta * sample_forward
                    + cos_theta * sample_left
                )

                sample_row, sample_col = occupancy_grid.world_to_cell(
                    sample_x,
                    sample_y,
                )

                if not occupancy_grid.occupied(
                    sample_row,
                    sample_col,
                ):
                    free_count += 1

            free_ratio = free_count / ray_steps
            endpoint_score = 1.0 if endpoint_hit else 0.0

            # Endpoint agreement is the important global-localization cue.
            # Penalize a pose whose scan endpoints land in open space.
            agreement = (
                0.85 * endpoint_score
                + 0.15 * free_ratio
            )

            total_score += 8.0 * (agreement - 0.5)

        if used_points == 0:
            return 1e-12

        average_score = total_score / used_points
        average_score = max(-12.0, min(3.0, average_score))

        return exp(average_score)
        
    def effective_sample_size(self) -> float:
        """Measure how concentrated the particle weights are."""
        weight_squared_sum = sum(
            particle.weight ** 2
            for particle in self.particles
        )
    
        if weight_squared_sum <= 1e-12:
            return 0.0
    
        return 1.0 / weight_squared_sum
    
    
    def resample_particles(self) -> None:
        """Systematic resampling of the particle set."""
        particle_count = len(self.particles)
    
        cumulative_weights = []
        cumulative = 0.0
    
        for particle in self.particles:
            cumulative += particle.weight
            cumulative_weights.append(cumulative)
    
        new_particles = []
        spacing = 1.0 / particle_count
        offset = self.random.uniform(0.0, spacing)
    
        index = 0
    
        for sample_index in range(particle_count):
            target = offset + sample_index * spacing
    
            while (
                index < particle_count - 1
                and target > cumulative_weights[index]
            ):
                index += 1
    
            selected = self.particles[index]
    
            new_particles.append(
                Particle(
                    x=selected.x,
                    y=selected.y,
                    theta=selected.theta,
                    weight=1.0 / particle_count,
                )
            )
    
        self.particles = new_particles
    def pose_is_confident(self) -> bool:
        return (
            self.last_position_spread_m < 0.20
            and self.last_heading_concentration > 0.85
            and self.last_max_weight >= 0.02
            and self.last_effective_sample_size
            <= 0.35 * len(self.particles)
        )
    def update(
        self,
        odometry_pose: Pose2D,
        delta_motion: tuple[float, float],
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> Pose2D:
        """Apply the motion model and LiDAR measurement update."""
    
        if not self.particles:
            self.initialize(occupancy_grid)
        
        if self.recovery_cooldown > 0:
            self.recovery_cooldown -= 1
            self.recovery_streak = 0
    
        distance, heading_change = delta_motion
    
        # 1. Motion update
   
        for particle in self.particles:
            noisy_distance = distance + self.random.gauss(
                0.0,
                0.005 + 0.03 * abs(distance),
            )
    
            noisy_heading_change = heading_change + self.random.gauss(
                0.0,
                0.005 + 0.03 * abs(heading_change),
            )
    
            midpoint_heading = particle.theta + 0.5 * noisy_heading_change
    
            particle.x += noisy_distance * cos(midpoint_heading)
            particle.y += noisy_distance * sin(midpoint_heading)
            particle.theta = wrap_angle(
                particle.theta + noisy_heading_change
            )
    
        # 2. LiDAR measurement update
        likelihoods = []

        for particle in self.particles:
            if occupancy_grid.world_occupied(particle.x, particle.y):
                likelihood = 1e-12
                particle.weight = likelihood
            else:
                likelihood = self.measurement_likelihood(
                    particle,
                    scan_points_robot,
                    occupancy_grid,
                )
                particle.weight *= likelihood

            likelihoods.append(likelihood)

        # Evaluate recovery only after every particle was scored.
        average_likelihood = sum(likelihoods) / len(likelihoods)

        if average_likelihood < 0.01:
            self.recovery_streak += 1
        else:
            self.recovery_streak = 0

        if (
            self.recovery_streak >= 5
            and self.recovery_cooldown == 0
        ):
            # Ask the controller to begin active relocalization.
            self.relocalization_requested = True
            self.recovery_streak = 0
            self.recovery_cooldown = 600
                
        # 3. Normalize weights once, after all particles are updated
        total_weight = sum(
            particle.weight for particle in self.particles
        )
        
        if total_weight <= 1e-12:
            # Recover with a uniform particle belief, then continue
            # using the particle estimate instead of returning odometry.
            uniform_weight = 1.0 / len(self.particles)

            for particle in self.particles:
                particle.weight = uniform_weight
            
        else:
            for particle in self.particles:
                particle.weight /= total_weight
        estimated_x = sum(
            particle.weight * particle.x
            for particle in self.particles
        )
        
        estimated_y = sum(
            particle.weight * particle.y
            for particle in self.particles
        )
        cosine_heading = sum(
            particle.weight * math.cos(particle.theta)
            for particle in self.particles
        )
        sine_heading = sum(
            particle.weight * math.sin(particle.theta)
            for particle in self.particles
        )
        estimated_theta = math.atan2(
            sine_heading,
            cosine_heading,
        )
        self.last_position_spread_m = math.sqrt(
            sum(
                particle.weight
                * (
                    (particle.x - estimated_x) ** 2
                    + (particle.y - estimated_y) ** 2
                )
                for particle in self.particles
            )
        )

        self.last_heading_concentration = math.hypot(
            cosine_heading,
            sine_heading,
        )
        
        effective_size = self.effective_sample_size()
        self.last_effective_sample_size = effective_size
        self.last_max_weight = max(
            (particle.weight for particle in self.particles),
            default=0.0,
        )

        if (
            effective_size < 0.5 * len(self.particles)
            and not self.defer_resampling
        ):
            self.resample_particles()
        
        # 6. Return the LiDAR-corrected particle-filter estimate
        return Pose2D(
            estimated_x,
            estimated_y,
            estimated_theta,
        )
