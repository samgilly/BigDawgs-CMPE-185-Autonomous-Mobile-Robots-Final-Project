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
            return 1.0
    
        hits = 0
        valid_points = 0
    
        # Use at most about 48 LiDAR points for efficiency.
        stride = max(1, len(scan_points_robot) // 48)
    
        for forward, left in scan_points_robot[::stride]:
            # Transform the LiDAR point from robot coordinates into world coordinates.
            world_x = (
                particle.x
                + cos(particle.theta) * forward
                - sin(particle.theta) * left
            )
    
            world_y = (
                particle.y
                + sin(particle.theta) * forward
                + cos(particle.theta) * left
            )
    
            row, col = occupancy_grid.world_to_cell(world_x, world_y)
    
            if not occupancy_grid.in_bounds(row, col):
                continue
    
            valid_points += 1
    
            if occupancy_grid.occupied(row, col):
                hits += 1
    
        if valid_points == 0:
            return 1e-12
    
        hit_ratio = hits / valid_points
    
        # Higher likelihood means more scan endpoints agree with map obstacles.
        return exp(6.0 * hit_ratio - 5.0)
        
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
        for particle in self.particles:
            if occupancy_grid.world_occupied(particle.x, particle.y):
                particle.weight = 1e-12
            else:
                likelihood = self.measurement_likelihood(
                    particle,
                    scan_points_robot,
                    occupancy_grid,
                )
                particle.weight *= likelihood
    
        # 3. Normalize weights once, after all particles are updated
        total_weight = sum(
            particle.weight for particle in self.particles
        )
        
        if total_weight <= 1e-12:
            # If all particles receive effectively zero weight,
            # retain a safe uniform belief and use odometry temporarily.
            uniform_weight = 1.0 / len(self.particles)
        
            for particle in self.particles:
                particle.weight = uniform_weight
        
            return Pose2D(
                odometry_pose.x,
                odometry_pose.y,
                odometry_pose.theta,
            )
        
        for particle in self.particles:
            particle.weight /= total_weight
        
        effective_size = self.effective_sample_size()

        if effective_size < 0.5 * len(self.particles):
            self.resample_particles()
            
        # 4. Weighted position estimate
        estimated_x = sum(
            particle.weight * particle.x
            for particle in self.particles
        )
        
        estimated_y = sum(
            particle.weight * particle.y
            for particle in self.particles
        )
        
        # 5. Circular weighted heading estimate
        cosine_heading = sum(
            particle.weight * cos(particle.theta)
            for particle in self.particles
        )
        
        sine_heading = sum(
            particle.weight * sin(particle.theta)
            for particle in self.particles
        )
        
        estimated_theta = math.atan2(
            sine_heading,
            cosine_heading,
        )
        
        # 6. Return the LiDAR-corrected particle-filter estimate
        return Pose2D(
            estimated_x,
            estimated_y,
            estimated_theta,
        )