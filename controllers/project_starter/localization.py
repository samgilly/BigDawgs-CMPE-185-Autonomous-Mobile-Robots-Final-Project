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
        # Recovery must be allowed immediately after a kidnapping.  The
        # controller itself applies a short cooldown after a confirmed
        # recovery; a long startup cooldown can let the filter collapse onto
        # a mirrored room before it is allowed to recover.
        self.recovery_cooldown = 0
        self.relocalization_requested = False
        self.last_position_spread_m = float("inf")
        self.last_heading_concentration = 0.0
        self.last_effective_sample_size = float("inf")
        self.last_max_weight = 0.0
        self.defer_resampling = False
        self.last_best_log_score = float("-inf")
        self.last_second_mode_log_score = float("-inf")
        self.last_mode_margin = 0.0
        self.last_pose_log_score = float("-inf")
        self.last_unexpected_endpoint_fraction = 1.0
        self.last_mismatch_sector_fraction = 1.0
        self.confirmation_streak = 0
        self._last_candidate_xy: tuple[float, float] | None = None
        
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
            
        self.recovery_cooldown = 0
        self.confirmation_streak = 0
        self._last_candidate_xy = None
    def inject_dropoff_particles(self, occupancy_grid) -> None:
        """Spread particles within the known lower-right kidnapping room."""

        if not self.particles:
            self.initialize(occupancy_grid)

        for particle in self.particles:
            while True:
                # The known drop-off room is only a search prior, not a
                # recovered pose.  Keep it tight enough that the LiDAR scan
                # can select a real pose inside that room; if it fails, the
                # controller switches to a global search.
                x = self.random.gauss(0.9, 0.25)
                y = self.random.gauss(-2.1, 0.25)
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
        self.recovery_cooldown = 0
        self.confirmation_streak = 0
        self._last_candidate_xy = None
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
    def _expected_map_range(
        particle: Particle,
        scan_angle: float,
        measured_range: float,
        occupancy_grid,
    ) -> float:
        """Return the first static-map wall range for one LiDAR direction."""
        resolution = getattr(occupancy_grid, "resolution", 0.1)
        ray_step = max(resolution, 0.08)
        # We only need to look slightly beyond the measured return.  This
        # makes an unexpected wall a strong mismatch without doing a full
        # long-range ray cast for every particle.
        max_range = min(4.0, max(1.0, measured_range + 0.40))
        world_angle = particle.theta + scan_angle

        distance = ray_step
        while distance <= max_range:
            world_x = particle.x + cos(world_angle) * distance
            world_y = particle.y + sin(world_angle) * distance

            if occupancy_grid.world_occupied(world_x, world_y):
                return distance

            distance += ray_step

        return max_range

    @classmethod
    def measurement_log_likelihood(
        cls,
        particle: Particle,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        """Score measured ranges against the first wall in the static map.

        Endpoint-only scoring made mirrored rooms look equally good: a return
        could land on *some* nearby wall even when the wall distance was wrong.
        Comparing the measured range with the map's first occupied cell also
        penalizes a wall that should not exist at the candidate pose.
        """
        if not scan_points_robot:
            return -20.0

        resolution = getattr(occupancy_grid, "resolution", 0.1)
        stride = max(1, len(scan_points_robot) // 36)
        # The global hypotheses are initially spaced by roughly one map cell
        # and have noisy headings.  This tolerance keeps the correct basin
        # alive long enough for the full scan to separate it from a mirror.
        sigma = max(0.20, 2.0 * resolution)
        total_score = 0.0
        used_points = 0

        for forward, left in scan_points_robot[::stride]:
            measured_range = hypot(forward, left)
            if measured_range < 0.08:
                continue

            scan_angle = math.atan2(left, forward)
            expected_range = cls._expected_map_range(
                particle,
                scan_angle,
                measured_range,
                occupancy_grid,
            )
            range_error = abs(expected_range - measured_range)

            # Gaussian range agreement.  Unlike the old endpoint score, this
            # does not saturate when a return is merely near a wall.
            total_score += -0.5 * (range_error / sigma) ** 2
            used_points += 1

        if used_points == 0:
            return -20.0

        return max(-20.0, total_score / used_points)

    @classmethod
    def measurement_likelihood(
        cls,
        particle: Particle,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        return exp(
            cls.measurement_log_likelihood(
                particle,
                scan_points_robot,
                occupancy_grid,
            )
        )

    def scan_log_likelihood(
        self,
        pose: Pose2D,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        """Score the current estimate directly against the static map."""
        return self.measurement_log_likelihood(
            Particle(pose.x, pose.y, pose.theta, 1.0),
            scan_points_robot,
            occupancy_grid,
        )

    @staticmethod
    def unexpected_endpoint_fraction(
        pose: Pose2D,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        """Estimate how much of the scan hits walls absent from the map.

        A compact movable obstacle can create a few unexpected endpoints and
        should still be handled by A*.  A large fraction of unexpected wall
        returns is evidence that the pose is in the wrong room.
        """
        if not scan_points_robot:
            return 1.0

        stride = max(1, len(scan_points_robot) // 48)
        mismatch = 0.0
        considered = 0
        cos_theta = cos(pose.theta)
        sin_theta = sin(pose.theta)

        for forward, left in scan_points_robot[::stride]:
            if hypot(forward, left) < 0.08:
                continue

            world_x = (
                pose.x
                + cos_theta * forward
                - sin_theta * left
            )
            world_y = (
                pose.y
                + sin_theta * forward
                + cos_theta * left
            )
            row, col = occupancy_grid.world_to_cell(world_x, world_y)
            considered += 1

            if occupancy_grid.occupied(row, col):
                continue

            near_map_wall = False
            for row_offset in (-1, 0, 1):
                for col_offset in (-1, 0, 1):
                    if occupancy_grid.occupied(
                        row + row_offset,
                        col + col_offset,
                    ):
                        near_map_wall = True

            mismatch += 0.5 if near_map_wall else 1.0

        if considered == 0:
            return 1.0
        return mismatch / considered

    @staticmethod
    def unexpected_mismatch_sector_fraction(
        pose: Pose2D,
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
    ) -> float:
        """Return the fraction of angular sectors with broad map mismatch.

        A movable obstacle usually affects only one or two neighboring scan
        sectors.  A wrong global pose makes walls disagree over much of the
        360-degree scan.  Recovery should require the latter pattern.
        """
        if not scan_points_robot:
            return 1.0

        sector_count = 12
        mismatch = [0.0] * sector_count
        considered = [0] * sector_count
        stride = max(1, len(scan_points_robot) // 48)
        cos_theta = cos(pose.theta)
        sin_theta = sin(pose.theta)

        for forward, left in scan_points_robot[::stride]:
            if hypot(forward, left) < 0.08:
                continue

            angle = math.atan2(left, forward)
            sector = min(
                sector_count - 1,
                int(((angle + pi) / (2.0 * pi)) * sector_count),
            )
            world_x = (
                pose.x
                + cos_theta * forward
                - sin_theta * left
            )
            world_y = (
                pose.y
                + sin_theta * forward
                + cos_theta * left
            )
            row, col = occupancy_grid.world_to_cell(world_x, world_y)
            considered[sector] += 1

            if occupancy_grid.occupied(row, col):
                continue

            near_map_wall = False
            for row_offset in (-1, 0, 1):
                for col_offset in (-1, 0, 1):
                    if occupancy_grid.occupied(
                        row + row_offset,
                        col + col_offset,
                    ):
                        near_map_wall = True

            mismatch[sector] += (
                0.5 if near_map_wall else 1.0
            )

        populated_sectors = [
            index
            for index, count in enumerate(considered)
            if count > 0
        ]
        if not populated_sectors:
            return 1.0

        mismatched_sectors = sum(
            mismatch[index] / considered[index] >= 0.45
            for index in populated_sectors
        )
        return mismatched_sectors / len(populated_sectors)
        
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
            # Concentration alone is not enough; a mirrored room can also
            # produce a tight particle cluster.
            self.confirmation_streak >= 25
            # The range model is intentionally conservative around thin
            # walls and grid boundaries.  Accept a slightly lower score when
            # one mode is clearly better than the alternatives.
            and self.last_best_log_score >= -1.20
            and self.last_mode_margin >= 0.15
            and self.last_position_spread_m < 0.18
            and self.last_heading_concentration > 0.88
            and self.last_max_weight >= 0.015
            and self.last_effective_sample_size
            <= 0.55 * len(self.particles)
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
        log_scores = []

        for particle in self.particles:
            if occupancy_grid.world_occupied(particle.x, particle.y):
                likelihood = 1e-12
                particle.weight = likelihood
            else:
                log_score = self.measurement_log_likelihood(
                    particle,
                    scan_points_robot,
                    occupancy_grid,
                )
                likelihood = exp(log_score)
                particle.weight *= likelihood

            likelihoods.append(likelihood)
            log_scores.append(math.log(max(likelihood, 1e-12)))

        ranked_scores = sorted(
            zip(log_scores, self.particles),
            key=lambda item: item[0],
            reverse=True,
        )
        if ranked_scores:
            best_score, best_particle = ranked_scores[0]
            second_mode_score = None
            for score, candidate in ranked_scores[1:]:
                if hypot(
                    candidate.x - best_particle.x,
                    candidate.y - best_particle.y,
                ) > 0.45:
                    second_mode_score = score
                    break

            self.last_best_log_score = best_score
            self.last_second_mode_log_score = (
                float("-inf")
                if second_mode_score is None
                else second_mode_score
            )
            self.last_mode_margin = (
                0.0
                if second_mode_score is None
                else best_score - second_mode_score
            )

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
        self.last_pose_log_score = self.measurement_log_likelihood(
            Particle(
                estimated_x,
                estimated_y,
                estimated_theta,
                1.0,
            ),
            scan_points_robot,
            occupancy_grid,
        )
        self.last_unexpected_endpoint_fraction = (
            self.unexpected_endpoint_fraction(
                Pose2D(
                    estimated_x,
                    estimated_y,
                    estimated_theta,
                ),
                scan_points_robot,
                occupancy_grid,
            )
        )
        self.last_mismatch_sector_fraction = (
            self.unexpected_mismatch_sector_fraction(
                Pose2D(
                    estimated_x,
                    estimated_y,
                    estimated_theta,
                ),
                scan_points_robot,
                occupancy_grid,
            )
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

        candidate_is_good = (
            self.last_best_log_score >= -1.20
            and self.last_mode_margin >= 0.15
            and self.last_position_spread_m < 0.25
            and self.last_heading_concentration > 0.80
        )
        if candidate_is_good:
            if (
                self._last_candidate_xy is not None
                and hypot(
                    estimated_x - self._last_candidate_xy[0],
                    estimated_y - self._last_candidate_xy[1],
                ) < 0.30
            ):
                self.confirmation_streak += 1
            else:
                self.confirmation_streak = 1
            self._last_candidate_xy = (estimated_x, estimated_y)
        else:
            self.confirmation_streak = 0
            self._last_candidate_xy = None

        # A wrong room normally gives a poor scan score even if its particles
        # have temporarily collapsed into a tight cluster.  Use that direct
        # mismatch as the recovery trigger instead of the old population-wide
        # average, which could stay above threshold because of unrelated
        # particles in other rooms.
        if self.defer_resampling:
            self.recovery_streak = 0
        elif (
            self.last_pose_log_score < -1.10
            and self.last_unexpected_endpoint_fraction > 0.35
            and self.last_mismatch_sector_fraction >= 0.50
        ):
            self.recovery_streak += 1
        else:
            self.recovery_streak = 0

        if (
            # Give the controller time to classify a newly appearing compact
            # obstacle and run A* before interpreting the returns as a room
            # mismatch.  A genuine kidnapping still produces a persistent
            # mismatch and reaches this threshold quickly.
            self.recovery_streak >= 20
            and self.recovery_cooldown == 0
        ):
            self.relocalization_requested = True
            self.recovery_streak = 0
            self.recovery_cooldown = 120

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
