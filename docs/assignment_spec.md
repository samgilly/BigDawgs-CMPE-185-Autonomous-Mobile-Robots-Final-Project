# CMPE 185 Autonomous Indoor Delivery

## Mission

Program the supplied e-puck to complete an indoor delivery mission in Webots.
The robot must visit delivery locations A, B, and C in order, return HOME, and
respond when an unexpected obstacle blocks its route.

## Required technical work

1. Validate the supplied odometry and waypoint-following baseline.
2. Implement LiDAR localization using Monte Carlo Localization or another
   approved probabilistic method.
3. Implement A* or Dijkstra on an inflated occupancy grid.
4. Integrate path following with LiDAR-based obstacle avoidance.
5. Compare the baseline system with the improved localization and navigation
   system over multiple trials.

## Required scenarios

- Nominal run
- Uncertain initial pose
- Blocked route
- Kidnapped-robot event

## Restrictions

The student controller may not access Supervisor functions, GPS, ground-truth
pose, or the Supervisor log during a run.

The project uses the Webots ENU x-y floor plane with z up. Robot and LiDAR data
use FLU: local +x is forward and local +y is left. LiDAR axes must not be
swapped or negated.

## Completion requirements

The robot must reach all four ordered goals, complete all 23 supplied waypoints,
return within 0.20 m of HOME, and record no collision episode.
