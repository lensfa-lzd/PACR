"""Vehicle geometry / handling parameters.

These are chassis properties, NOT supply limits: they enter the *demand*
computation itself (the mapping from trajectory geometry to steering-angle
demand). Supply limits (mu*g, delta_max, jerk budgets, ...) live with the
consumer, by design.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class VehicleParams:
    wheelbase: float = 3.089            # L [m]; Chrysler Pacifica
    understeer_gradient: float = 0.005  # K_us [rad/(m/s^2)] ~ 2.8 deg/g
