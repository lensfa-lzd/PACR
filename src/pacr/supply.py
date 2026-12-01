"""Vehicle and road profiles for the PACR capability envelope."""
from dataclasses import dataclass


from .vehicle import VehicleParams

G_MS2 = 9.81


@dataclass(frozen=True)
class VehicleProfile:
    name: str
    params: VehicleParams
    max_steer_angle: float       # rad
    max_steer_rate: float        # rad/s
    max_accel_lon_drive: float
    max_accel_lon_brake: float
    max_accel_lat: float
    max_jerk: float


@dataclass(frozen=True)
class RoadProfile:
    name: str
    mu: float





MICRO = VehicleProfile(
    name="micro",
    params=VehicleParams(
        wheelbase=2.52,
        understeer_gradient=0.005,
    ),
    max_steer_angle=0.65,
    max_steer_rate=0.6,
    max_accel_lon_drive=0.30 * G_MS2,
    max_accel_lon_brake=0.85 * G_MS2,
    max_accel_lat=0.80 * G_MS2,
    max_jerk=3.0,
)

PASSENGER = VehicleProfile(
    name="passenger",
    params=VehicleParams(
        wheelbase=3.089,
        understeer_gradient=0.005,
    ),
    max_steer_angle=0.61,
    max_steer_rate=0.8,
    max_accel_lon_drive=0.35 * G_MS2,
    max_accel_lon_brake=0.90 * G_MS2,
    max_accel_lat=0.90 * G_MS2,
    max_jerk=5.0,
)

PERFORMANCE = VehicleProfile(
    name="performance",
    params=VehicleParams(
        wheelbase=2.45,
        understeer_gradient=0.0,
    ),
    max_steer_angle=0.60,
    max_steer_rate=1.2,
    max_accel_lon_drive=0.80 * G_MS2,
    max_accel_lon_brake=1.00 * G_MS2,
    max_accel_lat=1.10 * G_MS2,
    max_jerk=10.0,
)

BUS = VehicleProfile(
    name="bus",
    params=VehicleParams(
        wheelbase=5.90,
        understeer_gradient=0.010,
    ),
    max_steer_angle=0.70,
    max_steer_rate=0.3,
    max_accel_lon_drive=0.15 * G_MS2,
    max_accel_lon_brake=0.60 * G_MS2,
    max_accel_lat=0.40 * G_MS2,
    max_jerk=2.5,
)

VAN = VehicleProfile(
    name="van",
    params=VehicleParams(
        wheelbase=3.665,
        understeer_gradient=0.007,
    ),
    max_steer_angle=0.61,
    max_steer_rate=0.6,
    max_accel_lon_drive=0.25 * G_MS2,
    max_accel_lon_brake=0.85 * G_MS2,
    max_accel_lat=0.65 * G_MS2,
    max_jerk=3.0,
)



DRY = RoadProfile(name="dry", mu=0.85)
WET = RoadProfile(name="wet", mu=0.60)
SNOW = RoadProfile(name="snow", mu=0.25)

DEFAULT_VEHICLES = (MICRO, PASSENGER, PERFORMANCE, BUS, VAN)
DEFAULT_ROADS = (DRY, WET, SNOW)


@dataclass(frozen=True)
class SupplyEnvelope:
    """Effective caps for one (vehicle, road) combo; accel capped by mu*g."""

    vehicle: VehicleProfile
    road: RoadProfile
    vehicle_index: int
    road_index: int
    accel_lon_drive: float
    accel_lon_brake: float
    accel_lat: float


def effective_envelope(
    vehicle: VehicleProfile, road: RoadProfile, vehicle_index: int, road_index: int
) -> SupplyEnvelope:
    mug = road.mu * G_MS2
    return SupplyEnvelope(
        vehicle=vehicle,
        road=road,
        vehicle_index=vehicle_index,
        road_index=road_index,
        accel_lon_drive=min(vehicle.max_accel_lon_drive, mug),
        accel_lon_brake=min(vehicle.max_accel_lon_brake, mug),
        accel_lat=min(vehicle.max_accel_lat, mug),
    )
