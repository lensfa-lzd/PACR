"""Physics-Demand computation (inverse dynamics of the spline reference).

Contract: the trajectory IS the continuous reference obtained by not-a-knot
cubic-spline completion of the waypoints; the returned quantities are what a
vehicle tracking that reference exactly would demand, instant by instant.
No supply thresholds, no losses, no time-reduction — those belong to consumers.

All quantities are analytic closed-form functions of the spline derivatives;
no differencing anywhere. Standstill frames (v < eps) are masked to exactly
zero with torch.where (not multiplication) so their gradient is exactly zero.
"""

from dataclasses import dataclass

import torch

from .spline import DifferentiableCubicSpline
from .vehicle import VehicleParams


@dataclass
class DemandQuantities:
    """Physics-demand quantities at sample times. Each [..., S]; standstill = 0."""

    speed: torch.Tensor          # v        [m/s]
    accel_lon: torch.Tensor      # a_x      [m/s^2]   body-frame longitudinal
    accel_lat: torch.Tensor      # a_y      [m/s^2]   body-frame lateral
    accel_comb: torch.Tensor     # a_comb   [m/s^2]   sqrt(a_x^2 + a_y^2), friction circle
    curvature: torch.Tensor      # kappa    [1/m]     = 1/R
    yaw_rate: torch.Tensor       # r        [rad/s]   = v*kappa
    steering: torch.Tensor       # delta    [rad]     front-wheel angle demand
    steering_rate: torch.Tensor  # delta_dot [rad/s]
    jerk_lon: torch.Tensor       # jerk_x   [m/s^3]   = d(a_x)/dt, body frame
    jerk_lat: torch.Tensor       # jerk_y   [m/s^3]   = d(a_y)/dt, body frame


def compute_physics_demand(
    trajectory: torch.Tensor,
    t_nodes: torch.Tensor,
    t_sample: torch.Tensor,
    vehicle: VehicleParams = VehicleParams(),
    eps: float = 1e-3,
) -> DemandQuantities:
    """Compute the 10 physics-demand quantities of a waypoint trajectory.

    Physics: with tangent t=(x',y')/v, normal n=(-y',x')/v,
    jerk vector j=(x''', y'''), and rotation correction omega = v*kappa = r,
        a_lon = (x'x'' + y'y'')/v        a_lat = (x'y'' - y'x'')/v
        kappa = a_lat / v^2              r = v*kappa
        jerk_lon = j.t + r*a_lat         jerk_lat = j.n - r*a_lon
        kappa_dot = (x'y''' - y'x''')/v^3 - 3*kappa*a_lon/v
        delta = atan(L*kappa) + K_us*a_lat
        delta_dot = L/(1+(L*kappa)^2) * kappa_dot + K_us*jerk_lat

    Numerics: spline solves in fp64; physics runs in >= fp32 (fp16 inputs are
    upcast — the eps^2 and 1e-12 floors underflow in fp16); outputs are cast
    back to the input dtype. sqrt arguments are clamped from below so sqrt'
    stays finite (no NaN gradients); standstill frames are zeroed via
    torch.where so masked positions carry exactly zero gradient.

    :param trajectory: [..., P, 2] strictly (x, y); heading must be sliced by caller
    :param t_nodes: [P] equally spaced ascending node times (required, no default)
    :param t_sample: [S] sample times; out-of-domain values clamp to [t0, t_end]
    :param vehicle: VehicleParams (geometry/handling, not supply limits)
    :param eps: standstill speed threshold [m/s]
    :return: DemandQuantities, each [..., S]
    """
    assert trajectory.dim() >= 2 and trajectory.shape[-1] == 2, \
        "trajectory must be [..., P, 2]; slice heading columns at the call site"
    assert t_sample.dim() == 1, "t_sample must be [S]"
    orig_dtype = trajectory.dtype

    spline = DifferentiableCubicSpline(trajectory[..., 0], trajectory[..., 1], t_nodes)
    t_s = t_sample.clamp(min=t_nodes[0], max=t_nodes[-1])  # tensor clamp, no host sync
    outs = spline.eval(t_s)

    # physics in at least fp32; keep fp64 for gradcheck
    pdtype = orig_dtype if orig_dtype in (torch.float32, torch.float64) else torch.float32
    xp, yp, xpp, ypp, xppp, yppp = (v.to(pdtype) for v in outs)

    L = float(vehicle.wheelbase)
    K_us = float(vehicle.understeer_gradient)

    # v_safe >= eps always (clamp under the sqrt keeps sqrt' finite)
    v_safe = torch.sqrt((xp * xp + yp * yp).clamp_min(eps * eps))
    moving = v_safe > eps

    # kinematics
    a_lat = (xp * ypp - yp * xpp) / v_safe
    a_lon = (xp * xpp + yp * ypp) / v_safe
    a_comb = torch.sqrt(a_lat * a_lat + a_lon * a_lon + 1e-12)
    kappa = a_lat / (v_safe * v_safe)
    r = v_safe * kappa

    # body-frame jerk with rotating-frame correction
    j_t = (xp * xppp + yp * yppp) / v_safe
    j_n = (xp * yppp - yp * xppp) / v_safe
    jerk_lon = j_t + r * a_lat
    jerk_lat = j_n - r * a_lon

    # steering
    kappa_dot = j_n / (v_safe * v_safe) - 3.0 * kappa * a_lon / v_safe
    delta = torch.atan(L * kappa) + K_us * a_lat
    delta_dot = L / (1.0 + (L * kappa) ** 2) * kappa_dot + K_us * jerk_lat

    zero = torch.zeros_like(v_safe)

    def m(v: torch.Tensor) -> torch.Tensor:
        return torch.where(moving, v, zero).to(orig_dtype)

    return DemandQuantities(
        speed=m(v_safe),
        accel_lon=m(a_lon),
        accel_lat=m(a_lat),
        accel_comb=m(a_comb),
        curvature=m(kappa),
        yaw_rate=m(r),
        steering=m(delta),
        steering_rate=m(delta_dot),
        jerk_lon=m(jerk_lon),
        jerk_lat=m(jerk_lat),
    )
