"""Differentiable four-channel envelope loss."""
import torch

from .demand import compute_physics_demand
from .supply import DEFAULT_ROADS, DEFAULT_VEHICLES, effective_envelope


def pacr_loss(xy: torch.Tensor, *, vehicle="passenger", road="dry",
              first_t=0.5, dt=0.5) -> torch.Tensor:
    """Mean squared envelope excess per trajectory.

    xy contains metric future positions [..., P, 2] on a uniform time grid
    in seconds. Supply at least four points and omit the current pose.
    """
    if xy.ndim < 2 or xy.shape[-1] != 2 or xy.shape[-2] < 4:
        raise ValueError("expected [..., P, 2] with at least four future points")
    if not xy.is_floating_point() or dt <= 0:
        raise ValueError("expected floating-point xy and a positive time step")
    profile = {p.name: p for p in DEFAULT_VEHICLES}[vehicle]
    surface = {r.name: r for r in DEFAULT_ROADS}[road]
    envelope = effective_envelope(profile, surface, 0, 0)
    points = xy.shape[-2]
    nodes = first_t + dt * torch.arange(points, device=xy.device, dtype=torch.float64)
    samples = first_t + (torch.arange(2 * (points - 1), device=xy.device,
                                      dtype=torch.float64) + 0.5) * (dt / 2)
    coords = xy if xy.dtype == torch.float64 else xy.float()
    q = compute_physics_demand(coords, nodes, samples, vehicle=profile.params)
    cap_lon = torch.where(q.accel_lon >= 0, torch.full_like(q.speed, envelope.accel_lon_drive),
                          torch.full_like(q.speed, envelope.accel_lon_brake))
    friction = ((q.accel_lon / cap_lon).square()
                + (q.accel_lat / envelope.accel_lat).square() + 1e-12).sqrt()
    ratios = torch.stack((friction, torch.maximum(q.jerk_lon.abs(), q.jerk_lat.abs()) / profile.max_jerk,
                          q.steering.abs() / profile.max_steer_angle,
                          q.steering_rate.abs() / profile.max_steer_rate), dim=-1)
    ratios = torch.where((q.speed >= 2.0).unsqueeze(-1), ratios, torch.zeros_like(ratios))
    # Match trajectory precision at the interface before accumulating the loss.
    excess = ratios.to(xy.dtype).to(coords.dtype).amax(dim=-1) - 1
    return excess.clamp_min(0).square().mean(dim=-1)
