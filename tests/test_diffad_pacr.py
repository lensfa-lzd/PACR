from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/diffad"))


def test_future_points_and_valid_trajectory_reduction():
    from planning_loss import trajectory_pacr_loss
    from pacr import pacr_loss

    t = torch.arange(7, dtype=torch.float64) * 0.5
    xy = torch.stack([5*t, torch.sin(torch.pi*t)], dim=-1).repeat(2, 1, 1, 1)
    xy.requires_grad_()
    valid = torch.ones_like(xy)
    valid[1, :, 3] = 0
    result = trajectory_pacr_loss(xy, valid)
    torch.testing.assert_close(result, pacr_loss(xy[0, 0, 1:]))
    result.backward()
    assert xy.grad[0, :, 1:].abs().sum() > 0
    assert (xy.grad[:, :, 0] == 0).all()
    assert (xy.grad[1] == 0).all()
    assert trajectory_pacr_loss(xy, torch.zeros_like(valid)).item() == 0
