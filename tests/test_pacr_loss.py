import torch


def test_stationary_trajectory_has_zero_loss_and_gradient():
    from pacr import pacr_loss

    xy = torch.zeros(2, 3, 6, 2, requires_grad=True)
    loss = pacr_loss(xy)
    assert loss.shape == (2, 3)
    assert (loss == 0).all()
    loss.sum().backward()
    assert (xy.grad == 0).all()


def test_oscillating_trajectory_has_positive_loss_and_gradient():
    from pacr import pacr_loss

    t = torch.arange(1, 7, dtype=torch.float64) * 0.5
    xy = torch.stack([5 * t, torch.sin(torch.pi * t)], dim=-1).requires_grad_()
    loss = pacr_loss(xy)
    torch.testing.assert_close(loss, xy.new_tensor(13.902543586253206))
    loss.backward()
    assert xy.grad.isfinite().all()
    assert xy.grad.abs().sum() > 0
