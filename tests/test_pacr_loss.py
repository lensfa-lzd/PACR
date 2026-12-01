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


def test_constant_acceleration_matches_envelope_penalty():
    from pacr import pacr_loss

    t = torch.arange(1, 7, dtype=torch.float64) * 0.5
    xy = torch.stack((2.5 * t.square(), torch.zeros_like(t)), dim=-1)
    # Constant 5 m/s² demand against the passenger drive cap (0.35 g).
    expected = ((5 / (0.35 * 9.81)) ** 2 + 1e-12) ** 0.5 - 1
    torch.testing.assert_close(pacr_loss(xy), xy.new_tensor(expected**2))


def test_empty_batch_preserves_dimensions_and_gradient():
    from pacr import pacr_loss

    xy = torch.empty(2, 0, 6, 2, requires_grad=True)
    loss = pacr_loss(xy)
    assert loss.shape == (2, 0)
    loss.sum().backward()
    assert xy.grad.shape == xy.shape
