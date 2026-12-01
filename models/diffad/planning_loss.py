"""DiffAD trajectory selection and reduction for PACR."""


def trajectory_pacr_loss(predicted, mask):
    from pacr import pacr_loss

    valid = (mask == 1).all(dim=-1).all(dim=-1)
    loss = pacr_loss(predicted[..., 1:, :])
    if valid.shape != loss.shape:
        raise ValueError("planning mask must match the trajectory batch dimensions")
    return (loss * valid).sum() / valid.sum().clamp_min(1)
