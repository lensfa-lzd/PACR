from diffusion.flow_matching.rectified_flow import ReflowDiffusion


def create_fm_diffusion(fm_type="reflow"):
    if fm_type != "reflow":
        raise ValueError(f"Unsupported flow type: {fm_type}")
    return ReflowDiffusion()
