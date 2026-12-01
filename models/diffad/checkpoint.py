"""Weight loading for fresh Stage 2 training and FM inference."""
import torch


def _model_state(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)["model"]


def load_perception(model, path):
    state = _model_state(path)
    for name, module in model.model.items():
        if name.startswith(("backbone_", "neck_")) or name == "view_transformation":
            prefix = f"model.{name}."
            weights = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(weights, strict=True)


def load_model(model, path):
    model.load_state_dict(_model_state(path), strict=True)
