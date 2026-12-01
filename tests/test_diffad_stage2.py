from pathlib import Path
import sys

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models/diffad"))


def test_perception_init_leaves_head_fresh_and_rejects_missing_weights(tmp_path):
    from checkpoint import load_perception, load_model

    model = nn.Module()
    model.model = nn.ModuleDict({k: nn.Linear(2, 2) for k in
                                 ("backbone_group0", "neck_group0", "view_transformation", "ldm")})
    original = model.model["ldm"].weight.detach().clone()
    state = {k: torch.full_like(v, 2.) for k, v in model.state_dict().items()}
    ckpt = tmp_path / "model.pt"
    torch.save({"model": state}, ckpt)
    load_perception(model, ckpt)
    for key, p in model.named_parameters():
        if "ldm" not in key:
            torch.testing.assert_close(p, state[key])
    torch.testing.assert_close(model.model["ldm"].weight, original)
    load_model(model, ckpt)
    torch.testing.assert_close(model.model["ldm"].weight, state["model.ldm.weight"])
    del state["model.neck_group0.weight"]
    torch.save({"model": state}, ckpt)
    with pytest.raises(RuntimeError):
        load_perception(model, ckpt)
    with pytest.raises(RuntimeError):
        load_model(model, ckpt)


@pytest.mark.parametrize("recipe", ["stage2_fm", "stage2_fm_pacr"])
def test_real_stage2_step(recipe, tmp_path):
    """Run with PACR_STAGE2_CONFIGS (two data-ready YAMLs) and PACR_PERCEPTION_CKPT."""
    import os
    import subprocess

    config_dir = os.environ.get("PACR_STAGE2_CONFIGS")
    ckpt = os.environ.get("PACR_PERCEPTION_CKPT")
    if not (config_dir and ckpt):
        pytest.skip("requires GPU, Bench2Drive data, VAE and perception weights")

    # Give each recipe its own CUDA context, as in an actual torchrun job.
    subprocess.run([
        sys.executable, "-m", "torch.distributed.run", "--standalone",
        "--nproc_per_node=1", str(Path(__file__).resolve()),
        str(Path(config_dir) / (recipe + ".yaml")), ckpt, str(tmp_path), recipe,
    ], check=True)


def check_real_step(config_path, ckpt, output_dir, recipe):
    import yaml
    from trainer import DiffadTrainer
    from util.config_util import update_config
    import torch.distributed as dist
    class ObservedTrainer(DiffadTrainer):
        def log_step(self, terms):
            super().log_step(terms)
            self.observed_losses = {name: value.detach().mean().cpu() for name, value in terms.items()}

    with open(config_path) as stream:
        config = yaml.safe_load(stream)
    config["Global"].update(save_path=output_dir, tb_path=str(Path(output_dir) / "tb"), load_from=ckpt)
    update_config(config)
    trainer = ObservedTrainer(config, data_type="train")
    model = trainer.ddp_model.module
    frozen = next(model.model["backbone_group0"].parameters())
    before_frozen = frozen.detach().clone()
    head = model.model["postprocess"].final_layer[-1].weight
    before_head = head.detach().clone()
    try:
        assert not frozen.requires_grad and head.requires_grad
        batch = next(iter(trainer.data_loader))
        torch.cuda.reset_peak_memory_stats()
        trainer.train_step(batch)
        losses = trainer.observed_losses
        assert torch.isfinite(losses["loss"])
        assert ("pacr_loss" in losses) == (recipe == "stage2_fm_pacr")
        expected = losses["mse"].mean() + losses["parse_loss"]
        if "pacr_loss" in losses:
            expected = expected + losses["pacr_loss"]
        torch.testing.assert_close(losses["loss"], expected)
        torch.testing.assert_close(frozen, before_frozen, rtol=0, atol=0)
        assert not torch.equal(head, before_head)
        print("peak allocated GiB", torch.cuda.max_memory_allocated() / (1024**3))
    finally:
        if trainer.writer:
            trainer.writer.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    check_real_step(*sys.argv[1:])
