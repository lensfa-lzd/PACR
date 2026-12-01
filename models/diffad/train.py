"""Train the Bench2Drive Flow Matching planner from a perception checkpoint."""
import argparse
from pathlib import Path

from util.config_util import check_config, is_rank_zero, load_yaml, save_config, update_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--diffusion_type", choices=["fm"], default="fm")
    parser.add_argument("--ckpt", required=True, type=Path)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if config["Global"]["diffusion_type"] != args.diffusion_type:
        parser.error("the selected configuration must specify Flow Matching")
    if not args.ckpt.is_file():
        parser.error(f"missing perception checkpoint: {args.ckpt}")
    config["Global"]["load_from"] = str(args.ckpt)
    update_config(config)
    check_config(config)
    if is_rank_zero():
        save_config(config)

    from trainer import DiffadTrainer
    DiffadTrainer(config, data_type="train").train_loop()


if __name__ == "__main__":
    main()
