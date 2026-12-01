import os
from collections import OrderedDict
import functools
from copy import deepcopy
from einops import rearrange
from tqdm import tqdm
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from diffusers.models import AutoencoderKL
from dataset.b2d_e2e_dataset import B2DE2EDataset
from dataset.util.collate import collate_3d
from model.fm_diffad import FMDiffad
from util.dist_util import (
    cleanup,
    init_dist,
    setup_logger,
    set_seed
)
from util.flatten_util import (
    flatten_sequential_data,
    flatten_and_normalize_map,
    to_device
)
from checkpoint import load_perception
from util.freeze_callback import FreezeCallback


class DiffadTrainer:
    def __init__(self, config, data_type):
        self.rank, self.device = init_dist()

        self.config = config
        self.global_config = config['Global']
        self.train_config = config['Train']
        self.dataset_config = config['Dataset']
        set_seed(seed=self.global_config['global_seed'])
        self.logger, self.writer = setup_logger(self.global_config, self.rank)

        self.step = 0
        self.epoch = 0
        self.total_epoch = self.train_config['max_epoch']
        self.log_interval = self.train_config['log_every_step']
        self.save_interval = self.train_config['save_every_step']

        # load data
        self.data_loader = self._load_data(data_type)

        # bev+obstacle+motion RGB map
        self.vae_config = config["VAE"]
        self.vae_in_channels = self.vae_config['latent_channels'] * 3
        self.vae_latent_size = self.vae_config['latent_size']
        vae_model_path = self.vae_config['model_path']
        self.vae = AutoencoderKL.from_pretrained(vae_model_path).to(self.device)
        self.vae.eval()

        # init diffad model
        diffad = FMDiffad(config, num_inference_steps=4)
        diffad.build_diffad()
        diffad = diffad.to(self.device)
        load_perception(diffad, self.global_config['load_from'])
        self.ema = deepcopy(diffad)
        self.opt = self._build_optimizer(diffad)

        # process freeze parameters
        freeze_func = FreezeCallback()
        freeze_func.freeze_before_training(diffad)
        self.requires_grad(self.ema, False)
        dist.barrier()

        self.ddp_model = DDP(diffad, device_ids=[self.device])  # local_rank
        self.logger.info(f"LDM Parameters: {sum(p.numel() for p in self.ddp_model.parameters()) / 1000 / 1000 :.1f} M")

    def _load_data(self, data_type):
        config = self.dataset_config[data_type]
        dataset_kwargs = {key: value for key, value in config.items() if key != "type"}
        dataset = B2DE2EDataset(**dataset_kwargs)

        # if shuffle=True, sampler shuffles the whole dataset before split to rank
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=True if data_type == 'train' else False,
            seed=self.global_config['global_seed']
        )
        loader = DataLoader(
            dataset,
            collate_fn=functools.partial(
                collate_3d,
                ignore_keys=['metadata', 'frames']),
            batch_size=self.train_config['image_per_gpu'] if data_type == 'train' else 1,
            shuffle=False,
            sampler=sampler,
            num_workers=self.train_config['worker_per_gpu'],
            pin_memory=True,
            drop_last=data_type == 'train'
        )
        self.logger.info(f"{data_type} dataset contains {len(dataset):,}")
        return loader

    def _build_optimizer(self, torch_module):
        params_group = []
        lr = self.train_config['optimizer']['lr']
        weight_decay = self.train_config['optimizer']['weight_decay']

        for module_name, module in torch_module.model.named_children():
            cur_params = module.parameters()
            params_group.append({
                'params': list(cur_params),
                'lr': lr,
                'weight_decay': weight_decay
            })

        optimizer = torch.optim.AdamW(params_group)
        return optimizer

    @torch.no_grad()
    def update_ema(self, decay):
        ema_params = OrderedDict(self.ema.named_parameters())
        model_params = OrderedDict(self.ddp_model.module.named_parameters())
        for name, param in model_params.items():
            # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
            ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)

    @staticmethod
    def requires_grad(model, flag):
        for p in model.parameters():
            p.requires_grad = flag

    def save_ckpt(self):
        if self.rank == 0:
            checkpoint = {
                "model": self.ddp_model.module.state_dict(),
                "ema": self.ema.state_dict(),
                "opt": self.opt.state_dict(),
            }
            save_path = self.config['Global']['save_path']
            checkpoint_path = f"{save_path}/step_{self.step}.pt"
            temporary = checkpoint_path + ".tmp"
            torch.save(checkpoint, temporary)
            os.replace(temporary, checkpoint_path)
            self.logger.info(f"saved checkpoint to {checkpoint_path}")

    def log_step(self, loss_dict):
        if dist.get_rank() == 0:
            # Log values
            mse_loss = loss_dict.get("mse").mean().item()
            parse_loss = loss_dict.get("parse_loss").item()
            loss_value = loss_dict["loss"].item()
            loss_and_lr_info = {"mse loss": mse_loss, "parse_loss": parse_loss, "loss": loss_value}
            if "pacr_loss" in loss_dict:
                loss_and_lr_info["pacr_loss"] = loss_dict["pacr_loss"].item()
            log_text = f"(epoch={self.epoch}/{self.total_epoch} step={self.step}) "
            log_text += " ".join([f"{key}: {value:.6f}" for key, value in loss_and_lr_info.items()])
            self.logger.info(log_text)

            if self.step % self.log_interval == 0:
                for key, value in loss_and_lr_info.items():
                    self.writer.add_scalar(key, value, self.step)

    def train_loop(self):
        self.update_ema(decay=0)  # Ensure EMA is initialized with synced weights
        self.ddp_model.train()  # important! This enables embedding dropout for classifier-free guidance
        self.ema.eval()  # EMA model should always be in eval mode
        self.logger.info(f"Training for {self.total_epoch} epochs...")
        for _ in range(self.total_epoch):
            self.epoch += 1
            self.logger.info(f"Beginning epoch {self.epoch}...")
            self.data_loader.sampler.set_epoch(self.epoch)
            for batch in self.data_loader:
                self.train_step(batch)
                self.step += 1
                # log loss scalar and visualization to tensorboard
                if self.step % self.save_interval == 0:
                    self.save_ckpt()
                    dist.barrier()

        self.save_ckpt()
        self.logger.info("Done!")
        if self.writer is not None:
            self.writer.close()
        cleanup()

    def train_step(self, batch):
        lidar2img = batch['lidar2img']
        # tensor, bs, ts, c,h,w
        perc_map, motion_map, plan_map = map(flatten_and_normalize_map,
                                             [batch['perc_map'].to(self.device),
                                              batch['motion_map'].to(self.device),
                                              batch['plan_map'].to(self.device)])

        # VAE encoding (without gradient tracking)
        with torch.no_grad():
            vae_inputs = torch.cat([perc_map, motion_map, plan_map], dim=0)
            vae_outputs = self.vae.encode(vae_inputs).latent_dist.sample().mul_(0.18215)
            perc_latent, mot_latent, plan_latent = torch.chunk(vae_outputs, chunks=3, dim=0)  # bs*ts*2,c,h,w
            latent_z = torch.cat([perc_latent, mot_latent, plan_latent], dim=1)  # bs*ts,c*3,h,w,

        # Move inputs to device
        task_label_flatten, ego_status_flatten, command_flatten = map(flatten_sequential_data,
                                                                      [batch['task_label'],
                                                                       batch['ego_status'], batch['command']])
        image, task_label_flatten, ego_status_flatten, command_flatten = map(lambda x: to_device(x, self.device),
                                                                             [batch['image'], task_label_flatten,
                                                                              ego_status_flatten, command_flatten])

        # Prepare trajectory data
        lidar2global = batch['lidar2global']  # bs,ts,matrix
        bs, ts = lidar2global.shape[:2]
        plan_traj_vcs_gt = rearrange(batch['sdc_planning'], "B T (C L) D -> (B T) C L D", C=1, T=ts)
        plan_traj_vcs_mask = rearrange(batch['sdc_planning_mask'], "B T (C L) D -> (B T) C L D", C=1, T=ts)

        model_kwargs = {
            'task_label': task_label_flatten,
            'ego_status': ego_status_flatten,
            'command': command_flatten
        }

        # Compute loss
        loss_dict = self.ddp_model(latent_z, plan_traj_vcs_gt, plan_traj_vcs_mask,
                                   image, lidar2img, lidar2global, model_kwargs)
        loss = loss_dict["loss"].mean()
        loss_dict["loss"] = loss

        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.update_ema(decay=0.9999)
        self.log_step(loss_dict)
