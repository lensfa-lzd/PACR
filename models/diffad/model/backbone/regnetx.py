from model.base_module import BaseModule
from pathlib import Path

from pycls.core import builders
from pycls.core.config import cfg, reset_cfg
from model.builder import BACKBONE


class BaseRegNet(BaseModule):
    def __init__(self, backbone_config, trunk):
        super().__init__()
        self.backbone_config = backbone_config

        del trunk.head
        self.trunk = trunk

    def forward(self, x):
        layers = self.trunk.named_children()
        outputs = []
        y = x
        for name, layer in layers:
            y = layer(y)
            if name in ['s2', 's3', 's4']:
                outputs.append(y)
        return outputs


@BACKBONE.register()
class RegNetX(BaseRegNet):
    def __init__(self, backbone_config):
        backbone_sub_type = backbone_config['sub_type']
        config_path = Path(__file__).parent / "dds_baselines" / "regnetx" / f"RegNetX-{backbone_sub_type}_dds_8gpu.yaml"
        reset_cfg()
        cfg.merge_from_file(str(config_path))
        trunk = builders.build_model()
        super().__init__(backbone_config, trunk)
