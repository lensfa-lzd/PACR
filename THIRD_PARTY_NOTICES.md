# Third-party code

The FM model and Stage 2 trainer under `models/diffad/` are adapted from
[DiffAD at commit 816c4f1](https://github.com/kudan-filip/DiffAD/tree/816c4f13e37659802d16602a24edeecb84096130).
The original [license](models/diffad/LICENSE) and
[third-party notices](models/diffad/THIRD_PARTY_LICENSES) accompany this distribution.

| Component | Upstream attribution and changes |
|---|---|
| DiffAD | Model assembly, training, and FM sampling. Changes include perception-only initialization, config handling, PACR in the planning head, loss reporting and checkpoint handling. |
| DiT and Flow Matching | DiffAD credits [DiT](https://github.com/facebookresearch/DiT) and [Flow Matching](https://github.com/facebookresearch/flow_matching) for the diffusion and transformer code. See DiffAD's notices for terms. |
| RegNetX | DiffAD's backbone configuration and adapter use [pycls](https://github.com/facebookresearch/pycls). Stage 2 loads backbone tensors from the perception checkpoint. [MIT license](models/diffad/licenses/pycls-MIT.txt). |
| BEVFormer and deformable attention | View transformation and the custom attention extension originate in [BEVFormer](https://github.com/fundamentalvision/BEVFormer) and [Deformable DETR](https://github.com/fundamentalvision/Deformable-DETR). The extension includes PyTorch type dispatch and contiguous-gradient compatibility changes. [Apache 2.0 license](models/diffad/licenses/Apache-2.0.txt). |
| Dataset pipeline | Training imports the dataset and mmdet directories from the pinned DiffAD checkout. DiffAD attributes these components to Bench2DriveZoo. Refer to the upstream notices and data terms. |
