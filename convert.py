"""Host-side weight packing and prepared-checkpoint conversion for SparseDrive."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

if TYPE_CHECKING:
    if __package__:
        from .sparsedrive import SparseDriveConfig
    else:
        from sparsedrive import SparseDriveConfig

FP16 = torch.float16
CONV_BLOCK_K = 128
CONV_BLOCK_N = 64
PREPARED_CHECKPOINT_FORMAT = "tilelang-sparsedrive-prepared"
PREPARED_CHECKPOINT_VERSION = 2
PREPARED_WEIGHT_GROUPS = ("image_backbone", "fpn", "modules", "frame_graph")
SPARSE_HEAD_STAGES = {
    "deformable": "deformable_feature_aggregation",
    "ffn": "asymmetric_ffn",
    "gnn": "gnn",
    "temp_gnn": "temp_gnn",
    "norm": "norm",
    "refine": "refine",
}
TILELANG_STAGES = (
    "image_backbone",
    "fpn",
    "anchor_encoding",
    *SPARSE_HEAD_STAGES.values(),
    "temporal_instance_bank",
    "motion_planning_decoder",
    "detection_decoder",
    "map_decoder",
    "planning_decode",
)


def padded_conv_reduction(reduction: int) -> int:
    """Round the flattened convolution filter width to a GEMM K block."""
    return (reduction + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K


def _to_cpu_contiguous(value):
    """Normalize nested exported weights into portable CPU checkpoint tensors."""
    if torch.is_tensor(value):
        return value.detach().cpu().contiguous()
    if isinstance(value, dict):
        return {name: _to_cpu_contiguous(tensor) for name, tensor in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_cpu_contiguous(tensor) for tensor in value)
    raise TypeError(f"Unsupported value in packed SparseDrive weights: {type(value).__name__}")


def packed_weight_schema(value):
    """Describe every packed tensor, including its group and dictionary key."""
    if torch.is_tensor(value):
        if value.device.type != "cpu" or not value.is_contiguous() or value.dtype not in (FP16, torch.float32):
            raise ValueError("Prepared tensors must be contiguous CPU FP16 or FP32 tensors")
        return {"shape": tuple(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        if not all(isinstance(name, str) for name in value):
            raise TypeError("Prepared SparseDrive weight names must be strings")
        return {name: packed_weight_schema(tensor) for name, tensor in value.items()}
    if isinstance(value, tuple):
        return tuple(packed_weight_schema(tensor) for tensor in value)
    raise TypeError(f"Unexpected packed weight type: {type(value).__name__}")


def validate_packed_tensors(value, schema=None) -> int:
    """Validate the direct-upload payload and match its checkpoint manifest."""
    expected_groups = set(PREPARED_WEIGHT_GROUPS)
    if not isinstance(value, dict) or value.keys() != expected_groups:
        raise ValueError(f"Packed SparseDrive weights must contain exactly {PREPARED_WEIGHT_GROUPS}")
    actual_schema = packed_weight_schema(value)
    if schema is not None and schema != actual_schema:
        raise ValueError("Prepared SparseDrive weight schema does not match its packed tensors")

    def count(tensor_schema):
        if "shape" in tensor_schema:
            return 1
        if isinstance(tensor_schema, dict):
            return sum(count(child) for child in tensor_schema.values())
        return sum(count(child) for child in tensor_schema)

    return count(actual_schema)


class SparseDriveWeightPacker:
    """Convert SparseDrive module parameters into the layouts used by TileLang kernels."""

    @staticmethod
    def _pack_conv_weight(weight: torch.Tensor) -> torch.Tensor:
        """Flatten and pad an OIHW weight into the TileLang convolution layout."""
        packed = weight.detach().to(device="cpu", dtype=FP16).reshape(weight.shape[0], -1).contiguous()
        padded_reduction = padded_conv_reduction(packed.shape[1])
        return F.pad(packed, (0, padded_reduction - packed.shape[1])).contiguous()

    @classmethod
    def pack_conv_batch_norm(
        cls, conv: nn.Conv2d, batch_norm: nn.BatchNorm2d,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fold inference BatchNorm into a convolution and pack its parameters."""
        weight = conv.weight.detach().to(device="cpu", dtype=torch.float32)
        if conv.bias is None:
            bias = torch.zeros(conv.out_channels, dtype=torch.float32)
        else:
            bias = conv.bias.detach().to(device="cpu", dtype=torch.float32)
        scale = batch_norm.weight.detach().to(device="cpu", dtype=torch.float32) * torch.rsqrt(
            batch_norm.running_var.detach().to(device="cpu", dtype=torch.float32) + batch_norm.eps
        )
        beta = batch_norm.bias.detach().to(device="cpu", dtype=torch.float32)
        mean = batch_norm.running_mean.detach().to(device="cpu", dtype=torch.float32)
        fused_weight = weight * scale[:, None, None, None]
        fused_bias = (bias - mean) * scale + beta
        return cls._pack_conv_weight(fused_weight), fused_bias.to(FP16).contiguous()

    @classmethod
    def pack_resnet(cls, backbone: nn.Module) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Fold and pack the convolutions under the names used by the ResNet graph."""
        tensors = {"stem.conv1": cls.pack_conv_batch_norm(backbone.conv1, backbone.bn1)}
        for stage_name in backbone.stage_names:
            for index, block in enumerate(getattr(backbone, stage_name)):
                prefix = f"{stage_name}.block{index}"
                tensors[f"{prefix}.conv1"] = cls.pack_conv_batch_norm(block.conv1, block.bn1)
                tensors[f"{prefix}.conv2"] = cls.pack_conv_batch_norm(block.conv2, block.bn2)
                if not isinstance(block.downsample, nn.Identity):
                    tensors[f"{prefix}.downsample"] = cls.pack_conv_batch_norm(*block.downsample)
                tensors[f"{prefix}.conv3"] = cls.pack_conv_batch_norm(block.conv3, block.bn3)
        return tensors

    @classmethod
    def pack_fpn(cls, module: nn.Module) -> dict[str, torch.Tensor]:
        """Pack all FPN projection weights for the TileLang kernels."""
        tensors = {}
        for family in ("lateral_convs", "fpn_convs"):
            for index, layer in enumerate(getattr(module, family)):
                conv = layer.conv
                prefix = f"img_neck.{family}.{index}.conv"
                weight_name = f"{prefix}.weight"
                bias_name = f"{prefix}.bias"
                packed = cls._pack_conv_weight(conv.weight)
                bias = conv.bias.detach().to(device="cpu", dtype=FP16).contiguous()
                tensors[weight_name] = packed
                tensors[bias_name] = bias
        return tensors

    @staticmethod
    def pack_linear(module: nn.Linear) -> dict[str, torch.Tensor]:
        columns = (module.out_features + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N
        reduction = padded_conv_reduction(module.in_features)
        bias = (
            torch.zeros(module.out_features, dtype=torch.float32)
            if module.bias is None else module.bias.detach().float()
        )
        return {
            "weight": F.pad(
                module.weight.detach().to(FP16),
                (0, reduction - module.in_features, 0, columns - module.out_features),
            ).contiguous(),
            "bias": F.pad(bias, (0, columns - module.out_features)).contiguous(),
        }

    @classmethod
    def pack_deformable_aggregation(cls, layer) -> dict[str, torch.Tensor]:
        point_generator = layer.kps_generator
        if hasattr(point_generator, "fix_scale"):
            prior = point_generator.fix_scale.detach().float().contiguous()
        else:
            prior = torch.tensor(point_generator.height_offsets, dtype=torch.float32) + point_generator.ground_height
        tensors = {"prior": prior}
        linears = {
            "camera0": layer.camera_encoder[0],
            "camera1": layer.camera_encoder[3],
            "logits": layer.weights_fc,
            "output": layer.output_proj,
        }
        if hasattr(point_generator, "learnable_fc"):
            linears["offset"] = point_generator.learnable_fc
        for name, module in linears.items():
            for parameter, tensor in cls.pack_linear(module).items():
                tensors[f"{name}_{parameter}"] = tensor
        for index, norm in enumerate((layer.camera_encoder[2], layer.camera_encoder[5])):
            tensors[f"norm{index}_gamma"] = norm.weight.detach().float().contiguous()
            tensors[f"norm{index}_beta"] = norm.bias.detach().float().contiguous()
        return tensors

    @classmethod
    def pack_residual_attention(cls, layer, *, value_pre=None, output_post=None) -> dict[str, torch.Tensor]:
        module = layer.attn
        dimensions = module.embed_dim
        columns = (dimensions + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N
        reduction = padded_conv_reduction(dimensions)
        tensors = {}
        for index, name in enumerate(("q", "k", "v")):
            weight = module.in_proj_weight.detach()[index * dimensions:(index + 1) * dimensions]
            bias = module.in_proj_bias.detach()[index * dimensions:(index + 1) * dimensions]
            tensors[f"{name}_weight"] = F.pad(
                weight.to(FP16), (0, reduction - dimensions, 0, columns - dimensions),
            ).contiguous()
            tensors[f"{name}_bias"] = F.pad(bias.float(), (0, columns - dimensions)).contiguous()
        for name, projection in (("output", module.out_proj), ("value_pre", value_pre), ("after", output_post)):
            if projection is None:
                continue
            for parameter, tensor in cls.pack_linear(projection).items():
                tensors[f"{name}_{parameter}"] = tensor
        return tensors

    @staticmethod
    def pack_layer_norm(layer) -> dict[str, torch.Tensor]:
        return {
            "gamma": layer.weight.detach().float().contiguous(),
            "beta": layer.bias.detach().float().contiguous(),
        }

    @classmethod
    def _pack_linear_norm_branch(cls, branch_name, modules) -> dict[str, torch.Tensor]:
        tensors = {}
        linear_index = 0
        norm_index = 0
        index = 0
        while index < len(modules):
            module = modules[index]
            if isinstance(module, nn.Linear):
                name = f"{branch_name}_linear{linear_index}"
                linear_index += 1
                for parameter, tensor in cls.pack_linear(module).items():
                    tensors[f"{name}_{parameter}"] = tensor
                if index + 1 < len(modules) and isinstance(modules[index + 1], nn.ReLU):
                    index += 1
            elif isinstance(module, nn.LayerNorm):
                name = f"{branch_name}_norm{norm_index}"
                norm_index += 1
                tensors[f"{name}_gamma"] = module.weight.detach().float().contiguous()
                tensors[f"{name}_beta"] = module.bias.detach().float().contiguous()
            else:
                raise TypeError(f"Unsupported module in packed branch {branch_name}: {type(module).__name__}")
            index += 1
        return tensors

    @classmethod
    def pack_sparse_refinement(cls, layer) -> dict[str, torch.Tensor]:
        tensors = {"regression_scale": layer.layers[-1].scale.detach().float().contiguous()}
        branches = (
            ("regression", layer.layers[:-1]),
            ("classification", layer.cls_layers),
            ("quality", getattr(layer, "quality_layers", ())),
        )
        for branch_name, modules in branches:
            tensors.update(cls._pack_linear_norm_branch(branch_name, list(modules)))
        return tensors

    @classmethod
    def pack_motion_refinement(cls, layer) -> dict[str, torch.Tensor]:
        tensors = {}
        branches = (
            ("motion_cls", layer.motion_cls_branch),
            ("motion_reg", layer.motion_reg_branch),
            ("plan_cls", layer.plan_cls_branch),
            ("plan_reg", layer.plan_reg_branch),
            ("plan_status", layer.plan_status_branch),
        )
        for branch_name, modules in branches:
            tensors.update(cls._pack_linear_norm_branch(branch_name, list(modules)))
        return tensors

    @classmethod
    def pack_asymmetric_ffn(cls, layer) -> dict[str, torch.Tensor]:
        tensors = {
            "norm_gamma": layer.pre_norm.weight.detach().float().contiguous(),
            "norm_beta": layer.pre_norm.bias.detach().float().contiguous(),
        }
        for name, module in (
            ("hidden", layer.layers[0][0]),
            ("output", layer.layers[1]),
            ("identity", layer.identity_fc),
        ):
            for parameter, tensor in cls.pack_linear(module).items():
                tensors[f"{name}_{parameter}"] = tensor
        return tensors

    @classmethod
    def pack_frame_graph(cls, model: nn.Module) -> dict[str, dict[str, torch.Tensor]]:
        """Pack the static inputs shared by the frame graph's first and recurrent sequences."""
        det, maps, motion = model.head.det_head, model.head.map_head, model.head.motion_plan_head
        packed = {}
        for name, bank in (("det", det.instance_bank), ("map", maps.instance_bank)):
            packed[name] = {
                "feature": bank.instance_feature.detach().float().expand(model.board_batches, -1, -1),
                "anchor": bank.anchor.detach().float().expand(model.board_batches, -1, -1),
            }

        # The same detection anchor encoder serves current queries and both history paths.
        encoders = {det.anchor_encoder, maps.anchor_encoder, motion.motion_anchor_encoder, motion.plan_anchor_encoder}
        prefixes = tuple(f"{name}." for name, module in model.named_modules() if module in encoders)
        for name, layer in model.named_modules():
            if not name.startswith(prefixes):
                continue
            if isinstance(layer, nn.Linear):
                packed[name] = cls.pack_linear(layer)
            elif isinstance(layer, nn.LayerNorm):
                packed[name] = cls.pack_layer_norm(layer)

        # Only the final prior positions enter the sine-embedding kernels.
        half = model.config.embed_dims // 2
        index = torch.arange(half, dtype=torch.float32, device="cpu")
        packed["motion_priors"] = {
            "ego": motion.instance_queue.ego_anchor.detach().float().reshape(-1),
            "motion": motion.motion_anchor.detach()[..., -1, :].float().clone(memory_format=torch.contiguous_format),
            "plan": motion.plan_anchor.detach()[..., -1, :].float().reshape(-1, 2).clone(),
            "wavelength": 10000 ** (2 * (index // 2) / half),
        }
        encoder = motion.instance_queue.ego_feature_encoder
        for index in range(2):
            weight, bias = cls.pack_conv_batch_norm(encoder[2 * index], encoder[2 * index + 1])
            packed[f"ego_conv_{index}"] = {"weight": weight, "bias": bias}
        return packed


def pack_sparsedrive_weights(model: nn.Module) -> dict:
    """Pack every parameter used by full-frame Hexagon inference on the host."""
    packer = SparseDriveWeightPacker
    packed = {}
    packed["image_backbone"] = packer.pack_resnet(model.img_backbone)
    packed["fpn"] = packer.pack_fpn(model.img_neck)

    layers = packed["modules"] = {}
    sparse_packers = {
        "deformable": packer.pack_deformable_aggregation,
        "ffn": packer.pack_asymmetric_ffn,
        "norm": packer.pack_layer_norm,
        "refine": packer.pack_sparse_refinement,
    }
    for name in ("det_head", "map_head"):
        head = getattr(model.head, name)
        for index, (operation, layer) in enumerate(zip(head.operation_order, head.layers)):
            if operation in {"gnn", "temp_gnn"}:
                weights = packer.pack_residual_attention(
                    layer,
                    value_pre=head.fc_before if head.is_box else None,
                    output_post=head.fc_after if head.is_box else None,
                )
            else:
                weights = sparse_packers[operation](layer)
            layers[f"head.{name}.layers.{index}"] = weights

    head = model.head.motion_plan_head
    motion_packers = {
        "norm": packer.pack_layer_norm,
        "ffn": packer.pack_asymmetric_ffn,
        "refine": packer.pack_motion_refinement,
    }
    for index, (operation, layer) in enumerate(zip(head.operation_order, head.layers)):
        if operation in {"gnn", "temp_gnn", "cross_gnn"}:
            weights = packer.pack_residual_attention(
                layer,
                value_pre=head.fc_before if operation != "cross_gnn" else None,
                output_post=head.fc_after if operation != "cross_gnn" else None,
            )
        else:
            weights = motion_packers[operation](layer)
        layers[f"head.motion_plan_head.layers.{index}"] = weights

    packed["frame_graph"] = packer.pack_frame_graph(model)
    return _to_cpu_contiguous(packed)


def prepare_sparsedrive_checkpoint(
    config: SparseDriveConfig | None = None,
    source: str | Path = "./examples/hexagon/sparsedrive_v1/sparsedrive_stage2.pth",
    destination: str | Path = "./examples/hexagon/sparsedrive_v1/sparsedrive_stage2_prepared.pth",
    *,
    target: str = "hexagon",
    batches: int = 1,
) -> dict:
    """Convert a training checkpoint into a self-contained TileLang weight checkpoint."""
    if __package__:
        from .sparsedrive import SparseDrive
    else:
        from sparsedrive import SparseDrive

    if batches < 1:
        raise ValueError("SparseDrive expects a positive fixed batch size")
    if not Path(source).is_file():
        raise FileNotFoundError(f"SparseDrive checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    state = {key: value for key, value in state.items() if not key.startswith("depth_branch.")}

    def build_weight_module(module_type, *args, **_reference_options):
        return module_type(*args)

    # Instantiate the checkpoint modules without registering Hexagon kernels.
    model = SparseDrive(config, batches=batches, pytorch_factory=build_weight_module)
    model.load_state_dict(state, strict=True)
    prepared_weights = model.export_prepared_weights()
    tensor_count = validate_packed_tensors(prepared_weights)
    prepared_checkpoint = {
        "format": PREPARED_CHECKPOINT_FORMAT,
        "version": PREPARED_CHECKPOINT_VERSION,
        "tilelang_stages": list(TILELANG_STAGES),
        "tilelang_weight_groups": list(PREPARED_WEIGHT_GROUPS),
        "target": target,
        "batches": batches,
        "config": dict(model.config.__dict__),
        "tilelang_weights": prepared_weights,
        "tilelang_weight_schema": packed_weight_schema(prepared_weights),
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        output = Path(temporary) / destination.name
        torch.save(prepared_checkpoint, output)
        output.replace(destination)
    return {
        "path": str(destination),
        "tilelang_stages": list(TILELANG_STAGES),
        "packed_tensor_count": tensor_count,
    }


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=directory / "sparsedrive_stage2.pth")
    parser.add_argument("--destination", type=Path, default=directory / "sparsedrive_stage2_prepared.pth")
    parser.add_argument("--target", default="hexagon")
    parser.add_argument("--batches", type=int, default=1)
    arguments = parser.parse_args()
    result = prepare_sparsedrive_checkpoint(
        source=arguments.source,
        destination=arguments.destination,
        target=arguments.target,
        batches=arguments.batches,
    )
    print(
        f"Wrote {result['path']} with {result['packed_tensor_count']} packed tensors "
        f"in {len(PREPARED_WEIGHT_GROUPS)} groups."
    )


if __name__ == "__main__":
    main()
