"""SparseDrive Small Stage 2 checkpoint modules and Hexagon operator plans.

The Hexagon frame graph assembles the operators in tilelang_kernel.py into
one sequence per frame. The PyTorch reference uses the same checkpoint names
and output schema.
"""

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from threading import Lock

import torch
import torch.nn.functional as F
from torch import nn

@dataclass(frozen=True)
class SparseDriveConfig:
    """Architecture and input settings for the released Small Stage 2 model."""
    input_size: tuple = (704, 256)  # width, height
    source_size: tuple = (1600, 900)
    image_mean: tuple = (123.675, 116.28, 103.53)
    image_std: tuple = (58.395, 57.12, 57.375)
    num_cameras: int = 6
    backbone_blocks: tuple = (3, 4, 6, 3)
    backbone_widths: tuple = (64, 128, 256, 512)
    embed_dims: int = 256
    num_groups: int = 8
    decoder_layers: int = 6
    num_single_frame_decoder: int = 1
    det_anchors: int = 900
    map_anchors: int = 100
    det_history: int = 600
    map_history: int = 33
    confidence_decay: float = 0.6
    default_time_interval: float = 0.5
    max_time_interval: float = 2.0
    map_points: int = 20
    box_keypoints: int = 6
    box_keypoint_scales: tuple = (
        (0, 0, 0), (0.45, 0, 0), (-0.45, 0, 0), (0, 0.45, 0),
        (0, -0.45, 0), (0, 0, 0.45), (0, 0, -0.45),
    )
    map_keypoints: int = 3
    map_height_offsets: tuple = (0, 0.5, -0.5, 1, -1)
    map_ground_height: float = -1.84023
    queue_length: int = 4
    tracking_threshold: float = 0.2
    motion_threshold: float = 0.2
    motion_steps: int = 12
    motion_modes: int = 6
    plan_steps: int = 6
    plan_modes: int = 6
    motion_decoder_layers: int = 3
    motion_det_queries: int = 50
    motion_map_queries: int = 10
    detection_outputs: int = 300
    planning_rescore: bool = True
    planning_agent_score_threshold: float = 0.5
    planning_static_distance: float = 0.5
    planning_ego_box: tuple = (4.08, 1.73, 1.56)
    planning_box_scale: float = 1.1
    planning_box_offset: float = 0.5
    sampling_chunk_size: int = 32
    use_fp16: bool = False
    class_names: tuple = (
        "car", "truck", "construction_vehicle", "bus", "trailer", "barrier",
        "motorcycle", "bicycle", "pedestrian", "traffic_cone",
    )
    map_class_names: tuple = ("ped_crossing", "divider", "boundary")

if __package__:
    from . import convert
    from . import tilelang_kernel as K
    from .tilelang_kernel import (
        CONV_BLOCK_M,
        CONV_BLOCK_N,
        make_asymmetric_ffn,
        make_attention_flash,
        make_attention_input,
        make_feature_add,
        make_feature_concat,
        make_layer_norm,
        make_layer_norm_linear,
        make_conv2d,
        make_deformable_camera_ops,
        make_deformable_grid,
        make_deformable_linear,
        make_deformable_sample_level,
        make_deformable_softmax,
        make_deformable_sum,
        make_resnet_bottleneck_tail,
        make_sparse_refinement_decode,
        make_fpn_lateral_merge,
        make_maxpool2d,
        make_nearest_add,
    )
else:
    import convert
    import tilelang_kernel as K
    from tilelang_kernel import (
        CONV_BLOCK_M,
        CONV_BLOCK_N,
        make_asymmetric_ffn,
        make_attention_flash,
        make_attention_input,
        make_feature_add,
        make_feature_concat,
        make_layer_norm,
        make_layer_norm_linear,
        make_conv2d,
        make_deformable_camera_ops,
        make_deformable_grid,
        make_deformable_linear,
        make_deformable_sample_level,
        make_deformable_softmax,
        make_deformable_sum,
        make_resnet_bottleneck_tail,
        make_sparse_refinement_decode,
        make_fpn_lateral_merge,
        make_maxpool2d,
        make_nearest_add,
    )


FP16 = torch.float16
MODEL_STAGES = convert.TILELANG_STAGES


def _pytorch_module(module_type, *args, **kwargs):
    """Construct the matching reference module when running a PyTorch stage."""
    if __package__:
        from . import model
    else:
        import model
    return getattr(model, module_type.__name__)(*args, **kwargs)


# Encoded box layout. Decoded boxes replace the two heading values with yaw.
X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = range(11)
CNS = 0
YAW = 6


class Bottleneck(nn.Module):
    """Checkpoint parameters for a ResNet bottleneck."""

    def __init__(self, in_channels, channels, stride):
        super().__init__()
        out_channels = channels * 4
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels else nn.Identity()
        )


class FPNConv(nn.Module):
    """Convolution wrapper preserving the checkpoint's `.conv` parameter names."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)


def linear_relu_ln(embed_dims, in_loops, out_loops, input_dims=None):
    """Build the checkpoint-compatible linear, ReLU and LayerNorm stacks."""
    input_dims = embed_dims if input_dims is None else input_dims
    layers = []
    for _ in range(out_loops):
        for _ in range(in_loops):
            layers.extend((nn.Linear(input_dims, embed_dims), nn.ReLU(inplace=True)))
            input_dims = embed_dims
        layers.append(nn.LayerNorm(embed_dims))
    return layers


class Scale(nn.Module):
    """Per-coordinate gain in the sparse regression heads."""

    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.as_tensor(scale, dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


class BoxEncoder(nn.Module):
    """Embed box center, log dimensions, heading, and velocity separately."""

    def __init__(self, dims):
        super().__init__()
        self.pos_fc = nn.Sequential(*linear_relu_ln(dims // 2, 1, 4, 3))
        self.size_fc = nn.Sequential(*linear_relu_ln(dims // 8, 1, 4, 3))
        self.yaw_fc = nn.Sequential(*linear_relu_ln(dims // 8, 1, 4, 2))
        self.vel_fc = nn.Sequential(*linear_relu_ln(dims // 4, 1, 4, 3))

    def forward(self, box):
        return torch.cat((
            self.pos_fc(box[..., :3]), self.size_fc(box[..., 3:6]),
            self.yaw_fc(box[..., 6:8]), self.vel_fc(box[..., 8:11]),
        ), dim=-1)


class MapEncoder(nn.Module):
    """Embed a flattened polyline as a sparse map query position."""

    def __init__(self, config):
        super().__init__()
        self.pos_fc = nn.Sequential(*linear_relu_ln(config.embed_dims, 1, 2, config.map_points * 2))

    def forward(self, anchor):
        return self.pos_fc(anchor)


class BoxKeypoints(nn.Module):
    """Generate position-aware image sampling points around each 3D box."""

    def __init__(self, config, project_only=False):
        super().__init__()
        scales = ((0.0, 0.0, 0.0),) if project_only else config.box_keypoint_scales
        self.fix_scale = nn.Parameter(torch.tensor(scales, dtype=torch.float32), requires_grad=False)
        self.num_learnable_pts = 0 if project_only else config.box_keypoints
        self.num_pts = len(scales) + self.num_learnable_pts
        if self.num_learnable_pts:
            self.learnable_fc = nn.Linear(config.embed_dims, self.num_learnable_pts * 3)

    def forward(self, anchor, instance_feature):
        size = anchor[..., None, 3:6].exp()
        points = self.fix_scale * size
        if self.num_learnable_pts:
            offsets = self.learnable_fc(instance_feature).unflatten(-1, (self.num_learnable_pts, 3))
            points = torch.cat([points, (offsets.sigmoid() - 0.5) * size], dim=-2)
        rotation = anchor.new_zeros((*anchor.shape[:2], 3, 3))
        rotation[..., 0, 0] = rotation[..., 1, 1] = anchor[..., COS_YAW]
        rotation[..., 1, 0] = anchor[..., SIN_YAW]
        rotation[..., 0, 1] = -anchor[..., SIN_YAW]
        rotation[..., 2, 2] = 1
        return (rotation.unsqueeze(2) @ points.unsqueeze(-1)).squeeze(-1) + anchor[..., None, :3]

    @staticmethod
    def project(anchor, transform, time_interval=None):
        """Advance box centers in time and convert box state to the current LiDAR frame."""
        transform = transform.to(anchor)[:, None]
        center = anchor[..., :3]
        velocity = anchor[..., VX:]
        if time_interval is not None:
            center = center - velocity * time_interval[:, None, None]
        center = (transform[..., :3, :3] @ center.unsqueeze(-1)).squeeze(-1) + transform[..., :3, 3]
        heading = (transform[..., :2, :2] @ anchor[..., [COS_YAW, SIN_YAW], None]).squeeze(-1)
        velocity = (transform[..., :3, :3] @ velocity.unsqueeze(-1)).squeeze(-1)
        return torch.cat([center, anchor[..., 3:6], heading.flip(-1), velocity], dim=-1)


class MapKeypoints(nn.Module):
    """Lift polyline samples to several heights and learn XY offsets."""

    def __init__(self, config, project_only=False):
        super().__init__()
        self.num_sample = config.map_points
        self.num_learnable_pts = 0 if project_only else config.map_keypoints
        self.height_offsets = config.map_height_offsets
        self.ground_height = config.map_ground_height
        self.num_pts = self.num_sample * len(self.height_offsets) * self.num_learnable_pts
        if self.num_pts:
            self.learnable_fc = nn.Linear(config.embed_dims, self.num_pts * 2)

    def forward(self, anchor, instance_feature):
        offsets = self.learnable_fc(instance_feature).reshape(
            *anchor.shape[:2], self.num_sample, len(self.height_offsets), self.num_learnable_pts, 2
        )
        points = anchor.unflatten(-1, (self.num_sample, 2))[..., None, None, :] + offsets
        heights = (points.new_tensor(self.height_offsets) + self.ground_height).view(1, 1, 1, -1, 1, 1)
        return torch.cat([points, heights.expand(*points.shape[:-1], 1)], dim=-1).flatten(2, 4)

    @staticmethod
    def project(anchor, transform, time_interval=None):
        """Warp stored polylines into the current XY frame."""
        points = anchor.unflatten(-1, (-1, 2))
        transform = transform.to(anchor)[:, None, None]
        return ((transform[..., :2, :2] @ points.unsqueeze(-1)).squeeze(-1)
                + transform[..., :2, 3]).flatten(-2)


def topk(confidence, k, *inputs):
    """Pick per-batch queries while keeping all associated tensors aligned."""
    scores, indices = confidence.topk(k, dim=1)
    batch = torch.arange(confidence.shape[0], device=confidence.device)[:, None]
    return scores, [data[batch, indices] for data in inputs]


def previous_to_current(previous, current):
    """Compose the previous and current poses before casting to feature precision."""
    return current["T_global_inv"] @ previous["T_global"]


class InstanceBank(nn.Module):
    """Load anchor parameters and maintain the highest-confidence temporal queries."""

    def __init__(self, config, is_box):
        super().__init__()
        self.num_anchor = config.det_anchors if is_box else config.map_anchors
        self.num_temp_instances = config.det_history if is_box else config.map_history
        dim = 11 if is_box else config.map_points * 2
        self.anchor = nn.Parameter(torch.zeros(self.num_anchor, dim))
        self.instance_feature = nn.Parameter(torch.zeros(self.num_anchor, config.embed_dims))
        keypoints = BoxKeypoints if is_box else MapKeypoints
        self.anchor_handler = keypoints(config, project_only=True)
        self.default_time_interval = config.default_time_interval
        self.max_time_interval = config.max_time_interval
        self.confidence_decay = config.confidence_decay
        self.reset()

    def reset(self):
        """Clear frame-dependent state while retaining the learned parameters."""
        self.cached_feature = self.cached_anchor = self.metas = self.mask = None
        self.confidence = self.temp_confidence = self.instance_id = None
        self.prev_id = 0

    def get(self, batch, metas):
        feature = self.instance_feature.unsqueeze(0).expand(batch, -1, -1)
        anchor = self.anchor.unsqueeze(0).expand(batch, -1, -1)
        default = feature.new_full((batch,), self.default_time_interval)
        if self.cached_anchor is None or self.cached_anchor.shape[0] != batch:
            self.reset()
            return feature, anchor, None, None, default

        dt = (metas["timestamp"] - self.metas["timestamp"]).to(feature.dtype)
        self.mask = dt.abs() <= self.max_time_interval
        self.cached_anchor = self.anchor_handler.project(
            self.cached_anchor, previous_to_current(self.metas, metas), -dt,
        )
        dt = torch.where((dt != 0) & self.mask, dt, default)
        return feature, anchor, self.cached_feature, self.cached_anchor, dt

    def update(self, feature, anchor, logits):
        if self.cached_feature is None:
            return feature, anchor

        new_count = self.num_anchor - self.num_temp_instances
        _, (new_feature, new_anchor) = topk(logits.amax(dim=-1), new_count, feature, anchor)
        selected_feature = torch.cat([self.cached_feature, new_feature], dim=1)
        selected_anchor = torch.cat([self.cached_anchor, new_anchor], dim=1)
        feature = torch.where(self.mask[:, None, None], selected_feature, feature)
        anchor = torch.where(self.mask[:, None, None], selected_anchor, anchor)
        self.confidence = torch.where(self.mask[:, None], self.confidence, 0)
        if self.instance_id is not None:
            self.instance_id = torch.where(self.mask[:, None], self.instance_id, -1)
        return feature, anchor

    def cache(self, feature, anchor, logits, metas):
        self.metas = {
            "timestamp": metas["timestamp"], "T_global": metas["T_global"],
        }
        confidence = logits.detach().amax(dim=-1).sigmoid()
        if self.confidence is not None:
            confidence[:, :self.num_temp_instances] = torch.maximum(
                self.confidence * self.confidence_decay, confidence[:, :self.num_temp_instances]
            )
        self.temp_confidence = confidence
        self.confidence, (self.cached_feature, self.cached_anchor) = topk(
            confidence, self.num_temp_instances, feature.detach(), anchor.detach()
        )

    def get_instance_id(self, logits):
        ids = logits.new_full(logits.shape[:2], -1, dtype=torch.long)
        if self.instance_id is not None:
            ids[:, :self.instance_id.shape[1]] = self.instance_id
        new = ids < 0
        count = int(new.sum().item())
        ids[new] = torch.arange(count, device=ids.device) + self.prev_id
        self.prev_id += count
        _, (cached,) = topk(self.temp_confidence, self.num_temp_instances, ids)
        self.instance_id = F.pad(cached, (0, self.num_anchor - self.num_temp_instances), value=-1)
        return ids


class SparseHead(nn.Module):
    """Shared six-stage sparse decoder used by the detection and map heads."""

    def __init__(
        self, config, is_box, *, tilelang_enabled=False, pytorch_factory=_pytorch_module,
    ):
        super().__init__()
        self.tilelang_enabled = tilelang_enabled
        dims = config.embed_dims
        self.is_box = is_box
        self.num_single_frame_decoder = config.num_single_frame_decoder
        self.instance_bank = InstanceBank(config, is_box)
        self.anchor_encoder = BoxEncoder(dims) if is_box else MapEncoder(config)
        self.fc_before = nn.Linear(dims, 2 * dims, bias=False) if is_box else nn.Identity()
        self.fc_after = nn.Linear(2 * dims, dims, bias=False) if is_box else nn.Identity()
        decoder = ["gnn", "norm", "deformable", "ffn", "norm", "refine"]
        self.operation_order = (
            decoder * self.num_single_frame_decoder
            + (["temp_gnn"] + decoder) * (config.decoder_layers - self.num_single_frame_decoder)
        )[2 if is_box else 0:]

        keypoints = BoxKeypoints if is_box else MapKeypoints
        attention_dims = dims * 2 if is_box else dims
        classes = len(config.class_names if is_box else config.map_class_names)
        regression_dims = 11 if is_box else config.map_points * 2
        norm_layer = LayerNorm if tilelang_enabled else nn.LayerNorm

        def attention():
            if tilelang_enabled:
                return ResidualAttention(attention_dims, config.num_groups)
            return pytorch_factory(
                ResidualAttention, attention_dims, config.num_groups, use_fp16=config.use_fp16,
            )

        ffn = AsymmetricFFN if tilelang_enabled else partial(pytorch_factory, AsymmetricFFN)
        deformable = (
            DeformableFeatureAggregation if tilelang_enabled
            else partial(pytorch_factory, DeformableFeatureAggregation)
        )
        refinement = SparseRefinement if tilelang_enabled else partial(pytorch_factory, SparseRefinement)
        factories = {
            "gnn": attention,
            "temp_gnn": attention,
            "norm": lambda: norm_layer(dims),
            "ffn": lambda: ffn(dims * 2, dims, dims * 4),
            "deformable": lambda: deformable(config, keypoints(config)),
            "refine": lambda: refinement(dims, regression_dims, classes, is_box),
        }
        self.layers = nn.ModuleList(factories[op]() for op in self.operation_order)

    def attend(self, layer, query, key, value, query_pos, key_pos=None, padding=None):
        if self.is_box:
            query = torch.cat([query, query_pos], dim=-1)
            if key is not None:
                key = torch.cat([key, key_pos], dim=-1)
            query_pos = key_pos = None
        if value is not None:
            value = self.fc_before(value)
        return self.fc_after(layer(query, key, value, query_pos, key_pos, padding))

    def forward(self, feature_maps, metas):
        bank = self.instance_bank
        feature, anchor, temp_feature, temp_anchor, dt = bank.get(feature_maps[0].shape[0], metas)
        position = self.anchor_encoder(anchor)
        temp_position = None if temp_anchor is None else self.anchor_encoder(temp_anchor)
        prediction, classification, quality = [], [], []
        for op, layer in zip(self.operation_order, self.layers):
            if op == "temp_gnn":
                feature = self.attend(layer, feature, temp_feature, temp_feature, position, temp_position)
            elif op == "gnn":
                feature = self.attend(layer, feature, None, feature, position)
            elif op == "deformable":
                feature = layer(feature, anchor, position, feature_maps, metas)
            elif op == "refine":
                anchor, logits, scores = layer(feature, anchor, position, dt)
                prediction.append(anchor)
                classification.append(logits)
                quality.append(scores)
                if len(prediction) == self.num_single_frame_decoder:
                    feature, anchor = bank.update(feature, anchor, logits)
                position = self.anchor_encoder(anchor)
                if len(prediction) > self.num_single_frame_decoder and temp_position is not None:
                    temp_position = position[:, :bank.num_temp_instances]
            else:
                feature = layer(feature)
        bank.cache(feature, anchor, logits, metas)
        outputs = dict(
            classification=classification, prediction=prediction, quality=quality,
            instance_feature=feature, anchor_embed=position,
        )
        if self.is_box:
            outputs["instance_id"] = bank.get_instance_id(logits)
        return outputs


class InstanceQueue(nn.Module):
    """Keep object histories by tracking ID and maintain a separate ego history."""

    def __init__(self, config):
        super().__init__()
        self.queue_length = config.queue_length
        self.tracking_threshold = config.tracking_threshold
        dims = config.embed_dims
        stride = 2 ** (len(config.backbone_blocks) + 1)
        width, height = config.input_size
        self.ego_feature_encoder = nn.Sequential(
            nn.Conv2d(dims, dims, 3, padding=1, bias=False),
            nn.BatchNorm2d(dims),
            nn.Conv2d(dims, dims, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(dims),
            nn.ReLU(),
            nn.AvgPool2d((height // (2 * stride), width // (2 * stride))),
        )
        self.ego_anchor = nn.Parameter(torch.empty(1, 11), requires_grad=False)
        self.reset()

    def reset(self):
        self.metas = self.prev_instance_id = self.prev_confidence = None
        self.period = self.ego_period = self.prev_ego_status = None
        self.instance_feature_queue, self.anchor_queue = [], []
        self.ego_feature_queue, self.ego_anchor_queue = [], []

    def get(self, det_output, feature_maps, metas, mask, anchor_handler):
        feature = det_output["instance_feature"]
        anchor = det_output["prediction"][-1]
        if self.period is not None and self.period.shape[0] != feature.shape[0]:
            self.reset()
        if self.period is None:
            self.period = torch.zeros_like(det_output["instance_id"])
        else:
            transform = previous_to_current(self.metas, metas)
            self.anchor_queue = [anchor_handler.project(box, transform) for box in self.anchor_queue]
            self.ego_anchor_queue = [
                anchor_handler.project(box, transform) for box in self.ego_anchor_queue
            ]
            # IDs are unique per frame. Gather the previous match without
            # constructing a queries × queries × channels tensor.
            matches = det_output["instance_id"][..., None] == self.prev_instance_id[:, None]
            matches &= self.prev_confidence[:, None] > self.tracking_threshold
            valid, index = matches.to(torch.uint8).max(dim=-1)
            valid = valid.bool()
            batch = torch.arange(feature.shape[0], device=feature.device)[:, None]
            self.instance_feature_queue = [
                torch.where(valid[..., None], old[batch, index], 0) for old in self.instance_feature_queue
            ]
            self.anchor_queue = [
                torch.where(valid[..., None], old[batch, index], 0) for old in self.anchor_queue
            ]
            self.period = torch.where(valid, self.period[batch, index], 0)

        self.instance_feature_queue = (self.instance_feature_queue + [feature])[-self.queue_length:]
        self.anchor_queue = (self.anchor_queue + [anchor])[-self.queue_length:]
        self.period = (self.period + 1).clamp(max=self.queue_length)

        # The ego query comes from the last pyramid level of camera index zero.
        ego_feature = self.ego_feature_encoder(feature_maps[-1][:, 0]).flatten(1).unsqueeze(1)
        ego_anchor = self.ego_anchor.unsqueeze(0).repeat(feature.shape[0], 1, 1)
        if self.ego_period is None:
            self.ego_period = self.period.new_zeros((feature.shape[0], 1))
        else:
            ego_anchor[..., VY] = torch.where(mask[:, None], self.prev_ego_status[..., 6], 0)
            self.ego_period = torch.where(mask[:, None], self.ego_period, 0)
        self.ego_feature_queue = (self.ego_feature_queue + [ego_feature])[-self.queue_length:]
        self.ego_anchor_queue = (self.ego_anchor_queue + [ego_anchor])[-self.queue_length:]
        self.ego_period = (self.ego_period + 1).clamp(max=self.queue_length)

        hist_feature = torch.cat(
            [torch.stack(self.instance_feature_queue, dim=2), torch.stack(self.ego_feature_queue, dim=2)],
            dim=1,
        )
        hist_anchor = torch.cat(
            [torch.stack(self.anchor_queue, dim=2), torch.stack(self.ego_anchor_queue, dim=2)], dim=1,
        )
        period = torch.cat([self.period, self.ego_period], dim=1)
        age = torch.arange(len(self.anchor_queue), 0, -1, device=feature.device)
        return ego_feature, ego_anchor, hist_feature, hist_anchor, age > period[..., None]

    def cache(self, ego_feature, ego_status, det_output, metas):
        self.metas = {"T_global": metas["T_global"]}
        self.prev_instance_id = det_output["instance_id"]
        self.prev_confidence = det_output["classification"][-1].sigmoid().amax(dim=-1)
        self.prev_ego_status = ego_status
        self.ego_feature_queue[-1] = ego_feature


def sine_embedding(position, dims):
    """Encode trajectory endpoints as the sine/cosine features used by Stage 2."""
    half = dims // 2
    index = torch.arange(half, device=position.device, dtype=torch.float32)
    scale = 10000 ** (2 * (index // 2) / half)
    xy = position[..., None] * (2 * math.pi) / scale
    pairs = torch.stack([xy[..., 0::2].sin(), xy[..., 1::2].cos()], dim=-1)
    return pairs.flatten(-2).flip(-2).flatten(-2)


class MotionPlanningHead(nn.Module):
    """Fuse tracked object history and map context to predict agent and ego motion."""

    DECODER_ROUND = ("temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm")

    def __init__(self, config, *, tilelang_enabled=False, pytorch_factory=_pytorch_module):
        super().__init__()
        self.config = config
        self.tilelang_enabled = tilelang_enabled
        dims = config.embed_dims
        self.instance_queue = InstanceQueue(config)
        self.fc_before = nn.Linear(dims, 2 * dims, bias=False)
        self.fc_after = nn.Linear(2 * dims, dims, bias=False)
        self.motion_anchor = nn.Parameter(
            torch.empty(len(config.class_names), config.motion_modes, config.motion_steps, 2),
            requires_grad=False,
        )
        self.plan_anchor = nn.Parameter(
            torch.empty(3, config.plan_modes, config.plan_steps, 2), requires_grad=False,
        )
        self.motion_anchor_encoder = nn.Sequential(*linear_relu_ln(dims, 1, 1), nn.Linear(dims, dims))
        self.plan_anchor_encoder = nn.Sequential(*linear_relu_ln(dims, 1, 1), nn.Linear(dims, dims))

        self.operation_order = list(self.DECODER_ROUND) * config.motion_decoder_layers + ["refine"]
        ffn = AsymmetricFFN if tilelang_enabled else partial(pytorch_factory, AsymmetricFFN)
        refinement = MotionRefinement if tilelang_enabled else partial(pytorch_factory, MotionRefinement)

        def attention(width, *, sequence_attention=False):
            if tilelang_enabled:
                return ResidualAttention(width, config.num_groups)
            return pytorch_factory(
                ResidualAttention, width, config.num_groups,
                use_fp16=config.use_fp16 and not sequence_attention,
                sequence_attention=sequence_attention,
            )

        factories = {
            "temp_gnn": lambda: attention(dims * 2, sequence_attention=True),
            "gnn": lambda: attention(dims * 2),
            "norm": lambda: LayerNorm(dims) if tilelang_enabled else nn.LayerNorm(dims),
            "cross_gnn": lambda: attention(dims),
            "ffn": lambda: ffn(dims, dims, dims * 2),
            "refine": lambda: refinement(config),
        }
        self.layers = nn.ModuleList(factories[op]() for op in self.operation_order)

    def attend(self, layer, query, key, query_pos, key_pos, padding=None):
        return self.fc_after(layer(
            torch.cat([query, query_pos], dim=-1),
            torch.cat([key, key_pos], dim=-1),
            self.fc_before(key),
            key_padding_mask=padding,
        ))

    def forward(self, detection, map_output, feature_maps, metas, anchor_encoder, bank):
        cfg = self.config
        feature = detection["instance_feature"]
        position = detection["anchor_embed"]
        det_scores = detection["classification"][-1].sigmoid()
        det_anchor = detection["prediction"][-1]
        _, (det_feature, det_position) = topk(
            det_scores.amax(dim=-1), cfg.motion_det_queries, feature, position
        )
        _, (map_feature, map_position) = topk(
            map_output["classification"][-1].sigmoid().amax(dim=-1),
            cfg.motion_map_queries, map_output["instance_feature"], map_output["anchor_embed"],
        )

        queue = self.instance_queue
        ego, ego_box, history, history_boxes, padding = queue.get(
            detection, feature_maps, metas, bank.mask, bank.anchor_handler
        )
        ego_position = anchor_encoder(ego_box)
        hist_position = anchor_encoder(history_boxes).flatten(0, 1)
        history = history.flatten(0, 1)
        padding = padding.flatten(0, 1)

        # Rotate agent-centric motion anchors to LiDAR axes before embedding the endpoint.
        motion_anchor = self.motion_anchor[det_scores.argmax(dim=-1)][..., -1, :]
        yaw = torch.atan2(det_anchor[..., SIN_YAW], det_anchor[..., COS_YAW])
        cos, sin = yaw.cos(), yaw.sin()
        rotation = torch.stack((torch.stack((cos, sin)), torch.stack((-sin, cos))))
        endpoint = torch.einsum("abcj,jkab->abck", motion_anchor, rotation)
        motion_mode = self.motion_anchor_encoder(sine_embedding(endpoint, cfg.embed_dims))
        plan_mode = self.plan_anchor_encoder(
            sine_embedding(self.plan_anchor[..., -1, :], cfg.embed_dims)
        ).flatten(0, 1)[None, None]

        selected_feature = torch.cat([det_feature, ego], dim=1)
        selected_position = torch.cat([det_position, ego_position], dim=1)
        feature = torch.cat([feature, ego], dim=1)
        position = torch.cat([position, ego_position], dim=1)
        pred_motion, pred_plan = {}, {}
        for op, layer in zip(self.operation_order, self.layers):
            if op == "temp_gnn":
                feature = self.attend(
                    layer, feature.flatten(0, 1).unsqueeze(1), history,
                    position.flatten(0, 1).unsqueeze(1), hist_position, padding,
                ).reshape_as(feature)
            elif op == "gnn":
                feature = self.attend(layer, feature, selected_feature, position, selected_position)
            elif op == "cross_gnn":
                feature = layer(feature, key=map_feature, query_pos=position, key_pos=map_position)
            elif op == "refine":
                embedded = feature + position
                motion_score, motion, plan_score, plan, ego_status = layer(
                    motion_mode + embedded[:, :-1, None], plan_mode + embedded[:, -1:, None],
                    embedded[:, -1:],
                )
                pred_motion = dict(classification=[motion_score], prediction=[motion])
                pred_plan = dict(classification=[plan_score], prediction=[plan])
            else:
                feature = layer(feature)

        queue.cache(feature[:, -1:], ego_status, detection, metas)
        pred_motion.update(period=queue.period, anchor_queue=queue.anchor_queue)
        pred_plan.update(period=queue.ego_period, anchor_queue=queue.ego_anchor_queue)
        return pred_motion, pred_plan


def decode_box(box):
    """Convert log extents and sine/cosine heading to the output box layout."""
    yaw = torch.atan2(box[..., SIN_YAW], box[..., COS_YAW])
    return torch.cat([box[..., :3], box[..., 3:6].exp(), yaw[..., None], box[..., VX:]], dim=-1)

def decode_map(map_output, num_queries):
    """Decode the top map scores as polylines, labels, and confidence arrays."""
    logits = map_output["classification"][-1]
    _, _, classes = logits.shape
    scores, indices = logits.sigmoid().flatten(1).topk(num_queries, dim=1)
    points = map_output["prediction"][-1].unflatten(-1, (-1, 2))
    return [
        dict(
            vectors=list(points[i, sample_indices // classes].cpu().numpy()),
            scores=scores[i].cpu().numpy(),
            labels=(sample_indices % classes).cpu().numpy(),
        )
        for i, sample_indices in enumerate(indices)
    ]

def decode_detection_and_motion(detection, motion, num_outputs):
    """Select detections, then align motion trajectories and history with those boxes."""
    scores, labels = detection["classification"][-1].sigmoid().max(dim=-1)
    cls_scores, indices = scores.topk(num_outputs, dim=1)
    centerness = detection["quality"][-1][..., CNS].gather(1, indices)
    scores, order = (cls_scores * centerness.sigmoid()).sort(dim=1, descending=True)
    indices = indices.gather(1, order)
    history = torch.stack(motion["anchor_queue"], dim=2)
    results = []
    for i, selected in enumerate(indices):
        boxes = decode_box(detection["prediction"][-1][i, selected])
        trajectories = motion["prediction"][-1][i, selected].cumsum(dim=-2)
        trajectories = trajectories + boxes[:, None, None, :2]
        results.append(dict(
            boxes_3d=boxes.cpu(),
            scores_3d=scores[i].cpu(),
            labels_3d=labels[i, selected].cpu(),
            # Match the original PKL, which stores these before the centerness sort.
            cls_scores=cls_scores[i].cpu(),
            instance_ids=detection["instance_id"][i, selected].cpu(),
            trajs_3d=trajectories.cpu(),
            trajs_score=motion["classification"][-1][i, selected].sigmoid().cpu(),
            anchor_queue=decode_box(history[i, selected]).cpu(),
            period=motion["period"][i, selected].cpu(),
        ))
    return results


def corners_in_box(reference, boxes):
    """Check whether a ground-plane corner lies inside the reference rectangle."""
    ref_yaw = reference[:, YAW]
    cos, sin = (-ref_yaw).cos(), (-ref_yaw).sin()
    rotation = torch.stack((torch.stack((cos, sin)), torch.stack((-sin, cos))))
    center = torch.einsum("ij,jki->ik", boxes[:, :2] - reference[:, :2], rotation)

    # The reference computes corners in double precision after evaluating yaw trig.
    yaw = boxes[:, YAW] - ref_yaw
    cos, sin = yaw.cos().double(), yaw.sin().double()
    rotation = torch.stack((torch.stack((cos, -sin), dim=-1), torch.stack((sin, cos), dim=-1)), dim=1)
    signs = boxes.new_tensor([[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]])
    corners = boxes[:, None, 3:5].double() * signs
    corners = (rotation[:, None] @ corners[..., None]).squeeze(-1) + center[:, None]
    return (corners.abs() <= reference[:, None, 3:5] / 2).all(dim=-1).any(dim=-1)


def check_collision(boxes1, boxes2):
    """Apply the same bidirectional corner overlap test to two sets of boxes."""
    return corners_in_box(boxes1, boxes2) | corners_in_box(boxes2, boxes1)


class HierarchicalPlanningDecoder:
    """Choose the navigation command and rank ego modes by predicted collision."""

    def __init__(self, config):
        self.config = config
        self.ego_fut_ts = config.plan_steps
        self.ego_fut_mode = config.plan_modes
        self.use_rescore = config.planning_rescore

    def decode(
        self,
        det_output,
        motion_output,
        planning_output,
        data,
    ):
        classification = planning_output['classification'][-1]
        prediction = planning_output['prediction'][-1]
        bs = classification.shape[0]
        classification = classification.reshape(bs, 3, self.ego_fut_mode)
        prediction = prediction.reshape(bs, 3, self.ego_fut_mode, self.ego_fut_ts, 2).cumsum(dim=-2)
        classification, final_planning = self.select(det_output, motion_output, classification, prediction, data)
        anchor_queue = planning_output["anchor_queue"]
        anchor_queue = torch.stack(anchor_queue, dim=2)
        period = planning_output["period"]
        output = []
        for i, (cls, pred) in enumerate(zip(classification, prediction)):
            output.append(
                {
                    "planning_score": cls.sigmoid().cpu(),
                    "planning": pred.cpu(),
                    "final_planning": final_planning[i].cpu(),
                    "ego_period": period[i].cpu(),
                    "ego_anchor_queue": decode_box(anchor_queue[i]).cpu(),
                }
            )

        return output

    def select(
        self,
        det_output,
        motion_output,
        plan_cls,
        plan_reg,
        data,
    ):
        det_classification = det_output["classification"][-1].sigmoid()
        det_anchors = det_output["prediction"][-1]
        det_confidence = det_classification.max(dim=-1).values
        motion_cls = motion_output["classification"][-1].sigmoid()
        motion_reg = motion_output["prediction"][-1]

        # Use the supplied navigation command to select its trajectory modes.
        bs = motion_cls.shape[0]
        bs_indices = torch.arange(bs, device=motion_cls.device)
        cmd = data['gt_ego_fut_cmd'].argmax(dim=-1)
        plan_cls_full = plan_cls.detach().clone()
        plan_cls = plan_cls[bs_indices, cmd]
        plan_reg = plan_reg[bs_indices, cmd]

        # Re-rank the modes by the predicted interaction with surrounding agents.
        if self.use_rescore:
            plan_cls = self.rescore(
                plan_cls,
                plan_reg,
                motion_cls,
                motion_reg,
                det_anchors,
                det_confidence,
            )
        plan_cls_full[bs_indices, cmd] = plan_cls
        mode_idx = plan_cls.argmax(dim=-1)
        final_planning = plan_reg[bs_indices, mode_idx]
        return plan_cls_full, final_planning

    def rescore(
        self,
        plan_cls,
        plan_reg,
        motion_cls,
        motion_reg,
        det_anchors,
        det_confidence,
    ):
        cfg = self.config

        def cat_with_zero(traj):
            zeros = traj.new_zeros(traj.shape[:-2] + (1, 2))
            traj_cat = torch.cat([zeros, traj], dim=-2)
            return traj_cat

        def get_yaw(traj, start_yaw=math.pi / 2):
            yaw = traj.new_zeros(traj.shape[:-1])
            yaw[..., 1:-1] = torch.atan2(
                traj[..., 2:, 1] - traj[..., :-2, 1],
                traj[..., 2:, 0] - traj[..., :-2, 0],
            )
            yaw[..., -1] = torch.atan2(
                traj[..., -1, 1] - traj[..., -2, 1],
                traj[..., -1, 0] - traj[..., -2, 0],
            )
            yaw[..., 0] = start_yaw
            # for static object, estimated future yaw would be unstable
            start = traj[..., 0, :]
            end = traj[..., -1, :]
            dist = torch.linalg.norm(end - start, dim=-1)
            mask = dist < cfg.planning_static_distance
            start_yaw = yaw[..., 0].unsqueeze(-1)
            yaw = torch.where(
                mask.unsqueeze(-1),
                start_yaw,
                yaw,
            )
            return yaw.unsqueeze(-1)

        # Reconstruct future ego boxes from each planned trajectory.
        bs = plan_reg.shape[0]
        plan_reg_cat = cat_with_zero(plan_reg)
        ego_box = det_anchors.new_zeros((bs, self.ego_fut_mode, self.ego_fut_ts + 1, 7))
        ego_box[..., [X, Y]] = plan_reg_cat
        ego_box[..., [W, L, H]] = ego_box.new_tensor(cfg.planning_ego_box) * cfg.planning_box_scale
        ego_box[..., [YAW]] = get_yaw(plan_reg_cat)

        # Reconstruct the highest-scoring agent trajectories as future boxes.
        motion_reg = motion_reg[..., :self.ego_fut_ts, :].cumsum(-2)
        motion_reg = cat_with_zero(motion_reg) + det_anchors[:, :, None, None, :2]
        _, motion_mode_idx = torch.topk(motion_cls, 1, dim=-1)
        motion_mode_idx = motion_mode_idx[..., None, None].repeat(1, 1, 1, self.ego_fut_ts + 1, 2)
        motion_reg = torch.gather(motion_reg, 2, motion_mode_idx)

        motion_box = motion_reg.new_zeros(motion_reg.shape[:-1] + (7,))
        motion_box[..., [X, Y]] = motion_reg
        motion_box[..., [W, L, H]] = det_anchors[..., None, None, [W, L, H]].exp()
        box_yaw = torch.atan2(
            det_anchors[..., SIN_YAW],
            det_anchors[..., COS_YAW],
        )
        motion_box[..., [YAW]] = get_yaw(motion_reg, box_yaw.unsqueeze(-1))

        filter_mask = det_confidence < cfg.planning_agent_score_threshold
        motion_box[filter_mask] = 1e6

        ego_box = ego_box[..., 1:, :]
        motion_box = motion_box[..., 1:, :]

        bs, num_ego_mode, ts, _ = ego_box.shape
        bs, num_anchor, num_motion_mode, ts, _ = motion_box.shape
        ego_box = ego_box[:, None, None].repeat(1, num_anchor, num_motion_mode, 1, 1, 1).flatten(0, -2)
        motion_box = motion_box.unsqueeze(3).repeat(1, 1, 1, num_ego_mode, 1, 1).flatten(0, -2)

        # Keep the original offsets on the first two flattened box rows.
        ego_box[0] += cfg.planning_box_offset * torch.cos(ego_box[6])
        ego_box[1] += cfg.planning_box_offset * torch.sin(ego_box[6])
        col = check_collision(ego_box, motion_box)
        col = col.reshape(bs, num_anchor, num_motion_mode, num_ego_mode, ts).permute(0, 3, 1, 2, 4)
        col = col.flatten(2, -1).any(dim=-1)
        all_col = col.all(dim=-1)
        col[all_col] = False  # Keep the original ranking when every mode collides.
        score_offset = col.float() * -999
        plan_cls = plan_cls + score_offset
        return plan_cls

class SparseDriveHead(nn.Module):
    """Combine four Stage 2 tasks into the repository's per-frame result dictionary."""

    def __init__(
        self, config, *, tilelang_enabled=False,
        pytorch_factory=_pytorch_module,
    ):
        super().__init__()
        self.det_head = SparseHead(
            config, is_box=True, tilelang_enabled=tilelang_enabled,
            pytorch_factory=pytorch_factory,
        )
        self.map_head = SparseHead(
            config, is_box=False, tilelang_enabled=tilelang_enabled, pytorch_factory=pytorch_factory,
        )
        self.motion_plan_head = MotionPlanningHead(
            config, tilelang_enabled=tilelang_enabled, pytorch_factory=pytorch_factory,
        )
        self.planning_decoder = HierarchicalPlanningDecoder(config)
        self.config = config

    def forward(self, features, metas):
        det = self.det_head(features, metas)
        map_output = self.map_head(features, metas)
        motion, plan = self.motion_plan_head(
            det, map_output, features, metas, self.det_head.anchor_encoder, self.det_head.instance_bank
        )
        det_motion = decode_detection_and_motion(det, motion, self.config.detection_outputs)
        vectors = decode_map(map_output, self.config.map_anchors)
        planning = self.planning_decoder.decode(det, motion, plan, metas)
        return [
            {"img_bbox": {**det_and_motion, **map_vectors, **plan_result}}
            for det_and_motion, map_vectors, plan_result in zip(det_motion, vectors, planning)
        ]


def _fpn_shapes(config: SparseDriveConfig, batches: int) -> tuple[list[tuple[int, int, int, int]], int]:
    """Return the four ResNet output shapes and the flattened camera batch."""
    image_width, image_height = config.input_size
    stage_shapes = []
    for stage, channels in enumerate(config.backbone_widths):
        stride = 2 ** (stage + 2)
        height = math.ceil(image_height / stride)
        width = math.ceil(image_width / stride)
        stage_shapes.append((batches * config.num_cameras, channels * 4, height, width))
    return stage_shapes, batches * config.num_cameras


def _validate_fpn_shapes(config: SparseDriveConfig, batches: int) -> tuple[list, list]:
    """Validate the bounded static shape used by this first board module."""
    inputs, flat_batch = _fpn_shapes(config, batches)
    outputs = [(flat_batch, config.embed_dims, shape[2], shape[3]) for shape in inputs]
    for shape in (*inputs, *outputs):
        _, channels, height, width = shape
        rows = flat_batch * height * width
        if channels % CONV_BLOCK_N or rows % CONV_BLOCK_M:
            raise ValueError(
                "Hexagon FPN currently requires channel counts divisible by 64 "
                "and flattened spatial rows divisible by 32. "
                f"Unsupported tensor shape: {shape}"
            )
    for lower, upper in zip(outputs, outputs[1:]):
        if lower[2] != 2 * upper[2] or lower[3] != 2 * upper[3]:
            raise ValueError("Hexagon FPN requires adjacent feature levels to differ by exactly 2x")
    return inputs, outputs


class HexagonModelRuntime:
    """Own the Hexagon session, loaded kernels, and resident model buffers."""

    def __init__(self, target: str = "hexagon"):
        self.target = target
        self._definitions: list[tuple[str, object, list[int]]] = []
        self._indices: dict[str, int] = {}
        self._buffers = []
        self.session = None

    def register_kernel(self, name: str, function, output_indices: list[int]) -> None:
        if self.session is not None:
            raise RuntimeError("Register every module kernel before preparing the shared runtime")
        if name in self._indices:
            raise ValueError(f"Kernel is already registered: {name}")
        self._indices[name] = len(self._definitions)
        self._definitions.append((name, function, output_indices))

    def prepare(self) -> None:
        if self.session is not None:
            return
        if not self._definitions:
            raise RuntimeError("No TileLang module kernels were registered")
        from tilelang.hexagon.runtime.session import Session

        kernels = [(function, outputs) for _, function, outputs in self._definitions]
        self.session = Session(kernels, target=self.target)

    def buffer(self, nbytes: int):
        if self.session is None:
            raise RuntimeError("Prepare the shared runtime before allocating board buffers")
        buffer = self.session.buffer(nbytes)
        self._buffers.append(buffer)
        return buffer

    def kernel(self, name: str):
        if self.session is None:
            raise RuntimeError("Prepare the shared runtime before launching kernels")
        return self.session.kernels[self._indices[name]]

    def _sequence_runs(self, operations):
        if self.session is None:
            raise RuntimeError("Prepare the shared runtime before binding a sequence")
        from tilelang.hexagon.runtime.sequence import Run

        return tuple(Run(self.kernel(name), args) for name, args in operations)

    def validate_sequence(self, operations) -> None:
        """Check argument counts, resident buffers, and wire limits locally."""
        from tilelang.hexagon.runtime.sequence import encode

        runs = self._sequence_runs(operations)
        encode(self.session, runs)

    def run_sequence(self, operations):
        runs = self._sequence_runs(operations)
        return self.session.run_sequence(runs)

    def close(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
        self._buffers.clear()


class ResNet(nn.Module):
    """Checkpoint-compatible ResNet with optional resident Hexagon execution."""

    def __init__(
        self,
        config: SparseDriveConfig,
        runtime: HexagonModelRuntime | None = None,
        *,
        batches: int = 1,
    ):
        super().__init__()
        stem_width = config.backbone_widths[0]
        self.conv1 = nn.Conv2d(3, stem_width, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_width)
        self.stage_names = []
        in_channels = stem_width
        for index, (channels, num_blocks) in enumerate(zip(config.backbone_widths, config.backbone_blocks)):
            blocks = [Bottleneck(in_channels, channels, 1 if index == 0 else 2)]
            in_channels = channels * 4
            blocks.extend(Bottleneck(in_channels, channels, 1) for _ in range(num_blocks - 1))
            name = f"layer{index + 1}"
            self.add_module(name, nn.Sequential(*blocks))
            self.stage_names.append(name)
        self.config = config
        self.runtime = runtime
        self.batches = batches
        self.flat_batch = batches * config.num_cameras
        width, height = config.input_size
        self.input_shape = (self.flat_batch, 3, height, width)
        self._device_buffers: dict[str, object] = {}
        self._operations: list[dict] = []
        self._activation_shapes: dict[str, tuple[int, int, int, int]] = {}
        self._weight_sources: dict[str, tuple[nn.Conv2d, nn.BatchNorm2d]] = {}
        self._weight_buffers: dict[str, tuple[str, str]] = {}
        self._stage_output_names: list[str] = []
        if runtime is not None:
            self._build_graph()

    @staticmethod
    def _conv_values(conv: nn.Conv2d):
        if conv.groups != 1 or conv.dilation != (1, 1):
            raise ValueError("Hexagon ResNet supports non-grouped, unit-dilation convolutions")
        return (
            int(conv.kernel_size[0]),
            int(conv.padding[0]),
            int(conv.stride[0]),
        )

    def _register_conv_parameters(
        self, label: str, conv: nn.Conv2d, batch_norm: nn.BatchNorm2d
    ) -> tuple[str, str]:
        self._weight_sources[label] = (conv, batch_norm)
        buffers = (f"{label}.weight", f"{label}.bias")
        self._weight_buffers[label] = buffers
        return buffers

    def _register_conv(
        self,
        label: str,
        conv: nn.Conv2d,
        batch_norm: nn.BatchNorm2d,
        source: str,
        residual: str | None,
        relu: bool,
    ) -> str:
        batch, input_channels, height, width = self._activation_shapes[source]
        kernel_size, padding, stride = self._conv_values(conv)
        output_height = (height + 2 * padding - kernel_size) // stride + 1
        output_width = (width + 2 * padding - kernel_size) // stride + 1
        output_shape = (batch, conv.out_channels, output_height, output_width)
        output = f"{label}.output"
        self._activation_shapes[output] = output_shape
        kernel_name = (
            f"resnet.conv.b{batch}.i{input_channels}.o{conv.out_channels}."
            f"s{height}x{width}.k{kernel_size}.p{padding}.s{stride}."
            f"r{int(relu)}.a{int(residual is not None)}"
        )
        if kernel_name not in {entry["kernel"] for entry in self._operations}:
            kernel = make_conv2d(
                batch,
                input_channels,
                conv.out_channels,
                height,
                width,
                kernel_size,
                padding,
                stride=stride,
                relu=relu,
                residual_add=residual is not None,
                name=kernel_name,
            )
            self.runtime.register_kernel(kernel_name, kernel, [4])
        self._register_conv_parameters(label, conv, batch_norm)
        self._operations.append({
            "kind": "conv",
            "name": label,
            "kernel": kernel_name,
            "input": source,
            "residual": residual,
            "output": output,
        })
        return output

    def _register_bottleneck_tail(
        self, prefix: str, block: Bottleneck, source: str, residual: str
    ) -> str:
        batch, input_channels, height, width = self._activation_shapes[source]
        kernel_size, padding, stride = self._conv_values(block.conv2)
        conv3_kernel, conv3_padding, conv3_stride = self._conv_values(block.conv3)
        if (conv3_kernel, conv3_padding, conv3_stride) != (1, 0, 1):
            raise ValueError("Fused ResNet bottleneck tails require a stride-1 1x1 conv3")

        middle_channels = block.conv2.out_channels
        output_channels = block.conv3.out_channels
        output_height = (height + 2 * padding - kernel_size) // stride + 1
        output_width = (width + 2 * padding - kernel_size) // stride + 1
        output = f"{prefix}.conv3.output"
        self._activation_shapes[output] = (
            batch, output_channels, output_height, output_width
        )
        kernel_name = (
            f"resnet.conv2_conv3.b{batch}.i{input_channels}.m{middle_channels}.o{output_channels}."
            f"s{height}x{width}.k{kernel_size}.p{padding}.s{stride}"
        )
        if kernel_name not in {entry["kernel"] for entry in self._operations}:
            kernel = make_resnet_bottleneck_tail(
                batch,
                input_channels,
                middle_channels,
                output_channels,
                height,
                width,
                kernel_size,
                padding,
                stride=stride,
                name=kernel_name,
            )
            self.runtime.register_kernel(kernel_name, kernel, [6])

        conv2_name = f"{prefix}.conv2"
        conv3_name = f"{prefix}.conv3"
        self._register_conv_parameters(conv2_name, block.conv2, block.bn2)
        self._register_conv_parameters(conv3_name, block.conv3, block.bn3)
        self._operations.append({
            "kind": "conv_pair",
            "name": prefix,
            "conv2": conv2_name,
            "conv3": conv3_name,
            "kernel": kernel_name,
            "input": source,
            "residual": residual,
            "output": output,
        })
        return output

    def _register_pool(self, source: str) -> str:
        batch, channels, height, width = self._activation_shapes[source]
        output_height = (height + 1) // 2
        output_width = (width + 1) // 2
        output_shape = (batch, channels, output_height, output_width)
        output = "stem.maxpool.output"
        self._activation_shapes[output] = output_shape
        kernel_name = f"resnet.maxpool.b{batch}.c{channels}.s{height}x{width}"
        kernel = make_maxpool2d(batch, channels, height, width, name=kernel_name)
        self.runtime.register_kernel(kernel_name, kernel, [1])
        self._operations.append({"kind": "maxpool", "kernel": kernel_name, "input": source, "output": output})
        return output

    def _build_graph(self) -> None:
        input_id = "image"
        self._activation_shapes[input_id] = self.input_shape
        current = self._register_conv(
            "stem.conv1", self.conv1, self.bn1, input_id, None, relu=True
        )
        current = self._register_pool(current)
        for stage_name in self.stage_names:
            stage = getattr(self, stage_name)
            for block_index, block in enumerate(stage):
                prefix = f"{stage_name}.block{block_index}"
                skip = current
                branch = self._register_conv(
                    f"{prefix}.conv1", block.conv1, block.bn1, current, None, relu=True
                )
                if not isinstance(block.downsample, nn.Identity):
                    skip = self._register_conv(
                        f"{prefix}.downsample", block.downsample[0], block.downsample[1],
                        current, None, relu=False,
                    )
                current = self._register_bottleneck_tail(prefix, block, branch, skip)
            self._stage_output_names.append(current)

    def prepare(self, packed_weights=None) -> None:
        if self.runtime.session is None:
            raise RuntimeError("Prepare the shared runtime before allocating ResNet buffers")
        if self._device_buffers:
            return
        if packed_weights is None:
            packed_weights = {
                label: convert.SparseDriveWeightPacker.pack_conv_batch_norm(conv, batch_norm)
                for label, (conv, batch_norm) in self._weight_sources.items()
            }
        max_activation_bytes = max(math.prod(shape) * 2 for shape in self._activation_shapes.values())
        self._device_buffers["zero"] = self.runtime.buffer(max_activation_bytes)
        for name, shape in self._activation_shapes.items():
            self._device_buffers[name] = self.runtime.buffer(math.prod(shape) * 2)
        for label, (weight, bias) in packed_weights.items():
            weight_name, bias_name = self._weight_buffers[label]
            weight_buffer = self.runtime.buffer(weight.numel() * weight.element_size())
            bias_buffer = self.runtime.buffer(bias.numel() * bias.element_size())
            weight_buffer.write(weight)
            bias_buffer.write(bias)
            self._device_buffers[weight_name] = weight_buffer
            self._device_buffers[bias_name] = bias_buffer

    def _write_images(self, images: torch.Tensor) -> None:
        if not self._device_buffers:
            raise RuntimeError("Call SparseDrive.prepare() before Hexagon ResNet inference")
        if tuple(images.shape) != self.input_shape:
            raise ValueError(f"Expected ResNet input {self.input_shape}, got {tuple(images.shape)}")
        if images.device.type != "cpu":
            raise ValueError("Hexagon ResNet expects a host CPU image tensor")
        self._device_buffers["image"].write(images.to(FP16).contiguous())

    def enqueue(self, images: torch.Tensor, operations: list) -> list:
        self._write_images(images)
        return self._enqueue_stages(operations, self._device_buffers.__getitem__)

    def _enqueue_stages(self, operations: list, buffer) -> list:
        for operation in self._operations:
            source = buffer(operation["input"])
            output = buffer(operation["output"])
            if operation["kind"] == "conv":
                weight, bias = self._weight_buffers[operation["name"]]
                residual = buffer(operation["residual"] or "zero")
                args = (source, buffer(weight), buffer(bias), residual, output)
            elif operation["kind"] == "conv_pair":
                conv2_weight, conv2_bias = self._weight_buffers[operation["conv2"]]
                conv3_weight, conv3_bias = self._weight_buffers[operation["conv3"]]
                args = (
                    source, buffer(conv2_weight), buffer(conv2_bias),
                    buffer(conv3_weight), buffer(conv3_bias),
                    buffer(operation["residual"]), output,
                )
            else:
                args = (source, output)
            operations.append((operation["kernel"], args))
        return [buffer(name) for name in self._stage_output_names]

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Run the standalone backbone with host tensors at its boundary."""
        operations = []
        self.enqueue(images, operations)
        self.runtime.run_sequence(operations)
        return [self.read_buffer(name) for name in self._stage_output_names]

    def read_buffer(self, name_or_buffer) -> torch.Tensor:
        if isinstance(name_or_buffer, str):
            buffer = self._device_buffers[name_or_buffer]
            shape = self._activation_shapes[name_or_buffer]
        else:
            buffer = name_or_buffer
            name = next(name for name in self._stage_output_names if self._device_buffers[name] is buffer)
            shape = self._activation_shapes[name]
        raw = buffer.read()
        return torch.frombuffer(bytearray(raw), dtype=FP16).reshape(shape).to(torch.float32)


class FPN(nn.Module):
    """Checkpoint-compatible FPN with optional persistent Hexagon execution."""

    def __init__(
        self,
        config: SparseDriveConfig,
        runtime: HexagonModelRuntime | None = None,
        *,
        batches: int = 1,
    ):
        super().__init__()
        dims = config.embed_dims
        self.lateral_convs = nn.ModuleList(
            FPNConv(width * 4, dims, 1) for width in config.backbone_widths
        )
        self.fpn_convs = nn.ModuleList(FPNConv(dims, dims, 3) for _ in self.lateral_convs)
        self.config = config
        self.runtime = runtime
        self.batches = batches
        if runtime is not None:
            self.input_shapes, self.output_shapes = _validate_fpn_shapes(config, batches)
        else:
            self.input_shapes = self.output_shapes = None
        self._device_buffers: dict[str, object] = {}
        self._prepared = False
        self.kernel_names = {}
        if runtime is not None:
            self._register_kernels()

    def _register_kernels(self) -> None:
        batch = self.input_shapes[0][0]
        channels = self.config.embed_dims
        for level in range(3):
            _, input_channels, height, width = self.input_shapes[level]
            merge_name = f"fpn.lateral_merge.{level}"
            lateral_merge = make_fpn_lateral_merge(
                batch, input_channels, channels, height, width,
                name=merge_name,
            )
            self.runtime.register_kernel(merge_name, lateral_merge, [4])
            self.kernel_names[merge_name] = merge_name

        _, input_channels, height, width = self.input_shapes[3]
        lateral_name = "fpn.lateral.3"
        lateral = make_conv2d(
            batch, input_channels, channels, height, width, 1, 0,
            name=lateral_name,
        )
        self.runtime.register_kernel(lateral_name, lateral, [4])
        self.kernel_names[lateral_name] = lateral_name

        for level, (_, _, height, width) in enumerate(self.output_shapes):
            fpn_name = f"fpn.output.{level}"
            fpn_conv = make_conv2d(
                batch, channels, channels, height, width, 3, 1,
                name=fpn_name,
            )
            self.runtime.register_kernel(fpn_name, fpn_conv, [4])
            self.kernel_names[fpn_name] = fpn_name

    def prepare(self, packed_weights=None) -> None:
        """Allocate buffers and upload every packed FPN parameter once."""
        if self._prepared:
            return
        if self.runtime.session is None:
            raise RuntimeError("Prepare the shared HexagonModelRuntime before preparing FPN")

        if packed_weights is None:
            packed_weights = convert.SparseDriveWeightPacker.pack_fpn(self)

        for level, shape in enumerate(self.input_shapes):
            self._device_buffers[f"input.{level}"] = self.runtime.buffer(math.prod(shape) * 2)
        for level, shape in enumerate(self.output_shapes):
            self._device_buffers[f"output.{level}"] = self.runtime.buffer(math.prod(shape) * 2)
            if level == 3:
                self._device_buffers["lateral.3"] = self.runtime.buffer(math.prod(shape) * 2)
        max_output_bytes = max(math.prod(shape) * 2 for shape in self.output_shapes)
        self._device_buffers["zero"] = self.runtime.buffer(max_output_bytes)
        for level, shape in enumerate(self.output_shapes[:3]):
            self._device_buffers[f"merge.{level}"] = self.runtime.buffer(math.prod(shape) * 2)

        for name, tensor in packed_weights.items():
            buffer = self.runtime.buffer(tensor.numel() * tensor.element_size())
            buffer.write(tensor)
            self._device_buffers[name] = buffer
        self._prepared = True

    def _enqueue_conv(self, operations: list, buffer, name: str, input_buffer, output_buffer) -> None:
        # The public kernel names are fpn.lateral.3 and fpn.output.N.
        family = "lateral_convs" if name.startswith("fpn.lateral") else "fpn_convs"
        level = int(name.rsplit(".", 1)[1])
        prefix = f"img_neck.{family}.{level}.conv"
        operations.append((name, (
            input_buffer,
            buffer(f"{prefix}.weight"),
            buffer(f"{prefix}.bias"),
            buffer("zero"),
            output_buffer,
        )))

    def _enqueue_lateral_merge(
        self, operations: list, buffer, level: int, input_buffer, high_buffer, output_buffer
    ) -> None:
        name = f"fpn.lateral_merge.{level}"
        prefix = f"img_neck.lateral_convs.{level}.conv"
        operations.append((name, (
            input_buffer,
            buffer(f"{prefix}.weight"),
            buffer(f"{prefix}.bias"),
            high_buffer,
            output_buffer,
        )))

    def enqueue_device(self, input_buffers: list, operations: list) -> list:
        if not self._prepared:
            raise RuntimeError("Call SparseDrive.prepare() before running the FPN")
        if len(input_buffers) != len(self.input_shapes):
            raise ValueError(f"Expected {len(self.input_shapes)} FPN inputs, received {len(input_buffers)}")
        for level, buffer in enumerate(input_buffers):
            if buffer.nbytes < math.prod(self.input_shapes[level]) * 2:
                raise ValueError(f"FPN input buffer {level} is smaller than its declared tensor shape")

        return self._enqueue_stages(input_buffers, operations, self._device_buffers.__getitem__)

    def _enqueue_stages(self, input_buffers: list, operations: list, buffer) -> list:
        high = buffer("lateral.3")
        self._enqueue_conv(
            operations,
            buffer,
            "fpn.lateral.3",
            input_buffers[3],
            high,
        )

        for level in (2, 1, 0):
            merged = buffer(f"merge.{level}")
            self._enqueue_lateral_merge(
                operations,
                buffer,
                level,
                input_buffers[level],
                high,
                merged,
            )
            high = merged

        for level in range(4):
            source = buffer("lateral.3" if level == 3 else f"merge.{level}")
            self._enqueue_conv(
                operations,
                buffer,
                f"fpn.output.{level}",
                source,
                buffer(f"output.{level}"),
            )
        return [buffer(f"output.{level}") for level in range(4)]

    def enqueue_host(self, features: list[torch.Tensor], operations: list) -> list:
        if len(features) != len(self.input_shapes):
            raise ValueError(f"Expected {len(self.input_shapes)} FPN inputs, received {len(features)}")
        input_buffers = []
        for level, (feature, expected) in enumerate(zip(features, self.input_shapes)):
            if tuple(feature.shape) != expected:
                raise ValueError(f"FPN input {level} has shape {tuple(feature.shape)}, expected {expected}")
            if feature.device.type != "cpu":
                raise ValueError("Hexagon FPN expects CPU tensors at its host boundary")
            input_buffer = self._device_buffers[f"input.{level}"]
            input_buffer.write(feature.to(FP16).contiguous())
            input_buffers.append(input_buffer)
        return self.enqueue_device(input_buffers, operations)

    def read_outputs(
        self,
        output_buffers: list | None = None,
        *,
        levels: tuple[int, ...] = (0, 1, 2, 3),
    ) -> list[torch.Tensor]:
        output_buffers = output_buffers or [self._device_buffers[f"output.{level}"] for level in range(4)]
        outputs = []
        for level in levels:
            raw = output_buffers[level].read()
            tensor = torch.frombuffer(bytearray(raw), dtype=FP16).reshape(self.output_shapes[level]).to(torch.float32)
            outputs.append(tensor)
        return outputs

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Run the standalone pyramid with host tensors at its boundary."""
        operations = []
        output_buffers = self.enqueue_host(features, operations)
        self.runtime.run_sequence(operations)
        return self.read_outputs(output_buffers)

    @torch.inference_mode()
    def compare_to_reference(
        self,
        reference_fpn: nn.Module,
        features: list[torch.Tensor],
        *,
        atol: float,
        rtol: float,
    ) -> list[dict]:
        """Run the PyTorch FPN and the board FPN on identical saved features."""
        expected = reference_fpn(features)
        actual = self.forward(features)
        comparisons = []
        for level, (reference_output, tilelang_output) in enumerate(zip(expected, actual)):
            difference = (reference_output.float() - tilelang_output.float()).abs()
            comparisons.append({
                "level": level,
                "max_abs_error": float(difference.max().item()),
                "allclose": bool(torch.allclose(reference_output.float(), tilelang_output.float(), atol=atol, rtol=rtol)),
            })
        return comparisons


class DeformableFeatureAggregation(nn.Module):
    """Checkpoint-compatible deformable aggregation with Hexagon kernel support."""

    def __init__(self, config, keypoint_generator):
        super().__init__()
        self.kps_generator = keypoint_generator
        self.num_pts = keypoint_generator.num_pts
        self.group_dims = config.embed_dims // config.num_groups
        dims = config.embed_dims
        self.output_proj = nn.Linear(dims, dims)
        self.camera_encoder = nn.Sequential(*linear_relu_ln(dims, 1, 2, 12))
        self.weights_fc = nn.Linear(dims, config.num_groups * len(config.backbone_blocks) * self.num_pts)
        self._hexagon = None

    def forward(self, instance_feature, anchor, anchor_embed, feature_maps, metas, *, operations):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before deformable aggregation")
        return self._hexagon(instance_feature, anchor, anchor_embed, feature_maps, metas, operations=operations)

    def register_kernels(self, config, runtime, batches, queries, *, box):
        self.runtime = runtime
        self.batches = batches
        self.queries = queries
        self.dims = config.embed_dims
        self.cameras = config.num_cameras
        self.groups = config.num_groups
        self.points = self.num_pts
        self.prefix = "dfa_det" if box else "dfa_map"
        self.feature_shapes = [
            (batches, self.cameras, self.dims, height, width)
            for _, _, height, width in _fpn_shapes(config, batches)[0]
        ]
        if len(self.feature_shapes) != 4:
            raise ValueError("TileLang deformable aggregation requires four FPN levels")

        rows = batches * queries
        camera_rows = batches * self.cameras
        point_generator = self.kps_generator
        offset_projection = getattr(point_generator, "learnable_fc", None)
        self.learned = 0 if offset_projection is None else offset_projection.out_features
        self.anchor_dims = 11 if box else config.map_points * 2
        extract, normalize, broadcast = make_deformable_camera_ops(
            batches, self.cameras, queries, self.dims, self.camera_encoder[2].eps,
            name=f"{self.prefix}_camera",
        )
        self._register("extract", extract, 1)
        self._register("norm", normalize, 3)
        self._register("broadcast", broadcast, 3)

        self._register_linear("camera0", camera_rows, self.camera_encoder[0], relu=True)
        self._register_linear("camera1", camera_rows, self.camera_encoder[3], relu=True)
        if offset_projection is not None:
            self._register_linear("offset", rows, offset_projection)
        self._register_linear("logits", rows * self.cameras, self.weights_fc)
        self._register_linear("output", rows, self.output_proj)

        grid_options = {"fixed_points": len(point_generator.fix_scale)} if box else {
            "repeats": point_generator.num_learnable_pts,
            "heights": len(point_generator.height_offsets),
        }
        self._register("grid", make_deformable_grid(
            batches, self.cameras, queries, self.points, self.anchor_dims, self.learned,
            box=box, name=f"{self.prefix}_grid", **grid_options,
        ), 5)
        self._register("softmax", make_deformable_softmax(
            batches, self.cameras, queries, self.points, self.groups, name=f"{self.prefix}_softmax",
        ), 1)
        for level, (_, _, _, height, width) in enumerate(self.feature_shapes):
            self._register(f"sample{level}", make_deformable_sample_level(
                batches, self.cameras, queries, self.points, self.groups, self.group_dims,
                height, width, level, name=f"{self.prefix}_sample{level}",
            ), 3)
        self._register("sum", make_deformable_sum(batches, queries, self.dims, name=f"{self.prefix}_sum"), 4)
        self._register("concat", make_feature_concat(
            rows, self.dims, name=f"{self.prefix}_concat",
        ), 2)

    def _register(self, name, kernel, output_index):
        self.runtime.register_kernel(f"{self.prefix}_{name}", kernel, [output_index])

    def _register_linear(self, name, rows, module, *, relu=False):
        self._register(name, make_deformable_linear(
            rows, module.in_features, module.out_features, relu=relu, name=f"{self.prefix}_{name}",
        ), 3)

    def prepare(self):
        rows = self.batches * self.queries
        camera_rows = self.batches * self.cameras
        logits_size = rows * self.cameras * 4 * self.points * self.groups
        sizes = {
            "offsets": rows * max(1, self.learned),
            "coefficients": camera_rows * 12,
            "camera_tmp": camera_rows * self.dims,
            "camera": camera_rows * self.dims,
            "camera_query": rows * self.cameras * self.dims,
            "grid": rows * self.cameras * self.points * 2,
            "logits": logits_size,
            "weights": logits_size,
            "fused": rows * self.dims,
            "out": rows * self.dims,
            "combined": rows * self.dims * 2,
            **{f"level{index}": rows * self.dims for index in range(4)},
        }
        # Use aligned views so all layers share scratch and stay below the session's buffer limit.
        offsets = {}
        extent = 0
        for name, count in sizes.items():
            offsets[name] = extent
            extent += (count * 4 + 127) // 128 * 128
        arena = self.runtime.buffer(extent)
        self.scratch = {name: arena.at(offsets[name], count * 4) for name, count in sizes.items()}

    def run(self, params, feature, anchor, position, feature_maps, metas, *, operations):
        scratch = self.scratch
        projection, image_wh = metas["projection_mat"], metas["image_wh"]

        def enqueue(name, *args):
            operations.append((f"{self.prefix}_{name}", args))

        def linear(name, src, dst):
            enqueue(name, src, params[f"{name}_weight"], params[f"{name}_bias"], scratch[dst])

        enqueue("extract", projection, scratch["coefficients"])
        linear("camera0", scratch["coefficients"], "camera_tmp")
        enqueue("norm", scratch["camera_tmp"], params["norm0_gamma"], params["norm0_beta"], scratch["camera"])
        linear("camera1", scratch["camera"], "camera_tmp")
        enqueue("norm", scratch["camera_tmp"], params["norm1_gamma"], params["norm1_beta"], scratch["camera"])
        enqueue("broadcast", feature, position, scratch["camera"], scratch["camera_query"])
        linear("logits", scratch["camera_query"], "logits")
        enqueue("softmax", scratch["logits"], scratch["weights"])
        if self.learned:
            linear("offset", feature, "offsets")
        enqueue("grid", anchor, scratch["offsets"], params["prior"], projection, image_wh, scratch["grid"])
        levels = [scratch[f"level{index}"] for index in range(4)]
        for index, (level, partial_output) in enumerate(zip(feature_maps, levels, strict=True)):
            enqueue(f"sample{index}", scratch["grid"], scratch["weights"], level, partial_output)
        enqueue("sum", *levels, scratch["fused"])
        linear("output", scratch["fused"], "out")
        enqueue("concat", scratch["out"], feature, scratch["combined"])
        return scratch["combined"]


class ResidualAttention(nn.Module):
    """Checkpoint-compatible residual attention with Hexagon kernel support."""

    def __init__(self, dims, groups):
        super().__init__()
        self.attn = nn.MultiheadAttention(dims, groups, batch_first=True)
        self._hexagon = None

    def forward(
        self, query, key, value, query_pos, key_pos, padding=None, *,
        project_value=True, operations, variant="self",
    ):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before residual attention")
        return self._hexagon(
            query, key, value, query_pos, key_pos, padding,
            project_value=project_value, operations=operations, variant=variant,
        )

    def register_kernels(
        self,
        runtime,
        batches,
        queries,
        *,
        prefix,
        key_lengths,
        value_pre=None,
        output_post=None,
        input_dims=None,
        box_input=False,
    ):
        self.runtime = runtime
        self.batches = batches
        self.queries = queries
        self.dims = self.attn.embed_dim
        self.heads = self.attn.num_heads
        self.prefix = prefix
        self.box = box_input or value_pre is not None
        self.input_dims = (
            value_pre.in_features if value_pre is not None
            else self.dims if input_dims is None
            else input_dims
        )
        # The head already owns these projections under the original checkpoint keys.
        object.__setattr__(self, "value_pre", value_pre)
        object.__setattr__(self, "output_post", output_post)
        self.output_dims = self.dims if output_post is None else output_post.out_features
        self.variants = {}
        for suffix, keys in key_lengths.items():
            self.variants[suffix] = self._register_variant(suffix, keys)

    def _register_variant(self, suffix, keys):
        prefix = f"{self.prefix}_{suffix}"
        rows = self.batches * self.queries
        key_rows = self.batches * keys
        self.runtime.register_kernel(
            f"{prefix}_prepare_q",
            make_attention_input(
                rows, self.input_dims, box=self.box,
                name=f"{prefix}_prepare_q",
            ),
            [2],
        )
        self.runtime.register_kernel(
            f"{prefix}_prepare_k",
            make_attention_input(
                key_rows, self.input_dims, box=self.box,
                name=f"{prefix}_prepare_k",
            ),
            [2],
        )
        self.runtime.register_kernel(
            f"{prefix}_q", make_deformable_linear(
                rows, self.dims, self.dims, name=f"{prefix}_q",
            ), [3],
        )
        self.runtime.register_kernel(
            f"{prefix}_k", make_deformable_linear(
                key_rows, self.dims, self.dims, name=f"{prefix}_k",
            ), [3],
        )
        self.runtime.register_kernel(
            f"{prefix}_v", make_deformable_linear(
                key_rows, self.dims, self.dims, name=f"{prefix}_v",
            ), [3],
        )
        if self.value_pre is not None:
            self.runtime.register_kernel(
                f"{prefix}_value_pre",
                make_deformable_linear(
                    key_rows, self.value_pre.in_features, self.value_pre.out_features,
                    name=f"{prefix}_value_pre",
                ),
                [3],
            )
        # Self and cross attention use the same online-softmax implementation.
        # This registration specializes it for this variant's fixed tensor sizes.
        self.runtime.register_kernel(
            f"{prefix}_attention",
            make_attention_flash(
                self.batches, self.queries, keys, self.dims, self.heads,
                name=f"{prefix}_attention",
            ),
            [4],
        )
        self.runtime.register_kernel(
            f"{prefix}_output",
            make_deformable_linear(
                rows, self.dims, self.dims, name=f"{prefix}_output",
            ),
            [3],
        )
        self.runtime.register_kernel(
            f"{prefix}_residual",
            make_feature_add(rows, self.dims, name=f"{prefix}_residual"),
            [2],
        )
        if self.output_post is not None:
            self.runtime.register_kernel(
                f"{prefix}_after",
                make_deformable_linear(
                    rows, self.output_post.in_features, self.output_post.out_features,
                    name=f"{prefix}_after",
                ),
                [3],
            )
        return {"keys": keys, "prefix": prefix, "scratch": None}

    def prepare(self):
        rows = self.batches * self.queries
        for variant in self.variants.values():
            key_rows = self.batches * variant["keys"]
            sizes = {
                "query_input": rows * self.dims * 4,
                "key_input": key_rows * self.dims * 4,
                "q": rows * self.dims * 4,
                "k": key_rows * self.dims * 4,
                "v": key_rows * self.dims * 4,
                "padding": key_rows,  # Session buffers are zeroed, so this is the unmasked default.
                "context": rows * self.dims * 4,
                "projected": rows * self.dims * 4,
                "out": rows * self.output_dims * 4,
            }
            if self.value_pre is not None:
                sizes["value_projected"] = key_rows * self.dims * 4
            if self.output_post is not None:
                sizes["residual"] = rows * self.dims * 4
            offsets = {}
            extent = 0
            for name, nbytes in sizes.items():
                offsets[name] = extent
                extent += (nbytes + 127) // 128 * 128
            arena = self.runtime.buffer(extent)
            variant["scratch"] = {name: arena.at(offsets[name], nbytes) for name, nbytes in sizes.items()}

    def run(
        self, params, query, key, value, query_pos, key_pos, padding, *,
        project_value, operations, variant,
    ):
        config = self.variants[variant]
        scratch = config["scratch"]

        def enqueue(name, *args):
            operations.append((f"{config['prefix']}_{name}", args))

        def projection(name, source, destination):
            enqueue(name, source, params[f"{name}_weight"], params[f"{name}_bias"], destination)

        query_input = scratch["query_input"]
        enqueue("prepare_q", query, query_pos, query_input)
        if key is None:
            key_input = query_input
        else:
            key_input = scratch["key_input"]
            enqueue("prepare_k", key, key_pos, key_input)
        projection("q", query_input, scratch["q"])
        projection("k", key_input, scratch["k"])
        if value is None:
            # First-frame temporal attention uses the self-attention default value.
            value = query_input if self.box else query
        elif project_value and self.value_pre is not None:
            projection("value_pre", value, scratch["value_projected"])
            value = scratch["value_projected"]
        projection("v", value, scratch["v"])
        enqueue("attention", scratch["q"], scratch["k"], scratch["v"],
                scratch["padding"] if padding is None else padding, scratch["context"])
        projection("output", scratch["context"], scratch["projected"])
        residual = scratch["out"] if self.output_post is None else scratch["residual"]
        enqueue("residual", scratch["projected"], query_input if self.box else query, residual)
        if self.output_post is not None:
            projection("after", residual, scratch["out"])
        return scratch["out"]


class LayerNorm(nn.LayerNorm):
    """Keep the standard LayerNorm parameter interface with optional Hexagon dispatch."""

    def __init__(self, normalized_shape):
        super().__init__(normalized_shape)
        self._hexagon = None

    def forward(self, x, *, operations):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before Hexagon LayerNorm")
        return self._hexagon(x, operations=operations)


class SparseLayerNormPlan:
    """Share one board scratch allocation among a head's sequential LayerNorms."""

    def __init__(self, layer, runtime, batches, queries, *, prefix):
        self.runtime = runtime
        self.batches = batches
        self.queries = queries
        self.rows = batches * queries
        self.width = layer.normalized_shape[0]
        self.prefix = prefix
        kernel = make_layer_norm(self.rows, self.width, layer.eps, name=prefix)
        self.runtime.register_kernel(prefix, kernel, [3])
        self.scratch = None

    def prepare(self):
        # Two aligned outputs permit adjacent normalization kernels to share this plan.
        nbytes = self.rows * self.width * 4
        second_offset = (nbytes + 127) // 128 * 128
        arena = self.runtime.buffer(second_offset + nbytes)
        self.outputs = (arena.at(0, nbytes), arena.at(second_offset, nbytes))

    def run(self, params, x, *, operations):
        output = self.outputs[1] if x is self.outputs[0] else self.outputs[0]
        operations.append((self.prefix, (x, params["gamma"], params["beta"], output)))
        return output


class SparseRefinement(nn.Module):
    """Checkpoint-compatible refinement head with Hexagon kernel support."""

    def __init__(self, dims, output_dims, classes, is_box):
        super().__init__()
        self.is_box = is_box
        self.layers = nn.Sequential(
            *linear_relu_ln(dims, 2, 2), nn.Linear(dims, output_dims), Scale([1.0] * output_dims),
        )
        self.cls_layers = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, classes))
        if is_box:
            self.quality_layers = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, 2))
        self._hexagon = None

    def forward(self, feature, anchor, anchor_embed, time_interval, target, *, operations):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before sparse refinement")
        return self._hexagon(feature, anchor, anchor_embed, time_interval, target, operations=operations)

    def register_kernels(self, runtime, batches, queries, *, prefix):
        self.runtime = runtime
        self.batches = batches
        self.queries = queries
        self.rows = batches * queries
        self.prefix = prefix
        self.input_dims = self.cls_layers[0].in_features
        self.anchor_dims = self.layers[-2].out_features
        self.num_classes = self.cls_layers[-1].out_features
        self.branches = {
            "regression": self._register_branch("regression", self.layers[:-1]),
            "classification": self._register_branch("classification", self.cls_layers),
        }
        if self.is_box:
            self.branches["quality"] = self._register_branch("quality", self.quality_layers)
        self.runtime.register_kernel(
            f"{prefix}_input",
            make_feature_add(self.rows, self.input_dims, name=f"{prefix}_input"),
            [2],
        )
        self.runtime.register_kernel(
            f"{prefix}_decode",
            make_sparse_refinement_decode(
                batches,
                queries,
                self.anchor_dims,
                8 if self.is_box else self.anchor_dims,
                name=f"{prefix}_decode",
            ),
            [4],
        )

    def _register_branch(self, branch_name, modules):
        branch = []
        index = linear_index = norm_index = 0
        while index < len(modules):
            norm = modules[index] if isinstance(modules[index], nn.LayerNorm) else None
            if norm is not None:
                index += 1
            if index == len(modules) or not isinstance(modules[index], nn.Linear):
                raise TypeError(f"Expected a Linear in {self.prefix} {branch_name} at module {index}")
            linear = modules[index]
            relu = index + 1 < len(modules) and isinstance(modules[index + 1], nn.ReLU)
            param_name = f"{branch_name}_linear{linear_index}"
            kernel_name = f"{self.prefix}_{param_name}"
            parameters = (f"{param_name}_weight", f"{param_name}_bias")
            if norm is None:
                kernel = make_deformable_linear(
                    self.rows, linear.in_features, linear.out_features, relu=relu, name=kernel_name,
                )
            else:
                # Match the keys used by the existing prepared checkpoints.
                norm_name = f"{branch_name}_norm{norm_index}"
                parameters = (f"{norm_name}_gamma", f"{norm_name}_beta", *parameters)
                kernel_name = f"{kernel_name}_with_norm"
                kernel = make_layer_norm_linear(
                    self.rows, linear.in_features, linear.out_features, norm.eps,
                    relu=relu, name=kernel_name,
                )
                norm_index += 1
            self.runtime.register_kernel(kernel_name, kernel, [len(parameters) + 1])
            branch.append((kernel_name, parameters))
            linear_index += 1
            index += 1 + int(relu)
        return branch

    def prepare(self):
        widths = {
            "classification": self.num_classes,
            "embedded": self.input_dims,
            "regression": self.anchor_dims,
            "work_a": self.input_dims,
            "work_b": self.input_dims,
        }
        if self.is_box:
            widths["quality"] = 2
        offsets = {}
        extent = 0
        for name, width in widths.items():
            nbytes = self.rows * width * 4
            offsets[name] = (extent, nbytes)
            extent += (nbytes + 127) // 128 * 128
        arena = self.runtime.buffer(extent)
        self.scratch = {name: arena.at(offset, nbytes) for name, (offset, nbytes) in offsets.items()}



    def run(self, params, feature, anchor, position, dt, target, *, operations):
        scratch = self.scratch
        operations.append((f"{self.prefix}_input", (feature, position, scratch["embedded"])))

        def run_branch(name, source):
            branch = self.branches[name]
            work = (scratch["work_a"], scratch["work_b"])
            for index, (kernel_name, parameters) in enumerate(branch):
                output = scratch[name] if index == len(branch) - 1 else work[index % 2]
                operations.append((kernel_name, (source, *(params[key] for key in parameters), output)))
                source = output

        run_branch("regression", scratch["embedded"])
        run_branch("classification", feature)
        if self.is_box:
            run_branch("quality", scratch["embedded"])
        operations.append((f"{self.prefix}_decode", (
            scratch["regression"], anchor, dt, params["regression_scale"], target,
        )))
        return scratch["classification"], scratch.get("quality")


class MotionRefinement(nn.Module):
    """Checkpoint-compatible motion refinement with Hexagon kernel support."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self._hexagon = None
        dims = config.embed_dims

        def regression(outputs):
            return nn.Sequential(
                nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, dims), nn.ReLU(), nn.Linear(dims, outputs)
            )

        self.motion_cls_branch = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, 1))
        self.motion_reg_branch = regression(config.motion_steps * 2)
        self.plan_cls_branch = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, 1))
        self.plan_reg_branch = regression(config.plan_steps * 2)
        self.plan_status_branch = regression(10)

    def forward(self, motion_query, plan_query, ego_query, ego_status, *, operations):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before motion refinement")
        return self._hexagon(motion_query, plan_query, ego_query, ego_status, operations=operations)

    def register_kernels(self, runtime, batches, *, prefix):
        config = self.config
        self.runtime = runtime
        self.batches = batches
        self.prefix = prefix
        self.branches = {}
        motion_rows = batches * config.det_anchors * config.motion_modes
        for name, module, rows, output_width in (
            ("motion_cls", self.motion_cls_branch, motion_rows, 1),
            ("motion_reg", self.motion_reg_branch, motion_rows, config.motion_steps * 2),
            ("plan_cls", self.plan_cls_branch, batches * 3 * config.plan_modes, 1),
            ("plan_reg", self.plan_reg_branch, batches * 3 * config.plan_modes, config.plan_steps * 2),
            ("plan_status", self.plan_status_branch, batches, 10),
        ):
            self.branches[name] = self._register_branch(name, module, rows, output_width)

    def _register_branch(self, branch_name, module, rows, output_width):
        operations = []
        modules = list(module)
        index = 0
        linear_index = 0
        norm_index = 0
        while index < len(modules):
            current = modules[index]
            if isinstance(current, nn.Linear):
                relu = index + 1 < len(modules) and isinstance(modules[index + 1], nn.ReLU)
                name = f"{branch_name}_linear{linear_index}"
                linear_index += 1
                kernel = make_deformable_linear(
                    rows,
                    current.in_features,
                    current.out_features,
                    relu=relu,
                    name=f"{self.prefix}_{name}",
                )
                self.runtime.register_kernel(f"{self.prefix}_{name}", kernel, [3])
                operations.append({
                    "kind": "linear", "name": name, "width": current.out_features,
                })
                if relu:
                    index += 1
            elif isinstance(current, nn.LayerNorm):
                name = f"{branch_name}_norm{norm_index}"
                norm_index += 1
                kernel = make_layer_norm(rows, current.normalized_shape[0], current.eps, name=f"{self.prefix}_{name}")
                self.runtime.register_kernel(f"{self.prefix}_{name}", kernel, [3])
                operations.append({
                    "kind": "norm", "name": name, "width": current.normalized_shape[0],
                })
            else:
                raise TypeError(f"Unsupported layer in {self.prefix} {branch_name}: {type(current).__name__}")
            index += 1
        if not operations or operations[-1]["width"] != output_width:
            raise ValueError(f"{self.prefix} {branch_name} has unexpected output width")
        return {
            "rows": rows,
            "operations": operations,
        }

    def prepare(self):
        max_elements = max(
            branch["rows"] * max(op["width"] for op in branch["operations"])
            for branch in self.branches.values()
        )
        work_bytes = (max_elements * 4 + 127) // 128 * 128
        offsets = {}
        extent = 2 * work_bytes
        for name, branch in self.branches.items():
            if name != "plan_status":
                nbytes = branch["rows"] * branch["operations"][-1]["width"] * 4
                offsets[name] = (extent, nbytes)
                extent += (nbytes + 127) // 128 * 128
        arena = self.runtime.buffer(extent)
        self.work = (arena.at(0, work_bytes), arena.at(work_bytes, work_bytes))
        self.outputs = {name: arena.at(offset, nbytes) for name, (offset, nbytes) in offsets.items()}

    def run(self, params, motion_query, plan_query, ego_query, ego_status, *, operations):
        inputs = {
            "motion_cls": motion_query,
            "motion_reg": motion_query,
            "plan_cls": plan_query,
            "plan_reg": plan_query,
            "plan_status": ego_query,
        }
        for name, branch in self.branches.items():
            current = inputs[name]
            destination = ego_status if name == "plan_status" else self.outputs[name]
            steps = branch["operations"]
            for index, step in enumerate(steps):
                output = destination if index == len(steps) - 1 else self.work[index % 2]
                param = step["name"]
                suffixes = ("weight", "bias") if step["kind"] == "linear" else ("gamma", "beta")
                operations.append((f"{self.prefix}_{param}", (
                    current, *(params[f"{param}_{suffix}"] for suffix in suffixes), output,
                )))
                current = output
        return self.outputs




class AsymmetricFFN(nn.Module):
    """Checkpoint-compatible asymmetric FFN with Hexagon kernel support."""

    def __init__(self, input_dims, embed_dims, hidden_dims):
        super().__init__()
        self.pre_norm = nn.LayerNorm(input_dims)
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(input_dims, hidden_dims)),
            nn.Linear(hidden_dims, embed_dims),
        )
        # The Stage 2 checkpoint contains this projection for all three heads.
        self.identity_fc = nn.Linear(input_dims, embed_dims)
        self._hexagon = None

    def forward(self, x, *, operations):
        if self._hexagon is None:
            raise RuntimeError("Call SparseDrive.prepare() before asymmetric FFN")
        return self._hexagon(x, operations=operations)

    def register_kernels(self, runtime, batches, queries, *, prefix):
        self.runtime = runtime
        self.batches = batches
        self.queries = queries
        self.rows = batches * queries
        self.input_dims = self.pre_norm.normalized_shape[0]
        self.hidden_dims = self.layers[0][0].out_features
        self.embed_dims = self.layers[1].out_features
        self.prefix = prefix

        kernel = make_asymmetric_ffn(
            self.rows, self.input_dims, self.hidden_dims, self.embed_dims, self.pre_norm.eps, name=prefix,
        )
        runtime.register_kernel(prefix, kernel, [9])

    def prepare(self):
        self.output = self.runtime.buffer(self.rows * self.embed_dims * 4)

    def run(self, params, x, *, operations):
        operations.append((self.prefix, (
            x, params["norm_gamma"], params["norm_beta"],
            params["hidden_weight"], params["hidden_bias"],
            params["output_weight"], params["output_bias"],
            params["identity_weight"], params["identity_bias"], self.output,
        )))
        return self.output


def _align(size):
    return (size + 127) // 128 * 128


class _BufferLayout:
    """Describe aligned row-major views into one Hexagon session allocation.

    A kernel can view the same bytes at a different rank when it preserves
    row-major element order. This lets the encoder feed flattened rows into
    attention and refinement without a copy.
    """

    def __init__(self):
        self.fields = {}
        self.nbytes = 0

    def add(self, name, *shape, dtype=torch.float32):
        if name in self.fields:
            raise ValueError(f"Duplicate SparseDrive buffer {name}")
        nbytes = math.prod(shape) * dtype.itemsize
        self.fields[name] = (self.nbytes, nbytes, shape, dtype)
        self.nbytes += _align(nbytes)
        return name

    def allocate(self, runtime):
        arena = runtime.buffer(self.nbytes)
        return arena, {name: arena.at(offset, nbytes) for name, (offset, nbytes, _, _) in self.fields.items()}

    def read(self, arena):
        raw = memoryview(bytearray(arena.read()))
        return {
            name: torch.frombuffer(raw[offset:offset + nbytes], dtype=dtype).reshape(shape)
            for name, (offset, nbytes, shape, dtype) in self.fields.items()
        }


class _SequentialEncoder:
    """Reuse packed Linear and LayerNorm weights across different row counts."""

    def __init__(self, graph, layers, rows, name):
        self.graph = graph
        self.steps = []
        index = 0
        while index < len(layers):
            layer = layers[index]
            kernel = f"{name}_{index}"
            if isinstance(layer, nn.Linear):
                relu = index + 1 < len(layers) and isinstance(layers[index + 1], nn.ReLU)
                function = graph.register(kernel, K.make_deformable_linear, rows, layer.in_features, layer.out_features,
                                          outputs=(3,), relu=relu)
                width, keys = layer.out_features, ("weight", "bias")
                index += 1 + int(relu)
            elif isinstance(layer, nn.LayerNorm):
                width = layer.normalized_shape[0]
                function = graph.register(kernel, K.make_layer_norm, rows, width, layer.eps, outputs=(3,))
                keys = ("gamma", "beta")
                index += 1
            else:
                raise TypeError(f"Unsupported SparseDrive encoder layer {type(layer).__name__}")
            params = graph.model._module_checkpoint_name(layer)
            graph.register_parameters(params, function, enumerate(keys, start=1))
            self.steps.append((kernel, params, keys, width))

        max_width = max(step[-1] for step in self.steps)
        self.work = tuple(graph.scratch.add(f"{name}_work_{i}", rows, max_width) for i in range(2))

    def enqueue(self, operations, source, output):
        graph = self.graph
        for index, (kernel, params, keys, _) in enumerate(self.steps):
            target = output if index == len(self.steps) - 1 else graph.work[self.work[index % 2]]
            weights = graph.parameters[params]
            operations.append((kernel, (source, *(weights[key] for key in keys), target)))
            source = target


class _AnchorEncoder:
    """Encode one resident box/polyline tensor with the checkpoint's anchor MLPs."""

    def __init__(self, graph, encoder, rows, name, *, box):
        self.graph = graph
        self.branches = []
        self.joins = []
        self.output_name = graph.scratch.add(f"{name}_output", rows, graph.config.embed_dims)
        if not box:
            self.branches.append((None, None, _SequentialEncoder(graph, encoder.pos_fc, rows, name), self.output_name))
            return

        width_so_far = 0
        for i, (layers, start, length) in enumerate((
            (encoder.pos_fc, 0, 3), (encoder.size_fc, 3, 3), (encoder.yaw_fc, 6, 2), (encoder.vel_fc, 8, 3),
        )):
            prefix = f"{name}_branch_{i}"
            take = f"{prefix}_slice"
            graph.register(take, K.make_slice_rows, rows, 11, start, length, outputs=(1,))
            branch = _SequentialEncoder(graph, layers, rows, prefix)
            width = layers[-1].normalized_shape[0]
            self.branches.append((take, graph.scratch.add(f"{prefix}_input", rows, length), branch,
                                  graph.scratch.add(f"{prefix}_output", rows, width)))
            if i:
                join = f"{name}_join_{i}"
                graph.register(join, K.make_feature_concat_widths, rows, width_so_far, width, outputs=(2,))
                target = self.output_name if i == 3 else graph.scratch.add(join, rows, width_so_far + width)
                self.joins.append((join, target))
            width_so_far += width

    def enqueue(self, operations, source):
        work = self.graph.work
        outputs = []
        for take, sliced, branch, target in self.branches:
            input_buffer = source
            if take is not None:
                input_buffer = work[sliced]
                operations.append((take, (source, input_buffer)))
            branch.enqueue(operations, input_buffer, work[target])
            outputs.append(work[target])
        result = outputs[0]
        for (join, target), right in zip(self.joins, outputs[1:], strict=True):
            operations.append((join, (result, right, work[target])))
            result = work[target]
        return result


class _SparseHeadPlan:
    """Connect the sparse decoder to a resident feature/anchor/confidence bank."""

    def __init__(self, graph, head, name, rows, history, classes):
        if not 0 < history < rows:
            raise ValueError(f"{name} history must be in [1, {rows}), got {history}")
        self.graph = graph
        self.head = head
        self.name = name
        batch = graph.batch
        dims = graph.config.embed_dims
        anchor_width = 11 if head.is_box else 2 * graph.config.map_points
        self.layout = work = _BufferLayout()
        work.add("anchor_a", batch, rows, anchor_width)
        work.add("anchor_b", batch, rows, anchor_width)
        work.add("merged_feature", batch, rows, dims)
        work.add("merged_anchor", batch, rows, anchor_width)
        work.add("projected_anchor", batch, history, anchor_width)
        work.add("history_prefix", batch, history, dims)
        work.add("raw_scores", batch, rows)
        work.add("scores", batch, rows)
        work.add("labels", batch, rows, dtype=torch.int32)
        work.add("insert_scores", batch, rows - history)
        work.add("insert_indices", batch, rows - history, dtype=torch.int32)
        work.add("cache_indices", batch, history, dtype=torch.int32)
        self.state = state = _BufferLayout()
        state.add("feature", batch, history, dims)
        state.add("anchor", batch, history, anchor_width)
        state.add("confidence", batch, history)
        if head.is_box:
            state.add("score", batch, rows)
            state.add("cache_ids", batch, history, dtype=torch.int64)
            state.add("ids", batch, rows, dtype=torch.int64)
            state.add("id_counter", 1, dtype=torch.int64)
        self.encoder = _AnchorEncoder(graph, head.anchor_encoder, batch * rows, f"{name}_encode", box=head.is_box)
        self.history_encoder = _AnchorEncoder(graph, head.anchor_encoder, batch * history, f"{name}_history_encode", box=head.is_box)

        graph.parameter_layout.add((name, "feature"), batch, rows, dims)
        graph.parameter_layout.add((name, "anchor"), batch, rows, anchor_width)
        self.register("warp", K.make_project_anchors, batch, history, anchor_width, outputs=(3,), box=head.is_box)
        self.register("prefix", K.make_prefix_rows, batch, rows, history, dims, outputs=(1,))
        self.register("raw_rank", K.make_sigmoid_argmax, batch, rows, classes, outputs=(1, 2), sigmoid=False)
        self.register("score", K.make_sigmoid_argmax, batch, rows, classes, outputs=(1, 2))
        self.register("insert_topk", K.make_topk_rows, batch, rows, rows - history, outputs=(1, 2))
        self.register("cache_topk", K.make_topk_rows, batch, rows, history, outputs=(1, 2))
        self.register("merge_feature", K.make_temporal_merge, batch, rows, history, dims, outputs=(4,))
        self.register("merge_anchor", K.make_temporal_merge, batch, rows, history, anchor_width, outputs=(4,))
        self.register("decay", K.make_temporal_confidence, batch, rows, history, graph.config.confidence_decay, outputs=(3,))
        self.register("cache_feature", K.make_gather_rows, batch, rows, dims, history, outputs=(2,))
        self.register("cache_anchor", K.make_gather_rows, batch, rows, anchor_width, history, outputs=(2,))
        if head.is_box:
            self.register("ids", K.make_tracking_ids, batch, rows, history, outputs=(4, 5))
            self.register("cache_ids", K.make_gather_rows, batch, rows, 1, history, outputs=(2,), dtype="int64")

    def register(self, name, factory, *args, **kwargs):
        self.graph.register(f"{self.name}_{name}", factory, *args, **kwargs)

    def prepare(self):
        _, self.work = self.layout.allocate(self.graph.runtime)
        self.states = tuple(self.state.allocate(self.graph.runtime)[1] for _ in range(2))

    def enqueue(self, operations, features, frame, prior, target, has_history):
        head, w = self.head, self.work
        initial = self.graph.parameters[self.name]
        feature, anchor = initial["feature"], initial["anchor"]
        position = self.encoder.enqueue(operations, anchor)
        old, new = self.states[prior], self.states[target]
        projected = w["projected_anchor"]
        history_feature = history_position = None

        def enqueue(name, *args):
            operations.append((f"{self.name}_{name}", args))

        # Warp the previous bank before temporal attention reads its positions.
        if has_history:
            enqueue("warp", old["anchor"], frame["transform"], frame["raw_dt"], projected)
            history_feature = old["feature"]
            history_position = self.history_encoder.enqueue(operations, projected)

        round_count = 0
        for op, layer in zip(head.operation_order, head.layers, strict=True):
            if op == "temp_gnn":
                feature = layer(feature, history_feature, history_feature, position, history_position,
                                variant="history" if has_history else "self", operations=operations)
            elif op == "gnn":
                feature = layer(feature, None, feature, position, None, operations=operations)
            elif op == "deformable":
                feature = layer(feature, anchor, position, features, frame, operations=operations)
            elif op == "refine":
                prediction = w["anchor_a"] if anchor is not w["anchor_a"] else w["anchor_b"]
                logits, quality = layer(feature, anchor, position, frame["dt"], prediction, operations=operations)
                anchor = prediction
                round_count += 1
                if has_history and round_count == head.num_single_frame_decoder:
                    # Seed the remaining decoder rounds with valid history and
                    # fill the other rows with the strongest current queries.
                    enqueue("raw_rank", logits, w["raw_scores"], w["labels"])
                    enqueue("insert_topk", w["raw_scores"], w["insert_scores"], w["insert_indices"])
                    enqueue("merge_feature", feature, old["feature"], w["insert_indices"], frame["valid"], w["merged_feature"])
                    enqueue("merge_anchor", anchor, projected, w["insert_indices"], frame["valid"], w["merged_anchor"])
                    feature, anchor = w["merged_feature"], w["merged_anchor"]
                position = self.encoder.enqueue(operations, anchor)
                if has_history and round_count > head.num_single_frame_decoder:
                    enqueue("prefix", position, w["history_prefix"])
                    history_position = w["history_prefix"]
            else:
                feature = layer(feature, operations=operations)

        # Keep the current classification score for downstream tasks. Decay
        # applies only to the score used to select the next frame's bank.
        scores = new["score"] if head.is_box else w["raw_scores"]
        enqueue("score", logits, scores, w["labels"])
        cache_scores = scores
        if has_history:
            enqueue("decay", scores, old["confidence"], frame["valid"], w["scores"])
            cache_scores = w["scores"]
        enqueue("cache_topk", cache_scores, new["confidence"], w["cache_indices"])
        enqueue("cache_feature", feature, w["cache_indices"], new["feature"])
        enqueue("cache_anchor", anchor, w["cache_indices"], new["anchor"])
        result = dict(feature=feature, position=position, anchor=prediction, logits=logits, score=scores, labels=w["labels"], quality=quality)
        if head.is_box:
            enqueue("ids", old["cache_ids"], old["id_counter"], frame["valid"], has_history, new["ids"], new["id_counter"])
            enqueue("cache_ids", new["ids"], w["cache_indices"], new["cache_ids"])
            result["ids"] = new["ids"]
        return result


class _MotionPlanningPlan:
    """Build tracked history and run the motion/plan attention and refinement."""

    def __init__(self, graph, head, box_encoder, fpn_shape):
        self.graph, self.head = graph, head
        cfg = graph.config
        b, n, e, q = graph.batch, cfg.det_anchors, cfg.embed_dims, cfg.queue_length
        m, p = cfg.motion_modes, 3 * cfg.plan_modes
        det_keys, map_keys = cfg.motion_det_queries, cfg.motion_map_queries
        self.layout = work = _BufferLayout()
        self.state = state = _BufferLayout()
        state.add("feature", b, n + 1, q, e)
        state.add("anchors", b, n + 1, q, 11)
        state.add("period", b, n + 1, dtype=torch.int64)
        state.add("ego_status", b, 10)
        work.add("matches", b, n + 1, dtype=torch.int32)
        # A value of 1 masks that history slot during attention.
        work.add("padding", b, n + 1, q, dtype=torch.int8)
        work.add("feature", b, n + 1, e)
        work.add("position", b, n + 1, e)
        work.add("det_scores", b, det_keys)
        work.add("det_indices", b, det_keys, dtype=torch.int32)
        work.add("det_feature", b, det_keys + 1, e)
        work.add("det_position", b, det_keys + 1, e)
        work.add("map_scores", b, map_keys)
        work.add("map_indices", b, map_keys, dtype=torch.int32)
        work.add("map_feature", b, map_keys, e)
        work.add("map_position", b, map_keys, e)
        work.add("motion_sine", b, n, m, e)
        work.add("motion_embed", b, n, m, e)
        work.add("motion_query", b, n, m, e)
        work.add("plan_sine", p, e)
        work.add("plan_embed", p, e)
        work.add("plan_query", b, p, e)
        work.add("ego_feature", b, e)
        work.add("ego_query", b, e)

        match, features, anchors = K.make_history_queue(
            b, n, e, q, cfg.tracking_threshold, name="queue",
        )
        for kernel, outputs in zip(
            (match, features, anchors),
            ((6, 7, 8), (4,), (8,)),
            strict=True,
        ):
            graph.runtime.register_kernel(str(kernel.attrs["global_symbol"]), kernel, list(outputs))
        graph.register_parameters("motion_priors", anchors, ((1, "ego"),))
        graph.register("motion_full_context", K.make_motion_context, b, n, n, e, q, outputs=(5, 6), ranked=False)
        graph.register("motion_det_context", K.make_motion_context, b, n, det_keys, e, q, outputs=(5, 6), ranked=True)
        graph.register("motion_det_topk", K.make_topk_rows, b, n, det_keys, outputs=(1, 2))
        graph.register("motion_map_topk", K.make_topk_rows, b, cfg.map_anchors, map_keys, outputs=(1, 2))
        graph.register("motion_map_gather", K.make_gather_rows, b, cfg.map_anchors, e, map_keys, outputs=(2,))

        motion_sine, plan_sine = K.make_trajectory_sine(b, n, m, p, len(cfg.class_names), e, name="trajectory_sine")
        for kernel in (motion_sine, plan_sine):
            graph.runtime.register_kernel(str(kernel.attrs["global_symbol"]), kernel, [len(kernel.params) - 1])
        graph.register_parameters("motion_priors", motion_sine, ((2, "motion"), (3, "wavelength")))
        graph.register_parameters("motion_priors", plan_sine, ((0, "plan"), (1, "wavelength")))
        motion, plan = K.make_refinement_queries(b, n, e, m, p, q, name="motion_queries")
        graph.runtime.register_kernel("motion_queries_motion", motion, [3])
        graph.runtime.register_kernel("motion_queries_plan", plan, [3, 4, 5])
        self.history_encoder = _AnchorEncoder(graph, box_encoder, b * (n + 1) * q, "motion_history_encode", box=True)
        self.motion_encoder = _SequentialEncoder(graph, head.motion_anchor_encoder, b * n * m, "motion_prior_encode")
        self.plan_encoder = _SequentialEncoder(graph, head.plan_anchor_encoder, p, "plan_prior_encode")

        self._register_ego_encoder(fpn_shape)

    def _register_ego_encoder(self, fpn_shape):
        graph, b, cfg = self.graph, self.graph.batch, self.graph.config
        modules = self.head.instance_queue.ego_feature_encoder
        _, channels, height, width = fpn_shape
        for i, conv in enumerate((modules[0], modules[2])):
            name = f"ego_conv_{i}"
            kernel, stride, padding = conv.kernel_size[0], conv.stride[0], conv.padding[0]
            function = graph.register(name, K.make_conv2d, b, channels, channels, height, width, kernel, padding,
                                      outputs=(4,), stride=stride, relu=i == 1, input_cameras=cfg.num_cameras if i == 0 else 1)
            graph.register_parameters(name, function, ((1, "weight"), (2, "bias")))
            height = (height + 2 * padding - kernel) // stride + 1
            width = (width + 2 * padding - kernel) // stride + 1
            self.layout.add(name, b, channels, height, width, dtype=torch.float16)

        pool_h, pool_w = modules[-1].kernel_size
        if (height // pool_h, width // pool_w) != (1, 1):
            raise ValueError("SparseDrive ego pooling must yield one feature per frame")
        graph.register("ego_pool", K.make_ego_average_pool, b, channels, height, width, pool_h, pool_w, outputs=(1,))

    def prepare(self):
        _, self.work = self.layout.allocate(self.graph.runtime)
        self.states = tuple(self.state.allocate(self.graph.runtime)[1] for _ in range(2))

    def enqueue(self, operations, det, map_output, pyramid, frame, prior, target, has_history):
        w, head = self.work, self.head
        old, new = self.states[prior], self.states[target]
        det_prior = self.graph.det.states[prior]
        priors = self.graph.parameters["motion_priors"]

        def enqueue(name, *args):
            operations.append((name, args))

        source = pyramid[-1]
        for name in ("ego_conv_0", "ego_conv_1"):
            params = self.graph.parameters[name]
            enqueue(name, source, params["weight"], params["bias"], self.graph.ego_residual, w[name])
            source = w[name]
        enqueue("ego_pool", source, w["ego_feature"])

        # Match tracking IDs and right-align history. The same resident rows
        # feed temporal attention and the decoded history returned to callers.
        enqueue("queue_match", det["ids"], det_prior["ids"], det_prior["score"], old["period"], frame["valid"],
                has_history, w["matches"], new["period"], w["padding"])
        enqueue("queue_features", det["feature"], w["ego_feature"], old["feature"], w["matches"], new["feature"])
        enqueue("queue_anchors", det["anchor"], priors["ego"], old["anchors"], w["matches"], frame["transform"],
                frame["valid"], has_history, old["ego_status"], new["anchors"])
        history_pos = self.history_encoder.enqueue(operations, new["anchors"])

        enqueue("motion_det_topk", det["score"], w["det_scores"], w["det_indices"])
        enqueue("motion_map_topk", map_output["score"], w["map_scores"], w["map_indices"])
        enqueue("motion_map_gather", map_output["feature"], w["map_indices"], w["map_feature"])
        enqueue("motion_map_gather", map_output["position"], w["map_indices"], w["map_position"])
        context = (det["feature"], det["position"], w["ego_feature"], history_pos)
        enqueue("motion_full_context", *context, w["det_indices"], w["feature"], w["position"])
        enqueue("motion_det_context", *context, w["det_indices"], w["det_feature"], w["det_position"])
        enqueue("trajectory_sine_motion", det["anchor"], det["labels"], priors["motion"], priors["wavelength"], w["motion_sine"])
        enqueue("trajectory_sine_plan", priors["plan"], priors["wavelength"], w["plan_sine"])
        self.motion_encoder.enqueue(operations, w["motion_sine"], w["motion_embed"])
        self.plan_encoder.enqueue(operations, w["plan_sine"], w["plan_embed"])

        feature, position = w["feature"], w["position"]
        for op, layer in zip(head.operation_order, head.layers, strict=True):
            if op == "temp_gnn":
                feature = layer(feature, new["feature"], new["feature"], position, history_pos, w["padding"],
                                operations=operations, variant="history")
            elif op == "gnn":
                feature = layer(feature, w["det_feature"], w["det_feature"], position, w["det_position"],
                                operations=operations, variant="history")
            elif op == "cross_gnn":
                feature = layer(feature, w["map_feature"], w["map_feature"], position, w["map_position"],
                                operations=operations, variant="history", project_value=False)
            elif op == "refine":
                enqueue("motion_queries_motion", feature, position, w["motion_embed"], w["motion_query"])
                enqueue("motion_queries_plan", feature, position, w["plan_embed"], w["plan_query"],
                        w["ego_query"], new["feature"])
                return layer(w["motion_query"], w["plan_query"], w["ego_query"], new["ego_status"], operations=operations)
            else:
                feature = layer(feature, operations=operations)
        raise ValueError("The SparseDrive motion decoder is missing its refinement layer")


class _OutputPlan:
    """Decode final detector, polyline, motion and planning fields into one arena."""

    def __init__(self, graph):
        self.graph = graph
        cfg, b = graph.config, graph.batch
        n, k, q = cfg.det_anchors, cfg.detection_outputs, cfg.queue_length
        maps, classes = cfg.map_anchors, len(cfg.map_class_names)
        p, s = cfg.plan_modes, cfg.plan_steps
        self.layout = work = _BufferLayout()
        work.add("selected", b, k, dtype=torch.int32)
        work.add("order", b, k, dtype=torch.int32)
        work.add("rank_scores", b, k)
        work.add("det_anchors", b, k, 11)
        work.add("det_history", b, k, q, 11)
        work.add("map_scores", b, maps * classes)
        work.add("map_indices", b, maps, dtype=torch.int32)
        work.add("command_index", b, dtype=torch.int32)
        work.add("command_score", b)
        work.add("ego_history", b, q, 11)
        work.add("collisions", b, p, n, dtype=torch.int32)
        if cfg.planning_rescore:
            work.add("ego_future", b, p, s, 7)
            work.add("agent_future", b, n, s, 7)

        self.results = out = _BufferLayout()
        out.add("boxes_3d", b, k, 10)
        out.add("scores_3d", b, k)
        out.add("labels_3d", b, k, dtype=torch.int64)
        out.add("cls_scores", b, k)
        out.add("instance_ids", b, k, dtype=torch.int64)
        out.add("trajs_3d", b, k, cfg.motion_modes, cfg.motion_steps, 2)
        out.add("trajs_score", b, k, cfg.motion_modes)
        out.add("anchor_queue", b, k, q, 10)
        out.add("period", b, k, dtype=torch.int64)
        out.add("vectors", b, maps, cfg.map_points, 2)
        out.add("scores", b, maps)
        out.add("labels", b, maps, dtype=torch.int64)
        out.add("planning_score", b, 3, p)
        out.add("planning", b, 3, p, s, 2)
        out.add("final_planning", b, s, 2)
        out.add("ego_period", b, 1, dtype=torch.int64)
        out.add("ego_anchor_queue", b, 1, q, 10)

        reg = graph.register
        reg("output_det_topk", K.make_topk_rows, b, n, k, outputs=(1, 2))
        reg("output_det_rank", K.make_detection_rank_scores, b, n, k, outputs=(3,))
        reg("output_det_sort", K.make_topk_rows, b, k, k, outputs=(1, 2))
        reg("output_det_gather", K.make_detection_results, b, n, k, q, outputs=(7, 8, 9, 10, 11))
        reg("output_det_boxes", K.make_decode_boxes, b, k, outputs=(1,))
        reg("output_det_history", K.make_decode_boxes, b, k * q, outputs=(1,))
        reg("output_motion", K.make_motion_results, b, n, k, cfg.motion_modes, cfg.motion_steps, outputs=(5, 6))
        reg("output_map_scores", K.make_sigmoid_scores, b, maps * classes, outputs=(1,))
        reg("output_map_topk", K.make_topk_rows, b, maps * classes, maps, outputs=(1, 2))
        reg("output_map_gather", K.make_map_results, b, maps, classes, cfg.map_points, outputs=(2, 3))
        reg("output_ego_gather", K.make_ego_history, b, n, q, outputs=(2, 3))
        reg("output_ego_history", K.make_decode_boxes, b, q, outputs=(1,))
        reg("output_command", K.make_sigmoid_argmax, b, 1, 3, outputs=(1, 2), sigmoid=False)
        reg("output_plan_path", K.make_cumsum_trajectory, b, 3 * p, s, outputs=(1,))
        reg("output_plan_select", K.make_planning_select, b, n, p, s, outputs=(4, 5), rescore=cfg.planning_rescore)
        if cfg.planning_rescore:
            ego, agent = K.make_planning_future_boxes(b, n, cfg.motion_modes, cfg.motion_steps, p, s, cfg, name="future_boxes")
            graph.runtime.register_kernel("future_boxes_ego", ego, [2])
            graph.runtime.register_kernel("future_boxes_agent", agent, [4])
            reg("output_plan_collisions", K.make_planning_collision, b, n, p, s,
                cfg.planning_box_offset, outputs=(2,))

    def prepare(self):
        _, self.work = self.layout.allocate(self.graph.runtime)
        self.arena, self.out = self.results.allocate(self.graph.runtime)

    def enqueue(self, operations, det, map_output, motion, queue, command):
        w, out = self.work, self.out

        def enqueue(name, *args):
            operations.append((name, args))

        # Preserve the classification-only scores before the centerness sort.
        enqueue("output_det_topk", det["score"], out["cls_scores"], w["selected"])
        enqueue("output_det_rank", out["cls_scores"], w["selected"], det["quality"], w["rank_scores"])
        enqueue("output_det_sort", w["rank_scores"], out["scores_3d"], w["order"])
        enqueue("output_det_gather", det["anchor"], det["labels"], det["ids"], queue["anchors"], queue["period"],
                w["selected"], w["order"], w["det_anchors"], out["labels_3d"], out["instance_ids"], w["det_history"], out["period"])
        enqueue("output_det_boxes", w["det_anchors"], out["boxes_3d"])
        enqueue("output_det_history", w["det_history"], out["anchor_queue"])
        enqueue("output_motion", det["anchor"], motion["motion_cls"], motion["motion_reg"], w["selected"],
                w["order"], out["trajs_score"], out["trajs_3d"])
        enqueue("output_map_scores", map_output["logits"], w["map_scores"])
        enqueue("output_map_topk", w["map_scores"], out["scores"], w["map_indices"])
        enqueue("output_map_gather", map_output["anchor"], w["map_indices"], out["vectors"], out["labels"])
        enqueue("output_ego_gather", queue["anchors"], queue["period"], w["ego_history"], out["ego_period"])
        enqueue("output_ego_history", w["ego_history"], out["ego_anchor_queue"])
        enqueue("output_command", command, w["command_score"], w["command_index"])
        enqueue("output_plan_path", motion["plan_reg"], out["planning"])
        if self.graph.config.planning_rescore:
            enqueue("future_boxes_ego", out["planning"], w["command_index"], w["ego_future"])
            enqueue("future_boxes_agent", det["anchor"], det["score"], motion["motion_cls"], motion["motion_reg"], w["agent_future"])
            enqueue("output_plan_collisions", w["ego_future"], w["agent_future"], w["collisions"])
        enqueue("output_plan_select", motion["plan_cls"], out["planning"], w["command_index"], w["collisions"],
                out["planning_score"], out["final_planning"])

    def read(self, history_length):
        # Rebuild the Python result schema from one arena of decoded outputs.
        tensors = self.results.read(self.arena)
        results = []
        for b in range(self.graph.batch):
            fields = {name: tensor[b] for name, tensor in tensors.items()}
            # The device queue is right-aligned. Present only slots present in this stream.
            for name in ("anchor_queue", "ego_anchor_queue"):
                fields[name] = fields[name][:, -history_length:]
            fields["vectors"] = list(fields["vectors"].numpy())
            for name in ("scores", "labels"):
                fields[name] = fields[name].numpy()
            results.append({"img_bbox": fields})
        return results


class _HexagonFrameGraph:
    """Build one resident inference sequence for first and recurrent frames.

    Static weights, activations, temporal state, and outputs live in the shared
    Hexagon session. Each prepared sequence contains the complete image, head,
    planning, and output graph, so a frame needs one ``run_sequence`` call.
    """

    def __init__(self, model):
        self.model, self.runtime = model, model.runtime
        self.config, self.batch = cfg, b = model.config, model.board_batches
        self.frames = 0
        self.last_profile = None
        self._frame_lock = Lock()
        self.parameter_layout = _BufferLayout()
        self.scratch = _BufferLayout()
        self.inputs = inputs = _BufferLayout()
        inputs.add("img", b, cfg.num_cameras, 3, *cfg.input_size[::-1])
        # Keep timestamp subtraction exact on-device while avoiding FP64 kernel
        # arguments. Public inputs remain seconds and are quantized to microseconds
        # at the host boundary before this resident buffer is written.
        inputs.add("timestamp", b, dtype=torch.int64)
        inputs.add("T_global", b, 4, 4)
        inputs.add("T_global_inv", b, 4, 4)
        inputs.add("projection_mat", b, cfg.num_cameras, 4, 4)
        inputs.add("image_wh", b, cfg.num_cameras, 2)
        inputs.add("ego_command", b, 3)
        self.context = context = _BufferLayout()
        context.add("transform", b, 3, 4)
        context.add("raw_dt", b)
        context.add("dt", b)
        # Recurrent operators read 1 when the previous frame is valid.
        context.add("valid", b, dtype=torch.int8)
        self.state = state = _BufferLayout()
        state.add("timestamp", b, dtype=torch.int64)
        state.add("pose", b, 4, 4)

        self.register("input_image_cast", K.make_image_cast, math.prod(inputs.fields["img"][2]), outputs=(1,))
        self.register("frame_metadata", K.make_frame_metadata, b, cfg.default_time_interval, cfg.max_time_interval,
                      outputs=(6, 7, 8, 9, 10, 11))
        self.det = _SparseHeadPlan(self, model.head.det_head, "det", cfg.det_anchors, cfg.det_history, len(cfg.class_names))
        self.map = _SparseHeadPlan(self, model.head.map_head, "map", cfg.map_anchors, cfg.map_history, len(cfg.map_class_names))
        self.motion = _MotionPlanningPlan(self, model.head.motion_plan_head, model.head.det_head.anchor_encoder,
                                         model.img_neck.output_shapes[-1])
        self.output = _OutputPlan(self)

    def register(self, name, factory, *args, outputs, **kwargs):
        function = factory(*args, name=name, **kwargs)
        self.runtime.register_kernel(name, function, list(outputs))
        return function

    def register_parameters(self, group, function, parameters):
        """Record packed shapes and dtypes from the TileLang input signature."""
        for index, name in parameters:
            buffer = function.buffer_map[function.params[index]]
            shape = tuple(int(extent) for extent in buffer.shape)
            dtype = getattr(torch, str(buffer.dtype))
            key = group, name
            previous = self.parameter_layout.fields.get(key)
            if previous is None:
                self.parameter_layout.add(key, *shape, dtype=dtype)
            elif previous[2:] != (shape, dtype):
                raise ValueError(f"Incompatible TileLang uses of parameter {group}.{name}")

    def validate_parameters(self, packed):
        """Match checkpoint tensors to the frame graph before device allocation."""
        tensors = {(group, name): tensor for group, params in packed.items() for name, tensor in params.items()}
        fields = self.parameter_layout.fields
        if tensors.keys() != fields.keys():
            missing = sorted(fields.keys() - tensors.keys())
            extra = sorted(tensors.keys() - fields.keys())
            raise ValueError(f"Frame-graph packed weights do not match: missing={missing}, extra={extra}")
        for key, (_, _, shape, dtype) in fields.items():
            tensor = tensors[key]
            if tuple(tensor.shape) != shape or tensor.dtype != dtype:
                group, name = key
                raise ValueError(f"Packed frame-graph parameter {group}.{name} must have shape {shape} and dtype {dtype}")
        return tensors

    def prepare(self, tensors):
        _, weight_buffers = self.parameter_layout.allocate(self.runtime)
        self.parameters = {}
        for (group, name), buffer in weight_buffers.items():
            buffer.write(tensors[group, name])
            self.parameters.setdefault(group, {})[name] = buffer

        _, self.input_buffers = self.inputs.allocate(self.runtime)
        _, self.work = self.scratch.allocate(self.runtime)
        _, self.frame = self.context.allocate(self.runtime)
        self.frame.update({name: self.input_buffers[name] for name in ("projection_mat", "image_wh")})
        self.states = tuple(self.state.allocate(self.runtime)[1] for _ in range(2))
        self.ego_residual = self.model.img_neck._device_buffers["zero"]
        for plan in (self.det, self.map, self.motion, self.output):
            plan.prepare()

        # The first frame initializes one side. Recurrent frames alternate sides
        # and keep their input state available until the next frame completes.
        self.first_frame = self._sequence(prior=1, target=0, has_history=0)
        self.recurrent = tuple(self._sequence(prior=1 - target, target=target, has_history=1) for target in range(2))
        for sequence in (self.first_frame, *self.recurrent):
            self.runtime.validate_sequence(sequence)

    def _sequence(self, prior, target, has_history):
        previous, current = self.states[prior], self.states[target]
        inputs, frame = self.input_buffers, self.frame
        operations = [
            ("input_image_cast", (inputs["img"], self.model.img_backbone._device_buffers["image"])),
            ("frame_metadata", (inputs["timestamp"], inputs["T_global"], inputs["T_global_inv"], previous["timestamp"],
                                previous["pose"], has_history, current["timestamp"], current["pose"], frame["transform"],
                                frame["raw_dt"], frame["dt"], frame["valid"])),
        ]
        pyramid = self.model._enqueue_image_encoder(operations)
        args = operations, pyramid, frame, prior, target, has_history
        det = self.det.enqueue(*args)
        maps = self.map.enqueue(*args)
        motion = self.motion.enqueue(operations, det, maps, pyramid, frame, prior, target, has_history)
        self.output.enqueue(operations, det, maps, motion, self.motion.states[target], inputs["ego_command"])
        return tuple(operations)

    def reset(self):
        with self._frame_lock:
            # First-frame kernels initialize every field used by the recurrent sequence.
            self.frames = 0
            self.last_profile = None

    def run(self, **inputs):
        for name, (_, _, shape, _) in self.inputs.fields.items():
            tensor = inputs[name]
            if tuple(tensor.shape) != shape or tensor.device.type != "cpu":
                raise ValueError(f"Expected CPU input {name} with shape {shape}, got {tensor.device} {tuple(tensor.shape)}")
        # The input and output arenas are shared across frames. Serialize the
        # upload, device submission, readback, and state transition together.
        with self._frame_lock:
            for name, (_, _, _, dtype) in self.inputs.fields.items():
                tensor = inputs[name]
                if name == "timestamp":
                    # Represent public timestamps in integer microseconds at upload.
                    tensor = (tensor.to(torch.float64) * 1_000_000).round().to(torch.int64)
                else:
                    tensor = tensor.to(dtype)
                self.input_buffers[name].write(tensor.contiguous())
            sequence = self.first_frame if self.frames == 0 else self.recurrent[self.frames % 2]
            profile = self.runtime.run_sequence(sequence)
            next_frame = self.frames + 1
            results = self.output.read(min(next_frame, self.config.queue_length))
            self.frames = next_frame
            self.last_profile = profile
            return results


class SparseDrive(nn.Module):
    """Expose the Stage 2 checkpoint and the full-frame TileLang Hexagon path."""

    def __init__(
        self,
        config: SparseDriveConfig | None = None,
        *,
        backend: str = "pytorch",
        target: str = "hexagon",
        require_all_tilelang: bool = False,
        batches: int = 1,
        pytorch_factory=_pytorch_module,
    ):
        super().__init__()
        if backend not in {"pytorch", "tilelang"}:
            raise ValueError(f"Unsupported SparseDrive backend: {backend}")
        if backend == "pytorch" and require_all_tilelang:
            raise ValueError("require_all_tilelang requires the TileLang backend")

        self.config = config if config is not None else SparseDriveConfig()
        self.backend = backend
        self.tilelang_target = target
        self.require_all_tilelang = require_all_tilelang
        self.board_batches = batches

        self.runtime = HexagonModelRuntime(target) if backend == "tilelang" else None
        self._runtime_prepared = backend != "tilelang"
        self._prepared_weights = None
        self._closed = False
        self._dfa_plans = []
        self._ffn_plans = []
        self._decoder_plans = []
        self._norm_plans = []
        self._refine_plans = []
        self._motion_refine_plan = None
        self._motion_decoder_plans = []
        self._motion_norm_plans = []
        self._motion_ffn_plans = []
        self._frame_graph = None

        if backend == "tilelang":
            if batches < 1:
                raise ValueError("SparseDrive expects a positive fixed batch size")
            if not 1 <= self.config.num_single_frame_decoder <= self.config.decoder_layers:
                raise ValueError("SparseDrive requires at least one single-frame decoder round")
            if not 1 <= self.config.plan_steps <= self.config.motion_steps:
                raise ValueError("The planning horizon must fit within the motion horizon")
            if self.config.queue_length < 1 or self.config.embed_dims % 4:
                raise ValueError("SparseDrive requires a positive queue length and embedding width divisible by four")
            self.img_backbone = ResNet(self.config, runtime=self.runtime, batches=batches)
            self.img_neck = FPN(self.config, runtime=self.runtime, batches=batches)
        else:
            self.img_backbone = pytorch_factory(ResNet, self.config)
            self.img_neck = pytorch_factory(FPN, self.config)
        self.head = SparseDriveHead(
            self.config,
            tilelang_enabled=backend == "tilelang",
            pytorch_factory=pytorch_factory,
        )
        if backend == "tilelang":
            self._register_deformable_heads()
            self._register_asymmetric_ffn_heads()
            self._register_sparse_decoder_heads()
            self._register_motion_planning()
            self._frame_graph = _HexagonFrameGraph(self)

    def _enqueue_image_encoder(self, operations: list) -> list:
        """Append the independently registered ResNet and FPN kernel calls."""
        backbone_outputs = self.img_backbone._enqueue_stages(
            operations, self.img_backbone._device_buffers.__getitem__
        )
        return self.img_neck.enqueue_device(backbone_outputs, operations)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        config: SparseDriveConfig | None = None,
        *,
        backend: str = "pytorch",
        target: str | None = None,
        require_all_tilelang: bool = False,
        batches: int | None = None,
        prepare: bool = True,
    ):
        """Load packed TileLang weights or load training weights for the PyTorch reference."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"SparseDrive checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        is_prepared = isinstance(checkpoint, dict) and checkpoint.get("format") == convert.PREPARED_CHECKPOINT_FORMAT
        if backend == "tilelang":
            if not is_prepared or checkpoint.get("version") != convert.PREPARED_CHECKPOINT_VERSION:
                raise ValueError("TileLang requires a v2 prepared checkpoint. Run convert.py on the training checkpoint.")
            checkpoint_target = checkpoint["target"]
            checkpoint_batches = checkpoint["batches"]
            if (target is not None and target != checkpoint_target) or (batches is not None and batches != checkpoint_batches):
                raise ValueError("Prepared checkpoint target or batch count does not match the model")
            if config is None:
                config = SparseDriveConfig(**checkpoint["config"])
            if checkpoint.get("config") != vars(config):
                raise ValueError("Prepared checkpoint model config does not match the requested config")
            if tuple(checkpoint.get("tilelang_stages", ())) != convert.TILELANG_STAGES:
                raise ValueError("Prepared checkpoint TileLang stages do not match this model")
            if tuple(checkpoint.get("tilelang_weight_groups", ())) != convert.PREPARED_WEIGHT_GROUPS:
                raise ValueError("Prepared checkpoint must include every full-model weight group")
            weights = checkpoint.get("tilelang_weights")
            if not isinstance(weights, dict) or weights.keys() != set(convert.PREPARED_WEIGHT_GROUPS):
                raise ValueError("Prepared checkpoint must contain image_backbone, fpn, modules and frame_graph weights")
            if checkpoint.get("tilelang_weight_schema") is None:
                raise ValueError("Prepared v2 checkpoint is missing its packed-weight schema")
            convert.validate_packed_tensors(weights, checkpoint["tilelang_weight_schema"])
            # Kernel registration uses module shapes. Packed tensors supply all
            # parameter values, so this skeleton needs no training storage.
            with torch.device("meta"):
                model = cls(
                    config, backend=backend, target=checkpoint_target,
                    require_all_tilelang=require_all_tilelang, batches=checkpoint_batches,
                )
            model._prepared_weights = weights
        else:
            if is_prepared:
                raise ValueError("A prepared TileLang checkpoint requires backend='tilelang'")
            state = checkpoint.get("state_dict", checkpoint)
            state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
            state = {key: value for key, value in state.items() if not key.startswith("depth_branch.")}
            model = cls(
                config, backend=backend, target="hexagon" if target is None else target,
                require_all_tilelang=require_all_tilelang, batches=1 if batches is None else batches,
            )
            model.load_state_dict(state, strict=True)
        model.eval()
        if backend == "tilelang" and prepare:
            model.prepare()
        return model

    def reset(self):
        """Clear temporal state before starting an independent sample sequence."""
        if self._frame_graph is not None:
            self._frame_graph.reset()
            return
        self.head.det_head.instance_bank.reset()
        self.head.map_head.instance_bank.reset()
        self.head.motion_plan_head.instance_queue.reset()

    def prepare(self, *, packed_weights=None) -> None:
        """Prepare registered TileLang kernels and upload the packed checkpoint tensors."""
        if self.backend != "tilelang":
            raise RuntimeError("TileLang preparation requires backend='tilelang'")
        if self._closed:
            raise RuntimeError("A closed SparseDrive cannot be prepared again; load a new model")
        if self._runtime_prepared:
            return
        weights = self._prepared_weights if packed_weights is None else packed_weights
        if not isinstance(weights, dict) or weights.keys() != set(convert.PREPARED_WEIGHT_GROUPS):
            raise ValueError("Prepare SparseDrive with a complete set of packed TileLang weights")
        convert.validate_packed_tensors(weights)
        expected_layers = {
            f"head.{name}.layers.{index}"
            for name in ("det_head", "map_head", "motion_plan_head")
            for index, _ in enumerate(getattr(self.head, name).layers)
        }
        if weights["modules"].keys() != expected_layers:
            missing = sorted(expected_layers - weights["modules"].keys())
            extra = sorted(weights["modules"].keys() - expected_layers)
            raise ValueError(f"Prepared decoder weights do not match: missing={missing}, extra={extra}")
        self._validate_packed_image_weights(weights)
        frame_parameters = self._frame_graph.validate_parameters(weights["frame_graph"])
        self._prepared_weights = weights
        try:
            self.runtime.prepare()
            self.img_backbone.prepare(weights["image_backbone"])
            self.img_neck.prepare(weights["fpn"])
            self._prepare_deformable_heads()
            self._prepare_asymmetric_ffns()
            self._prepare_sparse_decoder_heads()
            self._prepare_motion_planning()
            self._frame_graph.prepare(frame_parameters)
        except BaseException:
            self.close()
            raise
        self._prepared_weights = None
        self._runtime_prepared = True

    def _validate_packed_image_weights(self, weights):
        """Check ResNet/FPN parameter names and packed FP16 shapes before upload."""
        backbone = weights["image_backbone"]
        if backbone.keys() != self.img_backbone._weight_sources.keys():
            missing = sorted(self.img_backbone._weight_sources.keys() - backbone.keys())
            extra = sorted(backbone.keys() - self.img_backbone._weight_sources.keys())
            raise ValueError(f"Prepared ResNet weights do not match: missing={missing}, extra={extra}")
        for name, (conv, _) in self.img_backbone._weight_sources.items():
            weight, bias = backbone[name]
            expected = (conv.out_channels, convert.padded_conv_reduction(conv.in_channels * math.prod(conv.kernel_size)))
            if weight.dtype != FP16 or tuple(weight.shape) != expected:
                raise ValueError(f"Prepared ResNet weight {name} must have shape {expected} and dtype {FP16}")
            if bias.dtype != FP16 or tuple(bias.shape) != (conv.out_channels,):
                raise ValueError(f"Prepared ResNet bias {name} must have shape {(conv.out_channels,)} and dtype {FP16}")

        fpn = weights["fpn"]
        expected_fpn = {}
        for family in ("lateral_convs", "fpn_convs"):
            for index, layer in enumerate(getattr(self.img_neck, family)):
                conv = layer.conv
                prefix = f"img_neck.{family}.{index}.conv"
                expected_fpn[f"{prefix}.weight"] = (
                    (conv.out_channels, convert.padded_conv_reduction(conv.in_channels * math.prod(conv.kernel_size))), FP16,
                )
                expected_fpn[f"{prefix}.bias"] = ((conv.out_channels,), FP16)
        if fpn.keys() != expected_fpn.keys():
            missing = sorted(expected_fpn.keys() - fpn.keys())
            extra = sorted(fpn.keys() - expected_fpn.keys())
            raise ValueError(f"Prepared FPN weights do not match: missing={missing}, extra={extra}")
        for name, (shape, dtype) in expected_fpn.items():
            if tuple(fpn[name].shape) != shape or fpn[name].dtype != dtype:
                raise ValueError(f"Prepared FPN weight {name} must have shape {shape} and dtype {dtype}")

    def _module_checkpoint_name(self, module: nn.Module) -> str:
        for name, candidate in self.named_modules():
            if candidate is module:
                return name
        raise ValueError(f"Module is not part of this model: {type(module).__name__}")

    def _packed_layer_weights(self, layer):
        module_name = self._module_checkpoint_name(layer)
        module_weights = self._prepared_weights["modules"].get(module_name)
        if module_weights is None:
            raise ValueError(f"Prepared checkpoint is missing packed weights for {module_name}")
        return module_weights

    def export_prepared_weights(self) -> dict:
        """Pack the model's loaded training parameters for a TileLang checkpoint."""
        return convert.pack_sparsedrive_weights(self)

    def _register_deformable_heads(self):
        for head, queries in (
            (self.head.det_head, self.config.det_anchors),
            (self.head.map_head, self.config.map_anchors),
        ):
            layers = [layer for layer in head.layers if isinstance(layer, DeformableFeatureAggregation)]
            plan = layers[0]
            plan.register_kernels(
                self.config, self.runtime, self.board_batches, queries, box=head.is_box,
            )
            self._dfa_plans.append((plan, layers))

    def _prepare_deformable_heads(self):
        packed = []
        extent = 0
        for plan, layers in self._dfa_plans:
            plan.prepare()
            for layer in layers:
                views = {}
                for name, tensor in self._packed_layer_weights(layer).items():
                    nbytes = tensor.numel() * tensor.element_size()
                    views[name] = (extent, nbytes, tensor)
                    extent += (nbytes + 127) // 128 * 128
                packed.append((plan, layer, views))
        arena = self.runtime.buffer(extent)
        for plan, layer, views in packed:
            parameters = {}
            for name, (offset, nbytes, tensor) in views.items():
                buffer = arena.at(offset, nbytes)
                buffer.write(tensor)
                parameters[name] = buffer
            layer._hexagon = partial(plan.run, parameters)

    def _register_asymmetric_ffn_heads(self):
        for head, queries, prefix in (
            (self.head.det_head, self.config.det_anchors, "ffn_det"),
            (self.head.map_head, self.config.map_anchors, "ffn_map"),
        ):
            layers = [layer for layer in head.layers if isinstance(layer, AsymmetricFFN)]
            plan = layers[0]
            plan.register_kernels(self.runtime, self.board_batches, queries, prefix=prefix)
            self._ffn_plans.append((plan, layers))

    def _prepare_asymmetric_ffns(self):
        packed = []
        extent = 0
        for plan, layers in self._ffn_plans:
            plan.prepare()
            for layer in layers:
                views = {}
                for name, tensor in self._packed_layer_weights(layer).items():
                    nbytes = tensor.numel() * tensor.element_size()
                    views[name] = (extent, nbytes, tensor)
                    extent += (nbytes + 127) // 128 * 128
                packed.append((plan, layer, views))

        arena = self.runtime.buffer(extent)
        for plan, layer, views in packed:
            parameters = {}
            for name, (offset, nbytes, tensor) in views.items():
                buffer = arena.at(offset, nbytes)
                buffer.write(tensor)
                parameters[name] = buffer
            layer._hexagon = partial(plan.run, parameters)

    def _register_sparse_decoder_heads(self):
        for head, queries, history, prefix in (
            (self.head.det_head, self.config.det_anchors, self.config.det_history, "det"),
            (self.head.map_head, self.config.map_anchors, self.config.map_history, "map"),
        ):
            indexed_layers = list(zip(head.operation_order, head.layers))
            for operation, key_lengths in (
                ("gnn", {"self": queries}),
                ("temp_gnn", {"self": queries, "history": history}),
            ):
                layers = [layer for op, layer in indexed_layers if op == operation]
                if not layers:
                    continue
                plan = layers[0]
                plan.register_kernels(
                    self.runtime,
                    self.board_batches,
                    queries,
                    prefix=f"{operation}_{prefix}",
                    key_lengths=key_lengths,
                    value_pre=head.fc_before if head.is_box else None,
                    output_post=head.fc_after if head.is_box else None,
                )
                self._decoder_plans.append((plan, layers))

            norm_layers = [layer for op, layer in indexed_layers if op == "norm"]
            if norm_layers:
                norm_plan = SparseLayerNormPlan(
                    norm_layers[0], self.runtime, self.board_batches, queries,
                    prefix=f"norm_{prefix}",
                )
                self._norm_plans.append((norm_plan, norm_layers))

            refine_layers = [layer for op, layer in indexed_layers if op == "refine"]
            if refine_layers:
                refine_plan = refine_layers[0]
                refine_plan.register_kernels(
                    self.runtime, self.board_batches, queries,
                    prefix=f"refine_{prefix}",
                )
                self._refine_plans.append((refine_plan, refine_layers))

    def _prepare_sparse_decoder_heads(self):
        packed = []
        for plan, layers in self._decoder_plans:
            plan.prepare()
            for layer in layers:
                packed.append((plan, layer, self._packed_layer_weights(layer)))
        for plan, layers in self._refine_plans:
            plan.prepare()
            for layer in layers:
                packed.append((plan, layer, self._packed_layer_weights(layer)))
        for plan, layers in self._norm_plans:
            plan.prepare()
            for layer in layers:
                packed.append((plan, layer, self._packed_layer_weights(layer)))

        extent = 0
        packed_views = []
        for plan, layer, tensors in packed:
            views = {}
            for name, tensor in tensors.items():
                nbytes = tensor.numel() * tensor.element_size()
                views[name] = (extent, nbytes, tensor)
                extent += (nbytes + 127) // 128 * 128
            packed_views.append((plan, layer, views))

        arena = self.runtime.buffer(extent)
        parameters_by_layer = {}
        for plan, layer, views in packed_views:
            parameters = {}
            for name, (offset, nbytes, tensor) in views.items():
                buffer = arena.at(offset, nbytes)
                buffer.write(tensor)
                parameters[name] = buffer
            parameters_by_layer[id(layer)] = (plan, parameters)

        for plan, layers in self._decoder_plans:
            for layer in layers:
                _, parameters = parameters_by_layer[id(layer)]
                layer._hexagon = partial(plan.run, parameters)
        for plan, layers in self._norm_plans:
            for layer in layers:
                _, parameters = parameters_by_layer[id(layer)]
                layer._hexagon = partial(plan.run, parameters)
        for plan, layers in self._refine_plans:
            for layer in layers:
                _, parameters = parameters_by_layer[id(layer)]
                layer._hexagon = partial(plan.run, parameters)

    def _register_motion_planning(self):
        head = self.head.motion_plan_head
        queries = self.config.det_anchors + 1
        indexed_layers = list(zip(head.operation_order, head.layers))
        for op in ("gnn", "cross_gnn", "temp_gnn"):
            layers = [layer for stage, layer in indexed_layers if stage == op]
            if not layers:
                continue
            plan = layers[0]
            if op == "gnn":
                value_pre, output_post, input_dims, box_input = (
                    head.fc_before, head.fc_after, self.config.embed_dims, True,
                )
                keys = self.config.motion_det_queries + 1
            else:
                value_pre, output_post, input_dims, box_input = None, None, self.config.embed_dims, False
                keys = self.config.motion_map_queries
            if op == "temp_gnn":
                plan.register_kernels(
                    self.runtime,
                    self.board_batches * (self.config.det_anchors + 1),
                    1,
                    prefix=f"motion_{op}",
                    key_lengths={"history": self.config.queue_length},
                    value_pre=head.fc_before,
                    output_post=head.fc_after,
                    input_dims=self.config.embed_dims,
                    box_input=True,
                )
                self._motion_decoder_plans.append((plan, layers))
                continue
            plan.register_kernels(
                self.runtime,
                self.board_batches,
                queries,
                prefix=f"motion_{op}",
                key_lengths={"history": keys},
                value_pre=value_pre,
                output_post=output_post,
                input_dims=input_dims,
                box_input=box_input,
            )
            self._motion_decoder_plans.append((plan, layers))

        norms = [layer for op, layer in indexed_layers if op == "norm"]
        if norms:
            plan = SparseLayerNormPlan(
                norms[0],
                self.runtime,
                self.board_batches,
                queries,
                prefix="motion_norm",
            )
            self._motion_norm_plans.append((plan, norms))

        ffn_refs = [
            (index, layer) for index, (op, layer) in enumerate(indexed_layers) if op == "ffn"
        ]
        if ffn_refs:
            plan = ffn_refs[0][1]
            plan.register_kernels(
                self.runtime,
                self.board_batches,
                queries,
                prefix="motion_ffn",
            )
            self._motion_ffn_plans.append((plan, ffn_refs))

        refine_layer = next(
            layer for layer in head.layers if isinstance(layer, MotionRefinement)
        )
        refine_layer.register_kernels(
            self.runtime,
            self.board_batches,
            prefix="motion_refinement",
        )
        # The motion head already registers this module under its checkpoint key.
        object.__setattr__(self, "_motion_refine_plan", refine_layer)

    def _prepare_motion_planning(self):
        packed = []
        for plan, layers in self._motion_decoder_plans:
            plan.prepare()
            for layer in layers:
                packed.append((plan, layer, self._packed_layer_weights(layer)))
        for plan, layers in self._motion_norm_plans:
            plan.prepare()
            for layer in layers:
                packed.append((plan, layer, self._packed_layer_weights(layer)))
        for plan, layer_refs in self._motion_ffn_plans:
            plan.prepare()
            for _, layer in layer_refs:
                packed.append((plan, layer, self._packed_layer_weights(layer)))

        plan = self._motion_refine_plan
        plan.prepare()
        packed.append((plan, plan, self._packed_layer_weights(plan)))

        extent = 0
        packed_views = []
        for module_plan, module, tensors in packed:
            views = {}
            for name, tensor in tensors.items():
                nbytes = tensor.numel() * tensor.element_size()
                views[name] = (extent, nbytes, tensor)
                extent += (nbytes + 127) // 128 * 128
            packed_views.append((module_plan, module, views))

        arena = self.runtime.buffer(extent)
        parameters_by_layer = {}
        for module_plan, module, views in packed_views:
            parameters = {}
            for name, (offset, nbytes, tensor) in views.items():
                buffer = arena.at(offset, nbytes)
                buffer.write(tensor)
                parameters[name] = buffer
            parameters_by_layer[id(module)] = (module_plan, parameters)

        for module_plan, layers in self._motion_decoder_plans:
            for module in layers:
                _, parameters = parameters_by_layer[id(module)]
                module._hexagon = partial(module_plan.run, parameters)
        for module_plan, layers in self._motion_norm_plans:
            for module in layers:
                _, parameters = parameters_by_layer[id(module)]
                module._hexagon = partial(module_plan.run, parameters)
        for module_plan, layer_refs in self._motion_ffn_plans:
            for index, module in layer_refs:
                _, parameters = parameters_by_layer[id(module)]
                module._hexagon = partial(module_plan.run, parameters)
        _, parameters = parameters_by_layer[id(plan)]
        plan._hexagon = partial(plan.run, parameters)

    def coverage(self) -> dict[str, str]:
        """Report the execution backend used by each model stage."""
        implementation = "tilelang_hexagon" if self.backend == "tilelang" else "pytorch_cpu_reference"
        return dict.fromkeys(MODEL_STAGES, implementation)

    @property
    def last_profile(self):
        """Return per-Run timings from the latest completed TileLang frame, if any."""
        return self._frame_graph.last_profile if self._frame_graph is not None else None

    @torch.inference_mode()
    def forward(
        self,
        img,
        *,
        projection_mat,
        image_wh,
        timestamp,
        T_global,
        T_global_inv,
        ego_command,
    ):
        if img.ndim != 5 or img.shape[1:3] != (self.config.num_cameras, 3):
            raise ValueError(f"Expected [batch, {self.config.num_cameras}, 3, height, width] images")
        if img.shape[-2:] != self.config.input_size[::-1]:
            raise ValueError(f"Expected image width and height {self.config.input_size}")
        batch, cameras = img.shape[:2]

        # The PyTorch backend retains its original device and autocast behavior.
        if self.backend == "pytorch":
            with torch.autocast(device_type=img.device.type, enabled=self.config.use_fp16 and img.is_cuda):
                features = self.img_neck(self.img_backbone(img.flatten(0, 1)))
            features = [feat.float().reshape(batch, cameras, *feat.shape[1:]) for feat in features]
            return self.head(features, dict(
                projection_mat=projection_mat,
                image_wh=image_wh,
                timestamp=timestamp,
                T_global=T_global,
                T_global_inv=T_global_inv,
                gt_ego_fut_cmd=ego_command,
            ))

        if not self._runtime_prepared:
            raise RuntimeError("Call SparseDrive.prepare() before TileLang inference")
        # The graph owns the host/device boundary for full-frame inference.
        return self._frame_graph.run(
            img=img,
            projection_mat=projection_mat,
            image_wh=image_wh,
            timestamp=timestamp,
            T_global=T_global,
            T_global_inv=T_global_inv,
            ego_command=ego_command,
        )

    def close(self) -> None:
        if self.runtime is not None:
            self.runtime.close()
        self._prepared_weights = None
        self._runtime_prepared = False
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


__all__ = [
    "SparseDriveConfig",
    "SparseDrive",
    "SparseDriveHead",
    "ResNet",
    "FPN",
    "DeformableFeatureAggregation",
    "ResidualAttention",
    "LayerNorm",
    "SparseRefinement",
    "MotionRefinement",
    "AsymmetricFFN",
    "HexagonModelRuntime",
    "make_conv2d",
    "make_maxpool2d",
    "make_nearest_add",
]
