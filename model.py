"""Standalone PyTorch inference for SparseDrive Small Stage 2.

The module hierarchy keeps the names in the released checkpoint. Sparse
decoders and temporal updates follow the implementations in this repository.
Input assembly and nuScenes result serialization live in model_test.py.
"""

import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


# Encoded box layout. Decoded boxes replace the two heading values with yaw.
X, Y, Z, W, L, H, SIN_YAW, COS_YAW, VX, VY, VZ = range(11)
CNS = 0
YAW = 6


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


class Bottleneck(nn.Module):
    """ResNet bottleneck with the PyTorch-style stride in the 3x3 convolution."""

    def __init__(self, in_channels, channels, stride):
        super().__init__()
        out_channels = channels * 4
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(channels, out_channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if stride != 1 or in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        residual = self.downsample(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return self.relu(self.bn3(self.conv3(x)) + residual)


class ResNet(nn.Module):
    """Image backbone returning the four residual stages at strides 4 to 32."""

    def __init__(self, config):
        super().__init__()
        stem_width = config.backbone_widths[0]
        self.conv1 = nn.Conv2d(3, stem_width, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(stem_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.stage_names = []
        in_channels = stem_width
        for index, (channels, num_blocks) in enumerate(
            zip(config.backbone_widths, config.backbone_blocks)
        ):
            blocks = [Bottleneck(in_channels, channels, 1 if index == 0 else 2)]
            in_channels = channels * 4
            blocks.extend(Bottleneck(in_channels, channels, 1) for _ in range(num_blocks - 1))
            name = f"layer{index + 1}"
            self.add_module(name, nn.Sequential(*blocks))
            self.stage_names.append(name)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        outputs = []
        for name in self.stage_names:
            x = getattr(self, name)(x)
            outputs.append(x)
        return outputs


class FPNConv(nn.Module):
    """Convolution wrapper preserving the checkpoint's `.conv` parameter names."""

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)

    def forward(self, x):
        return self.conv(x)


class FPN(nn.Module):
    """Top-down feature pyramid supplying the image scales used by the heads."""

    def __init__(self, config):
        super().__init__()
        dims = config.embed_dims
        self.lateral_convs = nn.ModuleList(
            FPNConv(width * 4, dims, 1) for width in config.backbone_widths
        )
        self.fpn_convs = nn.ModuleList(FPNConv(dims, dims, 3) for _ in self.lateral_convs)

    def forward(self, features):
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, features)]
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i], size=laterals[i - 1].shape[-2:], mode="nearest"
            )
        return [conv(x) for conv, x in zip(self.fpn_convs, laterals)]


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


class AsymmetricFFN(nn.Module):
    """Pre-normalized feed-forward block with the original residual projection."""

    def __init__(self, input_dims, embed_dims, hidden_dims):
        super().__init__()
        self.pre_norm = nn.LayerNorm(input_dims)
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(input_dims, hidden_dims), nn.ReLU(inplace=True)),
            nn.Linear(hidden_dims, embed_dims),
        )
        # The Stage 2 checkpoint contains this projection for all three heads.
        self.identity_fc = nn.Linear(input_dims, embed_dims)

    def forward(self, x):
        x = self.pre_norm(x)
        return self.identity_fc(x) + self.layers(x)


class ResidualAttention(nn.Module):
    """Position-aware attention with packed Q/K/V and the original residual."""

    def __init__(self, dims, groups, *, use_fp16=False, sequence_attention=False):
        super().__init__()
        self.attn = nn.MultiheadAttention(dims, groups, batch_first=True)
        self.use_fp16 = use_fp16
        self.sequence_attention = sequence_attention

    def forward(self, query, key=None, value=None, query_pos=None, key_pos=None,
                key_padding_mask=None):
        identity = query
        key = query if key is None else key
        value = key if value is None else value
        if key_pos is None and query_pos is not None and query_pos.shape == key.shape:
            key_pos = query_pos
        if query_pos is not None:
            query = query + query_pos
        if key_pos is not None:
            key = key + key_pos
        with torch.autocast(device_type=query.device.type, enabled=self.use_fp16 and query.is_cuda):
            output = self.attn(
                query, key, value, key_padding_mask=key_padding_mask,
                need_weights=self.sequence_attention,
            )[0]
        return identity + output.to(identity.dtype)


class DeformableFeatureAggregation(nn.Module):
    """Sample calibrated multi-view features using the CUDA op's coordinate rules."""

    def __init__(self, config, keypoint_generator):
        super().__init__()
        self.kps_generator = keypoint_generator
        self.num_pts = keypoint_generator.num_pts
        self.num_cams = config.num_cameras
        self.num_levels = len(config.backbone_blocks)
        self.num_groups = config.num_groups
        self.group_dims = config.embed_dims // config.num_groups
        self.chunk_size = config.sampling_chunk_size
        dims = config.embed_dims
        self.output_proj = nn.Linear(dims, dims)
        self.camera_encoder = nn.Sequential(*linear_relu_ln(dims, 1, 2, 12))
        self.weights_fc = nn.Linear(dims, self.num_groups * self.num_levels * self.num_pts)

    def forward(self, instance_feature, anchor, anchor_embed, feature_maps, metas):
        batch, num_queries, channels = instance_feature.shape
        projection = metas["projection_mat"]
        points = self.kps_generator(anchor, instance_feature)
        homogeneous = torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)
        pixel = (projection[:, :, None, None] @ homogeneous[:, None, ..., None]).squeeze(-1)
        uv = pixel[..., :2] / pixel[..., 2:3].clamp(min=1e-5)
        uv = uv / metas["image_wh"][:, :, None, None]
        valid = ((uv > 0) & (uv < 1)).all(dim=-1, keepdim=True)
        grid = torch.where(valid, uv * 2 - 1, -3.0)

        # Camera/scale/point weights share one softmax for each channel group.
        camera = self.camera_encoder(projection[:, :, :3].reshape(batch, self.num_cams, 12))
        logits = self.weights_fc((instance_feature + anchor_embed)[:, :, None] + camera[:, None])
        weights = logits.reshape(batch, num_queries, -1, self.num_groups).softmax(dim=2)
        weights = weights.reshape(
            batch, num_queries, self.num_cams, self.num_levels, self.num_pts, self.num_groups
        )
        maps = [feature.flatten(0, 1) for feature in feature_maps]
        outputs = []
        # Chunk queries so map sampling does not materialize every scale at once.
        for start in range(0, num_queries, self.chunk_size):
            end = min(start + self.chunk_size, num_queries)
            grid_chunk = grid[:, :, start:end].flatten(0, 1)
            fused = instance_feature.new_zeros((batch, end - start, self.num_groups, self.group_dims))
            for level, feature in enumerate(maps):
                sampled = F.grid_sample(feature, grid_chunk, align_corners=False)
                sampled = sampled.reshape(
                    batch, self.num_cams, self.num_groups, self.group_dims, end - start, self.num_pts
                ).permute(0, 4, 1, 5, 2, 3)
                fused += (sampled * weights[:, start:end, :, level, :, :, None]).sum(dim=(2, 3))
            outputs.append(fused.reshape(batch, end - start, channels))
        return torch.cat([self.output_proj(torch.cat(outputs, dim=1)), instance_feature], dim=-1)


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


class SparseRefinement(nn.Module):
    """Update box or polyline geometry and predict sparse-query scores."""

    def __init__(self, dims, output_dims, classes, is_box):
        super().__init__()
        self.is_box = is_box
        self.layers = nn.Sequential(
            *linear_relu_ln(dims, 2, 2), nn.Linear(dims, output_dims), Scale([1.0] * output_dims),
        )
        self.cls_layers = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, classes))
        if is_box:
            self.quality_layers = nn.Sequential(*linear_relu_ln(dims, 1, 2), nn.Linear(dims, 2))

    def forward(self, feature, anchor, anchor_embed, time_interval):
        embedded = feature + anchor_embed
        output = self.layers(embedded)
        quality = None
        if self.is_box:
            geometry = output[..., :VX] + anchor[..., :VX]
            velocity = output[..., VX:] / time_interval[:, None, None] + anchor[..., VX:]
            output = torch.cat([geometry, velocity], dim=-1)
            quality = self.quality_layers(embedded)
        else:
            output = output + anchor
        return output, self.cls_layers(feature), quality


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

    def __init__(self, config, is_box):
        super().__init__()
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
        attention = lambda: ResidualAttention(attention_dims, config.num_groups, use_fp16=config.use_fp16)
        factories = {
            "gnn": attention,
            "temp_gnn": attention,
            "norm": lambda: nn.LayerNorm(dims),
            "ffn": lambda: AsymmetricFFN(dims * 2, dims, dims * 4),
            "deformable": lambda: DeformableFeatureAggregation(config, keypoints(config)),
            "refine": lambda: SparseRefinement(dims, regression_dims, classes, is_box),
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


class MotionRefinement(nn.Module):
    """Score agent and ego trajectory modes and predict their future offsets."""

    def __init__(self, config):
        super().__init__()
        self.config = config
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

    def forward(self, motion_query, plan_query, ego_query):
        motion_score = self.motion_cls_branch(motion_query).squeeze(-1)
        motion = self.motion_reg_branch(motion_query).unflatten(-1, (self.config.motion_steps, 2))
        plan_score = self.plan_cls_branch(plan_query).squeeze(-1)
        plan = self.plan_reg_branch(plan_query).unflatten(-1, (self.config.plan_steps, 2))
        return motion_score, motion, plan_score, plan, self.plan_status_branch(ego_query)


class MotionPlanningHead(nn.Module):
    """Fuse tracked object history and map context to predict agent and ego motion."""

    def __init__(self, config):
        super().__init__()
        self.config = config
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

        stage_order = ["temp_gnn", "gnn", "norm", "cross_gnn", "norm", "ffn", "norm"]
        self.operation_order = stage_order * config.motion_decoder_layers + ["refine"]
        factories = {
            "temp_gnn": lambda: ResidualAttention(dims * 2, config.num_groups, sequence_attention=True),
            "gnn": lambda: ResidualAttention(dims * 2, config.num_groups, use_fp16=config.use_fp16),
            "norm": lambda: nn.LayerNorm(dims),
            "cross_gnn": lambda: ResidualAttention(dims, config.num_groups, use_fp16=config.use_fp16),
            "ffn": lambda: AsymmetricFFN(dims, dims, dims * 2),
            "refine": lambda: MotionRefinement(config),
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

    def __init__(self, config):
        super().__init__()
        self.det_head = SparseHead(config, is_box=True)
        self.map_head = SparseHead(config, is_box=False)
        self.motion_plan_head = MotionPlanningHead(config)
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

class SparseDrive(nn.Module):
    """Run one synchronized camera frame per stream and retain temporal state."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config if config is not None else SparseDriveConfig()
        self.img_backbone = ResNet(self.config)
        self.img_neck = FPN(self.config)
        self.head = SparseDriveHead(self.config)

    @classmethod
    def from_checkpoint(cls, path, config=None):
        """Load inference weights and all four prior tensors from a trusted checkpoint."""
        if not Path(path).is_file():
            raise FileNotFoundError(f"SparseDrive checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        state = checkpoint.get("state_dict", checkpoint)
        # Drop the auxiliary depth-supervision branch. Every inference parameter
        # must match, including the anchor banks and motion/plan priors.
        state = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
        state = {key: value for key, value in state.items() if not key.startswith("depth_branch.")}
        model = cls(config)
        model.load_state_dict(state, strict=True)
        return model.eval()

    def reset(self):
        """Start a fresh stream when the caller switches independent sequences."""
        self.head.det_head.instance_bank.reset()
        self.head.map_head.instance_bank.reset()
        self.head.motion_plan_head.instance_queue.reset()

    @torch.inference_mode()
    def forward(self, img, *, projection_mat, image_wh, timestamp, T_global, T_global_inv,
                ego_command):
        """Accept [batch, camera, RGB, height, width] images and calibrated frame data."""
        if img.ndim != 5 or img.shape[1:3] != (self.config.num_cameras, 3):
            raise ValueError(f"Expected [batch, {self.config.num_cameras}, 3, height, width] images")
        if img.shape[-2:] != self.config.input_size[::-1]:
            raise ValueError(f"Expected image width and height {self.config.input_size}")
        batch, cameras = img.shape[:2]
        with torch.autocast(device_type=img.device.type, enabled=self.config.use_fp16 and img.is_cuda):
            features = self.img_neck(self.img_backbone(img.flatten(0, 1)))
        features = [feat.float().reshape(batch, cameras, *feat.shape[1:]) for feat in features]
        return self.head(features, dict(
            projection_mat=projection_mat, image_wh=image_wh, timestamp=timestamp,
            T_global=T_global, T_global_inv=T_global_inv, gt_ego_fut_cmd=ego_command,
        ))



