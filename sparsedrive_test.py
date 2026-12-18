"""Run the standalone Stage 2 model on a converted nuScenes infos PKL."""

import argparse
from collections import Counter
import json
import math
import pickle
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from PIL import Image

if __package__:
    from .sparsedrive import MODEL_STAGES, SparseDrive, SparseDriveConfig
else:
    from sparsedrive import MODEL_STAGES, SparseDrive, SparseDriveConfig


MODALITY = dict(use_lidar=False, use_camera=True, use_radar=False, use_map=False, use_external=False)
VEHICLE_CLASSES = {"car", "truck", "construction_vehicle", "bus", "trailer"}
CYCLE_CLASSES = {"bicycle", "motorcycle"}
NON_TRACKING_CLASSES = {"barrier", "traffic_cone", "construction_vehicle"}
DEFAULT_ATTRIBUTE = {
    "car": "vehicle.parked",
    "truck": "vehicle.parked",
    "construction_vehicle": "vehicle.parked",
    "bus": "vehicle.moving",
    "trailer": "vehicle.parked",
    "barrier": "",
    "motorcycle": "cycle.without_rider",
    "bicycle": "cycle.without_rider",
    "pedestrian": "pedestrian.moving",
    "traffic_cone": "",
}
DETECTION_RANGE = {
    **dict.fromkeys(VEHICLE_CLASSES, 50),
    **dict.fromkeys(CYCLE_CLASSES | {"pedestrian"}, 40),
    "barrier": 30,
    "traffic_cone": 30,
}


def quaternion_product(left, right):
    """Compose nuScenes quaternions stored in [w, x, y, z] order."""
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    scalar = left[0] * right[0] - np.dot(left[1:], right[1:])
    vector = left[0] * right[1:] + right[0] * left[1:] + np.cross(left[1:], right[1:])
    return np.concatenate(([scalar], vector))


def pose_matrix(quaternion, translation):
    """Build the homogeneous transform for a nuScenes sensor or ego pose."""
    q = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (
        (1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)),
        (2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)),
        (2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)),
    )
    transform[:3, 3] = translation
    return transform


class NuScenesFrames:
    """Read the validation index and reproduce the repository's test preprocessing."""

    def __init__(self, ann_file, data_root, config):
        with ann_file.open("rb") as stream:
            annotations = pickle.load(stream)
        self.infos = sorted(annotations["infos"], key=lambda info: info["timestamp"])
        self.version = annotations["metadata"]["version"]
        self.data_root = data_root
        self.config = config
        self.mean = np.array([config.image_mean], dtype=np.float32).astype(np.float64)
        self.std_inv = 1 / np.array([config.image_std], dtype=np.float32).astype(np.float64)

        width, height = config.input_size
        raw_width, raw_height = config.source_size
        self.resize = max(height / raw_height, width / raw_width)
        left = max(0, int(raw_width * self.resize) - width) // 2
        top = int(raw_height * self.resize) - height
        self.crop = (left, top, left + width, top + height)
        self.image_transform = np.eye(4)
        self.image_transform[0, 0] = self.image_transform[1, 1] = self.resize
        self.image_transform[:2, 2] = (-left, -top)

    def image_path(self, stored):
        """Resolve the original path or rebase its samples/sweeps suffix."""
        stored = str(stored).replace("\\", "/")
        path = Path(stored)
        if self.data_root is not None:
            parts = stored.split("/")
            for folder in ("samples", "sweeps"):
                if folder in parts:
                    return self.data_root.joinpath(*parts[parts.index(folder):])
            if not path.is_absolute():
                return self.data_root / path
        return path

    def load_camera(self, camera):
        """Load one camera image and transform its LiDAR projection with the crop."""
        path = self.image_path(camera["data_path"])
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Expected a three-channel camera image: {path}")
        height, width = bgr.shape[:2]
        size = (int(width * self.resize), int(height * self.resize))
        image = np.array(Image.fromarray(bgr).resize(size).crop(self.crop), dtype=np.float32)
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB, image)
        cv2.subtract(image, self.mean, image)
        cv2.multiply(image, self.std_inv, image)

        rotation = np.linalg.inv(camera["sensor2lidar_rotation"])
        translation = camera["sensor2lidar_translation"] @ rotation.T
        lidar_to_camera = np.eye(4)
        lidar_to_camera[:3, :3] = rotation
        lidar_to_camera[:3, 3] = -translation
        intrinsics = np.eye(4)
        intrinsics[:3, :3] = camera["cam_intrinsic"]
        projection = self.image_transform @ (intrinsics @ lidar_to_camera)
        return image.transpose(2, 0, 1), projection.astype(np.float32)

    def frame(self, info, device):
        """Assemble a batch of one frame, preserving camera order and timestamp precision."""
        if len(info["cams"]) != self.config.num_cameras:
            raise ValueError(f"Expected {self.config.num_cameras} cameras for sample {info['token']}")
        images, matrices = zip(*(self.load_camera(cam) for cam in info["cams"].values()))
        lidar_to_global = (
            pose_matrix(info["ego2global_rotation"], info["ego2global_translation"])
            @ pose_matrix(info["lidar2ego_rotation"], info["lidar2ego_translation"])
        )
        width, height = self.config.input_size
        fields = dict(
            img=np.ascontiguousarray(np.stack(images)),
            projection_mat=np.stack(matrices),
            image_wh=np.tile(np.array([width, height], dtype=np.float32), (len(images), 1)),
            timestamp=np.array(info["timestamp"] / 1e6, dtype=np.float64),
            T_global=lidar_to_global,
            T_global_inv=np.linalg.inv(lidar_to_global),
            ego_command=np.asarray(info["gt_ego_fut_cmd"], dtype=np.float32),
        )
        return {key: torch.from_numpy(value).unsqueeze(0).to(device) for key, value in fields.items()}


def detection_attribute(name, velocity):
    """Use the repository's category/speed rule for the nuScenes attribute field."""
    if math.hypot(*velocity) > 0.2:
        if name in VEHICLE_CLASSES:
            return "vehicle.moving"
        if name in CYCLE_CLASSES:
            return "cycle.with_rider"
    elif name == "pedestrian":
        return "pedestrian.standing"
    elif name == "bus":
        return "vehicle.stopped"
    return DEFAULT_ATTRIBUTE[name]


def format_frame(info, prediction, config):
    """Format detection, tracking, map, and motion outputs for one sample token."""
    token = info["token"]
    lidar_to_ego = pose_matrix(info["lidar2ego_rotation"], info["lidar2ego_translation"])
    ego_to_global = pose_matrix(info["ego2global_rotation"], info["ego2global_translation"])
    world_rotation = quaternion_product(info["ego2global_rotation"], info["lidar2ego_rotation"])
    result = prediction["img_bbox"]
    detection, tracking, motion = [], [], []
    for i, (box, label, score) in enumerate(zip(
        result["boxes_3d"].numpy(), result["labels_3d"].tolist(), result["scores_3d"].tolist()
    )):
        name = config.class_names[label]
        ego_center = lidar_to_ego[:3, :3] @ box[:3] + lidar_to_ego[:3, 3]
        center = ego_to_global[:3, :3] @ ego_center + ego_to_global[:3, 3]
        angle = float(box[6]) / 2
        orientation = quaternion_product(world_rotation, (math.cos(angle), 0, 0, math.sin(angle)))
        ego_velocity = lidar_to_ego[:3, :3] @ (box[7], box[8], 0)
        velocity = (ego_to_global[:3, :3] @ ego_velocity)[:2].tolist()
        common = dict(
            sample_token=token, translation=center.tolist(), size=box[[4, 3, 5]].tolist(),
            rotation=orientation.tolist(), velocity=velocity,
        )
        det = dict(
            **common, detection_name=name, detection_score=score,
            attribute_name=detection_attribute(name, velocity),
        )
        if score >= config.motion_threshold:
            # Motion export uses all ranges and keeps trajectories in LiDAR XY.
            motion.append(dict(det, trajs=result["trajs_3d"][i].tolist()))
        if np.linalg.norm(ego_center[:2]) <= DETECTION_RANGE[name]:
            detection.append(det)
            if name not in NON_TRACKING_CLASSES and result["cls_scores"][i] >= config.tracking_threshold:
                tracking.append(dict(
                    **common, tracking_name=name, tracking_score=score,
                    tracking_id=str(result["instance_ids"][i].item()),
                ))

    vectors = dict(vectors=[], scores=[], labels=[])
    for vector, score, label in zip(result["vectors"], result["scores"], result["labels"]):
        if len(vector) >= 2:
            vectors["vectors"].append(vector.tolist())
            vectors["scores"].append(float(score))
            vectors["labels"].append(int(label))
    return detection, tracking, vectors, motion


def save_outputs(outputs, infos, config, pkl_path, json_path):
    """Save the raw per-frame PKL and the nuScenes submission JSONs."""
    submissions = [dict(meta=MODALITY, results={}), dict(meta=MODALITY, results={}),
                   dict(results={}), dict(meta=MODALITY, results={})]
    paths = [
        json_path, json_path.with_name("results_nusc_tracking.json"),
        json_path.with_name("submission_vector.json"), json_path.with_name("results_nusc_motion.json"),
    ]
    for info, output in zip(infos, outputs):
        for submission, results in zip(submissions, format_frame(info, output, config)):
            submission["results"][info["token"]] = results

    pkl_path.parent.mkdir(parents=True, exist_ok=True)
    with pkl_path.open("wb") as stream:
        pickle.dump(outputs, stream, protocol=4)
    print(f"PKL written to {pkl_path}")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    for path, submission in zip(paths, submissions):
        with path.open("w", encoding="utf-8") as stream:
            json.dump(submission, stream, allow_nan=False)
        print(f"JSON written to {path}")


def print_profile(totals_ns, calls, board_wall_ns, frames):
    """Summarize the FastRPC timings by kernel across the profiled frames."""
    print(f"\nHexagon profile ({frames} frames)")
    print(f"Board sequence wall time  {board_wall_ns / frames / 1e6:.3f} ms/frame")
    print(f"Sum of FastRPC calls     {totals_ns.total() / frames / 1e6:.3f} ms/frame")
    width = max(len("Kernel"), max(map(len, totals_ns), default=0))
    print(f"{'Kernel':<{width}}  {'Calls':>8}  {'Total ms':>12}  {'ms/frame':>12}  {'ms/call':>12}")
    for name, elapsed_ns in totals_ns.most_common():
        elapsed_ms = elapsed_ns / 1e6
        count = calls[name]
        print(f"{name:<{width}}  {count:8d}  {elapsed_ms:12.3f}  {elapsed_ms / frames:12.3f}  {elapsed_ms / count:12.3f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    # import meta data address
    parser.add_argument("--ann-file", type=Path, required=True, help="Converted nuScenes infos PKL")
    # import weights address
    parser.add_argument(
        "--checkpoint", type=Path, required=True,
        help="Full-model prepared TileLang checkpoint created by convert.py",
    )
    # import
    parser.add_argument("--data-root", type=Path, help="Override the root containing samples/ and sweeps/")
    parser.add_argument("--out", type=Path, help="Raw prediction PKL path")
    parser.add_argument("--json-out", type=Path, help="Detection JSON path and directory for the other JSONs")
    parser.add_argument(
        "--require-all-tilelang",
        action="store_true",
        help="Require the full Hexagon TileLang frame graph",
    )
    parser.add_argument("--limit", type=int, help="Run only the first N frames in timestamp order")
    parser.add_argument("--profile", action="store_true", help="Print per-kernel Hexagon FastRPC timings")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    return args


def main():
    args = parse_args()
    config = SparseDriveConfig()
    dataset = NuScenesFrames(args.ann_file, args.data_root, config)
    infos = dataset.infos[:args.limit]
    if not infos:
        raise ValueError(f"The sample index is empty: {args.ann_file}")

    default_dir = Path("./work_dirs/sparsedrive_tilelang")
    output_name = "results_mini.pkl" if dataset.version == "v1.0-mini" else "results.pkl"
    pkl_path = args.out or default_dir / output_name
    json_path = args.json_out or pkl_path.with_name("results_nusc.json")
    if json_path.name in {"results_nusc_tracking.json", "submission_vector.json", "results_nusc_motion.json"}:
        raise ValueError("--json-out must have a distinct filename for the detection submission")
    if pkl_path.suffix.lower() not in {".pkl", ".pickle"} or json_path.suffix.lower() != ".json":
        raise ValueError("Use a .pkl or .pickle path for --out and a .json path for --json-out")

    model = None
    try:
        model = SparseDrive.from_checkpoint(
            args.checkpoint,
            config,
            backend="tilelang",
            require_all_tilelang=args.require_all_tilelang,
        )
        coverage = model.coverage()
        print("TileLang stage coverage:", flush=True)
        for stage in MODEL_STAGES:
            print(f"  {stage}: {coverage[stage]}", flush=True)
        execution_device = torch.device("cpu")

        if args.profile:
            kernel_names = tuple(kernel.name for kernel in model.runtime.session.kernels)
            profile_totals_ns = Counter()
            profile_calls = Counter()
            board_wall_ns = 0

        print(f"Running {len(infos)} {dataset.version} frames on Hexagon", flush=True)
        start = time.time()
        outputs = []
        for i, info in enumerate(infos, start=1):
            # Keep the same chronological stream and time-gap handling as tools/test.py.
            outputs.extend(model(**dataset.frame(info, execution_device)))
            if args.profile:
                profile = model.last_profile
                board_wall_ns += profile.board_wall_ns
                for run in profile.runs:
                    name = kernel_names[run.kernel_index]
                    profile_totals_ns[name] += run.arm_call_ns
                    profile_calls[name] += 1
            if i == 1 or i % 10 == 0 or i == len(infos):
                print(f"Processed {i}/{len(infos)} frames", flush=True)
        end = time.time()
        print(end - start)
        if args.profile:
            print_profile(profile_totals_ns, profile_calls, board_wall_ns, len(infos))
        save_outputs(outputs, infos, config, pkl_path, json_path)
    finally:
        if model is not None:
            model.close()


if __name__ == "__main__":
    main()
