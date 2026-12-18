"""Run only the first SparseDrive ResNet kernel on one nuScenes frame."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import torch

if __package__:
    from .convert import SparseDriveWeightPacker, padded_conv_reduction
    from .sparsedrive_test import NuScenesFrames
    from .sparsedrive import SparseDrive, SparseDriveConfig
    from .tilelang_kernel import make_conv2d
else:
    from convert import SparseDriveWeightPacker, padded_conv_reduction
    from sparsedrive_test import NuScenesFrames
    from sparsedrive import SparseDrive, SparseDriveConfig
    from tilelang_kernel import make_conv2d


@torch.inference_mode()
def run_stem_test(checkpoint: Path, ann_file: Path, data_root: Path, timeout: float) -> None:
    """Submit the six-camera stem with the production layout and resident arguments."""
    from tilelang.hexagon.runtime.session import Run, Session

    config = SparseDriveConfig()
    dataset = NuScenesFrames(ann_file, data_root, config)
    if not dataset.infos:
        raise ValueError(f"No frames in {ann_file}")
    frame = dataset.infos[0]
    print(f"Loading first frame {frame['token']}", flush=True)
    images = dataset.frame(frame, torch.device("cpu"))["img"].flatten(0, 1)
    inputs = images.to(torch.float16).contiguous()

    print("Loading checkpoint and packing stem weights", flush=True)
    backbone = SparseDrive.from_checkpoint(checkpoint, config).img_backbone
    conv = backbone.conv1
    weight, bias = SparseDriveWeightPacker.pack_conv_batch_norm(conv, backbone.bn1)
    expected_weight_shape = (
        conv.out_channels,
        padded_conv_reduction(conv.in_channels * math.prod(conv.kernel_size)),
    )
    if tuple(weight.shape) != expected_weight_shape:
        raise ValueError(
            f"Packed stem weight has shape {tuple(weight.shape)}, expected {expected_weight_shape}"
        )
    if weight.dtype != torch.float16 or bias.dtype != torch.float16:
        raise TypeError("Packed stem weight and bias must both use FP16")
    if tuple(bias.shape) != (conv.out_channels,):
        raise ValueError(f"Packed stem bias has shape {tuple(bias.shape)}, expected {(conv.out_channels,)}")
    batch, channels, height, width = inputs.shape
    kernel_size = conv.kernel_size[0]
    padding = conv.padding[0]
    stride = conv.stride[0]
    output_shape = (
        batch,
        conv.out_channels,
        (height + 2 * padding - kernel_size) // stride + 1,
        (width + 2 * padding - kernel_size) // stride + 1,
    )
    output_nbytes = math.prod(output_shape) * inputs.element_size()
    name = (
        f"resnet.conv.b{batch}.i{channels}.o{conv.out_channels}."
        f"s{height}x{width}.k{kernel_size}.p{padding}.s{stride}.r1.a0"
    )
    stem = make_conv2d(
        batch, channels, conv.out_channels, height, width, kernel_size, padding,
        stride=stride, relu=True, residual_add=False, name=name,
    )

    print("Building and deploying the stem Session", flush=True)
    with Session([(stem, [4])], target="hexagon") as session:
        print(f"Uploading FP16 NCHW input {tuple(inputs.shape)} and packed weights", flush=True)
        arguments = []
        for tensor in (inputs, weight, bias):
            buffer = session.buffer(tensor.numel() * tensor.element_size())
            buffer.write(tensor)
            arguments.append(buffer)
        residual = session.buffer(output_nbytes)
        output = session.buffer(output_nbytes)
        arguments.extend((residual, output))

        print(f"START {name} (timeout={timeout:g}s)", flush=True)
        start = perf_counter()
        timing = session.run_sequence([Run(session.kernels[0], tuple(arguments))], timeout=timeout)
        elapsed_ms = (perf_counter() - start) * 1000
        print(
            f"DONE {name} FastRPC={timing.runs[0].arm_call_ns / 1e6:.1f}ms host={elapsed_ms:.1f}ms",
            flush=True,
        )
        print(f"Reading output {output_shape}", flush=True)
        actual = torch.frombuffer(bytearray(output.read()), dtype=torch.float16).reshape(output_shape)

    if not torch.isfinite(actual).all():
        raise RuntimeError("The stem kernel returned non-finite values")
    expected = backbone.relu(backbone.bn1(conv(images)))
    max_error = (actual.float() - expected).abs().max().item()
    print(f"Stem completed with finite output. Max abs error vs FP32 PyTorch: {max_error:.6g}", flush=True)


def main() -> None:
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=directory / "sparsedrive_stage2.pth")
    parser.add_argument("--ann-file", type=Path, default=directory / "nuscenes_infos_val.pkl")
    parser.add_argument("--data-root", type=Path, default=directory / "v1.0-mini")
    parser.add_argument("--timeout", type=float, default=120.0, help="Stem sequence timeout in seconds")
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    run_stem_test(args.checkpoint, args.ann_file, args.data_root, args.timeout)


if __name__ == "__main__":
    main()
