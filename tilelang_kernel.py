"""Static-shape TileLang operators for the resident SparseDrive frame graph.

Dense convolutions and projections use HMX tiles. The remaining operators
use Hexagon loops and HVX where the backend can vectorize them. Temporal and
attention masks cross the FastRPC ABI as signed bytes with values 0 or 1.
"""

CONV_BLOCK_M = 32
CONV_BLOCK_N = 64
CONV_BLOCK_K = 128
POINTWISE_BLOCK = 256


def _safe_symbol(name):
    """Return a C identifier for a generated SparseDrive entry point."""
    return name.replace(".", "_").replace("-", "_")


def make_feature_concat_widths(rows, left_width, right_width, *, name):
    """Concatenate two resident row-major tensors with independent widths.

    The existing ``make_feature_concat`` covers the symmetric attention case.
    Output decoders and anchor encoders also need to join branches such as
    ``3 + 32 + 32 + 64``.  Keeping this operation as a TileLang kernel avoids
    materialising those joins in a host tensor between decoder rounds.
    """
    from tilelang.hexagon import language as T

    output_width = left_width + right_width
    elements = rows * output_width

    @T.prim_func
    def concatenate(
        left: T.Tensor((rows, left_width), "float32"),
        right: T.Tensor((rows, right_width), "float32"),
        output: T.Tensor((rows, output_width), "float32"),
    ):
        with T.Kernel(T.ceildiv(elements, POINTWISE_BLOCK)) as block:
            for lane in T.Parallel(POINTWISE_BLOCK):
                index = block * POINTWISE_BLOCK + lane
                row = index // output_width
                column = index % output_width
                if row < rows:
                    output[row, column] = T.if_then_else(
                        column < left_width,
                        left[row, column],
                        right[row, column - left_width],
                    )

    return concatenate.with_attr("global_symbol", _safe_symbol(name))


def make_sigmoid_argmax(batch, rows, classes, *, sigmoid=True, name):
    """Reduce class logits to a score and label on the device.

    SparseDrive uses this reduction before every top-k selection.  The kernel
    deliberately keeps the reduction deterministic by retaining the first
    class when two logits compare equal.
    """
    from tilelang.hexagon import language as T

    @T.prim_func
    def reduce_logits(
        logits: T.Tensor((batch, rows, classes), "float32"),
        scores: T.Tensor((batch, rows), "float32"),
        labels: T.Tensor((batch, rows), "int32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (batch_index, row):
            best = T.alloc_local((1,), "float32")
            label = T.alloc_local((1,), "int32")
            first = logits[batch_index, row, 0]
            best[0] = T.sigmoid(first) if sigmoid else first
            label[0] = 0
            for cls in T.serial(1, classes):
                logit = logits[batch_index, row, cls]
                value = T.sigmoid(logit) if sigmoid else logit
                if value > best[0]:
                    best[0] = value
                    label[0] = cls
            scores[batch_index, row] = best[0]
            labels[batch_index, row] = label[0]

    return reduce_logits.with_attr("global_symbol", _safe_symbol(name))


def make_topk_rows(batch, rows, k, *, name):
    """Select row indices with a bounded deterministic device-side sort.

    ``topk`` is used for temporal bank selection, motion query selection and
    final output decoding.  Hexagon does not expose a general-purpose sort
    primitive through the TileLang dialect, so this fixed-shape selection sort
    keeps the operation in the generated kernel and leaves no host index
    tensor between stages.  Model sizes are static and are checked by the
    caller before registration.
    """
    from tilelang.hexagon import language as T

    if not 0 < k <= rows:
        raise ValueError(f"top-k requires 0 < k <= {rows}, got {k}")

    @T.prim_func
    def topk(
        scores: T.Tensor((batch, rows), "float32"),
        values: T.Tensor((batch, k), "float32"),
        indices: T.Tensor((batch, k), "int32"),
    ):
        with T.Kernel(batch, num_workers=4) as batch_index:
            used = T.alloc_local((rows,), "int32")
            best = T.alloc_local((1,), "int32")
            for row in T.serial(rows):
                used[row] = 0
            for output_row in T.serial(k):
                best[0] = -1
                for row in T.serial(rows):
                    if used[row] == 0 and (best[0] < 0 or scores[batch_index, row] > scores[batch_index, T.max(best[0], 0)]):
                        best[0] = row
                selected = T.max(best[0], 0)
                values[batch_index, output_row] = scores[batch_index, selected]
                indices[batch_index, output_row] = selected
                used[selected] = 1

    return topk.with_attr("global_symbol", _safe_symbol(name))


def make_gather_rows(batch, rows, width, k, *, dtype="float32", name):
    """Gather ``[batch, rows, width]`` by resident ``[batch, k]`` indices."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def gather(
        source: T.Tensor((batch, rows, width), dtype),
        indices: T.Tensor((batch, k), "int32"),
        output: T.Tensor((batch, k, width), dtype),
    ):
        with T.Kernel(batch, k, T.ceildiv(width, POINTWISE_BLOCK)) as (batch_index, output_row, block):
            for lane in T.Parallel(POINTWISE_BLOCK):
                column = block * POINTWISE_BLOCK + lane
                if column < width:
                    output[batch_index, output_row, column] = source[
                        batch_index, indices[batch_index, output_row], column
                    ]

    return gather.with_attr("global_symbol", _safe_symbol(name))


def make_decode_boxes(batch, rows, *, name):
    """Decode log dimensions and sine/cosine heading on Hexagon."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def decode(
        anchors: T.Tensor((batch, rows, 11), "float32"),
        boxes: T.Tensor((batch, rows, 10), "float32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (b, row):
            for axis in T.unroll(3):
                boxes[b, row, axis] = anchors[b, row, axis]
                boxes[b, row, axis + 3] = T.exp(anchors[b, row, axis + 3])
                boxes[b, row, axis + 7] = anchors[b, row, axis + 8]
            boxes[b, row, 6] = T.atan2(anchors[b, row, 6], anchors[b, row, 7])

    return decode.with_attr("global_symbol", _safe_symbol(name))


def make_cumsum_trajectory(batch, rows, steps, *, name):
    """Integrate per-step XY offsets from the zero origin on the device."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def cumsum(
        offsets: T.Tensor((batch, rows, steps, 2), "float32"),
        trajectories: T.Tensor((batch, rows, steps, 2), "float32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (batch_index, row):
            running_x = T.alloc_local((1,), "float32")
            running_y = T.alloc_local((1,), "float32")
            running_x[0] = T.float32(0)
            running_y[0] = T.float32(0)
            for step in T.serial(steps):
                running_x[0] = running_x[0] + offsets[batch_index, row, step, 0]
                running_y[0] = running_y[0] + offsets[batch_index, row, step, 1]
                trajectories[batch_index, row, step, 0] = running_x[0]
                trajectories[batch_index, row, step, 1] = running_y[0]

    return cumsum.with_attr("global_symbol", _safe_symbol(name))


def make_image_cast(elements, *, name):
    """Convert input pixels to the image encoder's FP16 layout on Hexagon."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def cast(image: T.Tensor((elements,), "float32"), output: T.Tensor((elements,), "float16")):
        with T.Kernel(T.ceildiv(elements, POINTWISE_BLOCK), num_workers=4) as block:
            for lane in T.Parallel(POINTWISE_BLOCK):
                index = block * POINTWISE_BLOCK + lane
                if index < elements:
                    output[index] = T.Cast("float16", image[index])

    return cast.with_attr("global_symbol", name)


def make_frame_metadata(batch, default_dt, max_dt, *, name):
    """Compute relative frame metadata from FP32 poses and integer microseconds."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def metadata(
        timestamp_us: T.Tensor((batch,), "int64"),
        pose: T.Tensor((batch, 4, 4), "float32"),
        inverse_pose: T.Tensor((batch, 4, 4), "float32"),
        old_timestamp_us: T.Tensor((batch,), "int64"),
        old_pose: T.Tensor((batch, 4, 4), "float32"),
        has_history: T.int32,
        next_timestamp_us: T.Tensor((batch,), "int64"),
        next_pose: T.Tensor((batch, 4, 4), "float32"),
        transform: T.Tensor((batch, 3, 4), "float32"),
        raw_dt: T.Tensor((batch,), "float32"),
        dt: T.Tensor((batch,), "float32"),
        valid: T.Tensor((batch,), "int8"),
    ):
        with T.Kernel(batch) as b:
            # Subtract the integer epoch timestamps before converting the small
            # relative interval to FP32 so sub-frame precision is retained.
            delta = T.if_then_else(
                has_history != 0,
                T.Cast("float32", timestamp_us[b] - old_timestamp_us[b]) * T.float32(1.0e-6),
                T.float32(0),
            )
            is_valid = has_history != 0 and T.abs(delta) <= T.float32(max_dt)
            raw_dt[b] = delta
            dt[b] = T.if_then_else(is_valid and delta != T.float32(0), delta, T.float32(default_dt))
            valid[b] = T.Cast("int8", is_valid)
            next_timestamp_us[b] = timestamp_us[b]
            for row, col in T.grid(4, 4):
                next_pose[b, row, col] = pose[b, row, col]
                if row < 3:
                    if has_history != 0:
                        value = inverse_pose[b, row, 0] * old_pose[b, 0, col]
                        value = value + inverse_pose[b, row, 1] * old_pose[b, 1, col]
                        value = value + inverse_pose[b, row, 2] * old_pose[b, 2, col]
                        value = value + inverse_pose[b, row, 3] * old_pose[b, 3, col]
                        transform[b, row, col] = value
                    else:
                        transform[b, row, col] = T.Cast("float32", row == col)

    return metadata.with_attr("global_symbol", name)


def _box_projection():
    from tilelang.hexagon import language as T

    @T.macro
    def project(boxes, b, row, column, matrix, delta):
        x = boxes[b, row, 0] + boxes[b, row, 8] * delta
        y = boxes[b, row, 1] + boxes[b, row, 9] * delta
        z = boxes[b, row, 2] + boxes[b, row, 10] * delta
        center_axis = T.min(column, 2)
        center = matrix[b, center_axis, 0] * x + matrix[b, center_axis, 1] * y + matrix[b, center_axis, 2] * z + matrix[b, center_axis, 3]
        heading_axis = T.max(T.min(7 - column, 1), 0)
        heading = matrix[b, heading_axis, 0] * boxes[b, row, 7] + matrix[b, heading_axis, 1] * boxes[b, row, 6]
        velocity_axis = T.max(column - 8, 0)
        velocity = (matrix[b, velocity_axis, 0] * boxes[b, row, 8]
                    + matrix[b, velocity_axis, 1] * boxes[b, row, 9]
                    + matrix[b, velocity_axis, 2] * boxes[b, row, 10])
        return T.Select(column < 3, center, T.Select(
            column < 6, boxes[b, row, column], T.Select(column < 8, heading, velocity),
        ))

    return project


def make_project_anchors(batch, rows, width, *, box, name):
    """Project cached object boxes or map polylines into the current LiDAR frame."""
    from tilelang.hexagon import language as T

    box_coordinate = _box_projection()

    @T.prim_func
    def project(
        source: T.Tensor((batch, rows, width), "float32"),
        transform: T.Tensor((batch, 3, 4), "float32"),
        raw_dt: T.Tensor((batch,), "float32"),
        output: T.Tensor((batch, rows, width), "float32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (b, row):
            for col in T.unroll(width):
                if box:
                    output[b, row, col] = box_coordinate(source, b, row, col, transform, raw_dt[b])
                else:
                    axis = col % 2
                    point = col - axis
                    output[b, row, col] = (
                        transform[b, axis, 0] * source[b, row, point]
                        + transform[b, axis, 1] * source[b, row, point + 1]
                        + transform[b, axis, 3]
                    )

    return project.with_attr("global_symbol", name)


def make_slice_rows(rows, width, start, length, *, name):
    """Extract one coordinate branch from contiguous anchor rows."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def extract(source: T.Tensor((rows, width), "float32"), output: T.Tensor((rows, length), "float32")):
        with T.Kernel(rows, num_workers=4) as row:
            for col in T.Parallel(length):
                output[row, col] = source[row, start + col]

    return extract.with_attr("global_symbol", name)


def make_prefix_rows(batch, rows, prefix_rows, width, *, name):
    """Take the leading query positions separately for each batch item."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def take(
        source: T.Tensor((batch, rows, width), "float32"),
        output: T.Tensor((batch, prefix_rows, width), "float32"),
    ):
        with T.Kernel(batch, prefix_rows, num_workers=4) as (b, row):
            for col in T.Parallel(width):
                output[b, row, col] = source[b, row, col]

    return take.with_attr("global_symbol", name)


def make_temporal_merge(batch, rows, history, width, *, name):
    """Prepend valid cache rows and fill the remainder with current top-ranked rows."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def merge(
        current: T.Tensor((batch, rows, width), "float32"),
        cached: T.Tensor((batch, history, width), "float32"),
        selected: T.Tensor((batch, rows - history), "int32"),
        valid: T.Tensor((batch,), "int8"),
        output: T.Tensor((batch, rows, width), "float32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (b, row):
            for col in T.Parallel(width):
                if valid[b] == 0:
                    output[b, row, col] = current[b, row, col]
                elif row < history:
                    output[b, row, col] = cached[b, row, col]
                else:
                    output[b, row, col] = current[b, selected[b, row - history], col]

    return merge.with_attr("global_symbol", name)


def make_temporal_confidence(batch, rows, history, decay, *, name):
    """Apply the bank's decay to scores carried over from the previous frame."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def confidence(
        current: T.Tensor((batch, rows), "float32"),
        cached: T.Tensor((batch, history), "float32"),
        valid: T.Tensor((batch,), "int8"),
        output: T.Tensor((batch, rows), "float32"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (b, row):
            if row < history and valid[b] != 0:
                output[b, row] = T.max(current[b, row], cached[b, row] * T.float32(decay))
            else:
                output[b, row] = current[b, row]

    return confidence.with_attr("global_symbol", name)


def make_tracking_ids(batch, rows, history, *, name):
    """Carry valid IDs and assign new ones in the reference's flattened batch order."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def track(
        cached: T.Tensor((batch, history), "int64"),
        counter: T.Tensor((1,), "int64"),
        valid: T.Tensor((batch,), "int8"),
        has_history: T.int32,
        ids: T.Tensor((batch, rows), "int64"),
        next_counter: T.Tensor((1,), "int64"),
    ):
        with T.Kernel(1):
            next_id = T.alloc_local((1,), "int64")
            next_id[0] = T.if_then_else(has_history != 0, counter[0], T.int64(0))
            for b, row in T.grid(batch, rows):
                if row < history and valid[b] != 0:
                    ids[b, row] = cached[b, row]
                else:
                    ids[b, row] = next_id[0]
                    next_id[0] = next_id[0] + 1
            next_counter[0] = next_id[0]

    return track.with_attr("global_symbol", name)


def make_history_queue(batch, queries, width, length, threshold, *, name):
    """Match tracked IDs, roll features and warp the queue's encoded boxes."""
    from tilelang.hexagon import language as T

    total = queries + 1
    box_coordinate = _box_projection()

    @T.prim_func
    def match(
        ids: T.Tensor((batch, queries), "int64"),
        previous_ids: T.Tensor((batch, queries), "int64"),
        confidence: T.Tensor((batch, queries), "float32"),
        previous_period: T.Tensor((batch, total), "int64"),
        valid: T.Tensor((batch,), "int8"),
        has_history: T.int32,
        indices: T.Tensor((batch, total), "int32"),
        period: T.Tensor((batch, total), "int64"),
        padding: T.Tensor((batch, total, length), "int8"),
    ):
        with T.Kernel(batch, total, num_workers=4) as (b, row):
            selected = T.alloc_local((1,), "int32")
            count = T.alloc_local((1,), "int64")
            selected[0] = -1
            count[0] = 1
            if has_history != 0:
                if row < queries:
                    for old in T.serial(queries):
                        if selected[0] < 0 and ids[b, row] == previous_ids[b, old] and confidence[b, old] > T.float32(threshold):
                            selected[0] = old
                    if selected[0] >= 0:
                        count[0] = previous_period[b, selected[0]] + 1
                else:
                    selected[0] = queries
                    if valid[b] != 0:
                        count[0] = T.min(previous_period[b, queries] + 1, T.int64(length))
            indices[b, row] = selected[0]
            period[b, row] = count[0]
            for slot in T.serial(length):
                padding[b, row, slot] = T.Cast("int8", length - slot > count[0])

    @T.prim_func
    def features(
        agents: T.Tensor((batch, queries, width), "float32"),
        ego: T.Tensor((batch, width), "float32"),
        previous: T.Tensor((batch, total, length, width), "float32"),
        indices: T.Tensor((batch, total), "int32"),
        output: T.Tensor((batch, total, length, width), "float32"),
    ):
        with T.Kernel(batch, total, length, num_workers=4) as (b, row, slot):
            for col in T.Parallel(width):
                # Clamp both branch addresses because both sides of a Select
                # may be lowered as loads before the predicate is applied.
                safe_index = T.min(T.max(indices[b, row], 0), total - 1)
                safe_slot = T.min(slot + 1, length - 1)
                history = T.Select(
                    indices[b, row] >= 0,
                    previous[b, safe_index, safe_slot, col],
                    T.float32(0),
                )
                safe_agent_row = T.min(row, queries - 1)
                current = T.Select(
                    row < queries,
                    agents[b, safe_agent_row, col],
                    ego[b, col],
                )
                output[b, row, slot, col] = T.Select(
                    slot == length - 1,
                    current,
                    history,
                )

    @T.prim_func
    def anchors(
        agents: T.Tensor((batch, queries, 11), "float32"),
        ego: T.Tensor((11,), "float32"),
        previous: T.Tensor((batch, total * length, 11), "float32"),
        indices: T.Tensor((batch, total), "int32"),
        transform: T.Tensor((batch, 3, 4), "float32"),
        valid: T.Tensor((batch,), "int8"),
        has_history: T.int32,
        ego_status: T.Tensor((batch, 10), "float32"),
        output: T.Tensor((batch, total, length, 11), "float32"),
    ):
        with T.Kernel(batch, total, length, num_workers=4) as (b, row, slot):
            for col in T.unroll(11):
                # T.if_then_else conditions are hoisted across grid loops by
                # the Hexagon pipeline. A condition that omits `slot` would
                # duplicate this grid axis and be counted as another launch.
                # All Select branches below use clamped/in-range indices, so
                # eager branch evaluation is safe and keeps one T.Kernel.
                safe_agent_row = T.min(row, queries - 1)
                ego_status_value = T.Select(
                    valid[b] != 0,
                    ego_status[b, 6],
                    T.float32(0),
                )
                current = T.Select(
                    row < queries,
                    agents[b, safe_agent_row, col],
                    T.Select(
                        col == 9 and has_history != 0,
                        ego_status_value,
                        ego[col],
                    ),
                )
                safe_index = T.min(T.max(indices[b, row], 0), total - 1)
                history_offset = T.min(slot + 1, length - 1)
                old_row = safe_index * length + history_offset
                history = T.Select(
                    indices[b, row] >= 0,
                    box_coordinate(previous, b, old_row, col, transform, T.float32(0)),
                    T.float32(0),
                )
                output[b, row, slot, col] = T.Select(
                    slot == length - 1,
                    current,
                    history,
                )

    return (match.with_attr("global_symbol", f"{name}_match"),
            features.with_attr("global_symbol", f"{name}_features"),
            anchors.with_attr("global_symbol", f"{name}_anchors"))


def make_ego_average_pool(batch, channels, height, width, pool_h, pool_w, *, name):
    """Average-pool the final ego convolution into one feature row per frame."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def pool(
        source: T.Tensor((batch, channels, height, width), "float16"),
        output: T.Tensor((batch, channels), "float32"),
    ):
        with T.Kernel(batch, channels, num_workers=4) as (b, channel):
            total = T.alloc_local((1,), "float32")
            total[0] = T.float32(0)
            for y, x in T.grid(pool_h, pool_w):
                total[0] = total[0] + T.Cast("float32", source[b, channel, y, x])
            output[b, channel] = total[0] / T.float32(pool_h * pool_w)

    return pool.with_attr("global_symbol", name)


def make_motion_context(batch, agents, selected, width, length, *, ranked, name):
    """Append ego to the full decoder query set or the selected attention keys."""
    from tilelang.hexagon import language as T

    index_count = selected if ranked else 1

    @T.prim_func
    def context(
        feature: T.Tensor((batch, agents, width), "float32"),
        position: T.Tensor((batch, agents, width), "float32"),
        ego: T.Tensor((batch, width), "float32"),
        history_position: T.Tensor((batch, agents + 1, length, width), "float32"),
        indices: T.Tensor((batch, index_count), "int32"),
        output: T.Tensor((batch, selected + 1, width), "float32"),
        output_position: T.Tensor((batch, selected + 1, width), "float32"),
    ):
        with T.Kernel(batch, selected + 1, num_workers=4) as (b, row):
            for col in T.Parallel(width):
                if row < selected:
                    # A full context keeps the detector's original query order.
                    source = indices[b, row] if ranked else row
                    output[b, row, col] = feature[b, source, col]
                    output_position[b, row, col] = position[b, source, col]
                else:
                    output[b, row, col] = ego[b, col]
                    output_position[b, row, col] = history_position[b, agents, length - 1, col]

    return context.with_attr("global_symbol", name)


def make_trajectory_sine(batch, agents, motion_modes, plan_modes, classes, width, *, name):
    """Encode plan endpoints and rotate agent endpoints into LiDAR axes before encoding."""
    from tilelang.hexagon import language as T

    half = width // 2
    pi_twice = 6.283185307179586

    @T.macro
    def embed(x, y, col, wavelengths):
        channel = col % half
        point = T.if_then_else(col < half, y, x)
        angle = point * T.float32(pi_twice) / wavelengths[channel]
        return T.if_then_else(channel % 2 == 0, T.sin(angle), T.cos(angle))

    @T.prim_func
    def motion(
        anchors: T.Tensor((batch, agents, 11), "float32"),
        labels: T.Tensor((batch, agents), "int32"),
        endpoints: T.Tensor((classes, motion_modes, 2), "float32"),
        wavelengths: T.Tensor((half,), "float32"),
        output: T.Tensor((batch, agents, motion_modes, width), "float32"),
    ):
        with T.Kernel(batch, agents, motion_modes, num_workers=4) as (b, row, mode):
            label = labels[b, row]
            yaw = T.atan2(anchors[b, row, 6], anchors[b, row, 7])
            c = T.cos(yaw)
            s = T.sin(yaw)
            x = endpoints[label, mode, 0] * c - endpoints[label, mode, 1] * s
            y = endpoints[label, mode, 0] * s + endpoints[label, mode, 1] * c
            for col in T.Parallel(width):
                output[b, row, mode, col] = embed(x, y, col, wavelengths)

    @T.prim_func
    def plan(
        endpoints: T.Tensor((plan_modes, 2), "float32"),
        wavelengths: T.Tensor((half,), "float32"),
        output: T.Tensor((plan_modes, width), "float32"),
    ):
        with T.Kernel(plan_modes, num_workers=4) as mode:
            for col in T.Parallel(width):
                output[mode, col] = embed(endpoints[mode, 0], endpoints[mode, 1], col, wavelengths)

    return motion.with_attr("global_symbol", f"{name}_motion"), plan.with_attr("global_symbol", f"{name}_plan")


def make_refinement_queries(batch, agents, width, motion_modes, plan_modes, length, *, name):
    """Assemble the motion, plan and ego-status refinement inputs from decoder rows."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def motion(
        feature: T.Tensor((batch, agents + 1, width), "float32"),
        position: T.Tensor((batch, agents + 1, width), "float32"),
        modes: T.Tensor((batch, agents, motion_modes, width), "float32"),
        output: T.Tensor((batch, agents, motion_modes, width), "float32"),
    ):
        with T.Kernel(batch, agents, motion_modes, num_workers=4) as (b, row, mode):
            for col in T.Parallel(width):
                output[b, row, mode, col] = modes[b, row, mode, col] + (feature[b, row, col] + position[b, row, col])

    @T.prim_func
    def plan(
        feature: T.Tensor((batch, agents + 1, width), "float32"),
        position: T.Tensor((batch, agents + 1, width), "float32"),
        modes: T.Tensor((plan_modes, width), "float32"),
        output: T.Tensor((batch, plan_modes, width), "float32"),
        ego: T.Tensor((batch, width), "float32"),
        queue: T.Tensor((batch, agents + 1, length, width), "float32"),
    ):
        with T.Kernel(batch, num_workers=4) as b:
            for col in T.Parallel(width):
                value = feature[b, agents, col]
                ego[b, col] = value + position[b, agents, col]
                # Attention consumed the initial ego feature. Carry the refined one forward.
                queue[b, agents, length - 1, col] = value
            for mode, col in T.Parallel(plan_modes, width):
                output[b, mode, col] = modes[mode, col] + (feature[b, agents, col] + position[b, agents, col])

    return motion.with_attr("global_symbol", f"{name}_motion"), plan.with_attr("global_symbol", f"{name}_plan")


def make_detection_rank_scores(batch, rows, outputs, *, name):
    """Apply centerness after the first classification-only top-k."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def score(
        cls: T.Tensor((batch, outputs), "float32"),
        selected: T.Tensor((batch, outputs), "int32"),
        quality: T.Tensor((batch, rows, 2), "float32"),
        output: T.Tensor((batch, outputs), "float32"),
    ):
        with T.Kernel(batch, outputs, num_workers=4) as (b, row):
            output[b, row] = cls[b, row] * T.sigmoid(quality[b, selected[b, row], 0])

    return score.with_attr("global_symbol", name)


def make_detection_results(batch, rows, outputs, length, *, name):
    """Gather detector outputs and queue history in centerness-adjusted order."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def gather(
        anchors: T.Tensor((batch, rows, 11), "float32"),
        labels: T.Tensor((batch, rows), "int32"),
        ids: T.Tensor((batch, rows), "int64"),
        history: T.Tensor((batch, rows + 1, length, 11), "float32"),
        period: T.Tensor((batch, rows + 1), "int64"),
        selected: T.Tensor((batch, outputs), "int32"),
        order: T.Tensor((batch, outputs), "int32"),
        output_anchors: T.Tensor((batch, outputs, 11), "float32"),
        output_labels: T.Tensor((batch, outputs), "int64"),
        output_ids: T.Tensor((batch, outputs), "int64"),
        output_history: T.Tensor((batch, outputs, length, 11), "float32"),
        output_period: T.Tensor((batch, outputs), "int64"),
    ):
        with T.Kernel(batch, outputs, num_workers=4) as (b, row):
            source = selected[b, order[b, row]]
            output_labels[b, row] = T.Cast("int64", labels[b, source])
            output_ids[b, row] = ids[b, source]
            output_period[b, row] = period[b, source]
            for col in T.Parallel(11):
                output_anchors[b, row, col] = anchors[b, source, col]
            for slot, col in T.Parallel(length, 11):
                output_history[b, row, slot, col] = history[b, source, slot, col]

    return gather.with_attr("global_symbol", name)


def make_motion_results(batch, rows, outputs, modes, steps, *, name):
    """Align motion outputs with detections and integrate offsets in LiDAR XY."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def decode(
        anchors: T.Tensor((batch, rows, 11), "float32"),
        logits: T.Tensor((batch, rows, modes), "float32"),
        offsets: T.Tensor((batch, rows, modes, steps, 2), "float32"),
        selected: T.Tensor((batch, outputs), "int32"),
        order: T.Tensor((batch, outputs), "int32"),
        scores: T.Tensor((batch, outputs, modes), "float32"),
        trajectories: T.Tensor((batch, outputs, modes, steps, 2), "float32"),
    ):
        with T.Kernel(batch, outputs, modes, num_workers=4) as (b, row, mode):
            source = selected[b, order[b, row]]
            x = T.alloc_local((1,), "float32")
            y = T.alloc_local((1,), "float32")
            x[0] = T.float32(0)
            y[0] = T.float32(0)
            scores[b, row, mode] = T.sigmoid(logits[b, source, mode])
            for step in T.serial(steps):
                x[0] = x[0] + offsets[b, source, mode, step, 0]
                y[0] = y[0] + offsets[b, source, mode, step, 1]
                trajectories[b, row, mode, step, 0] = x[0] + anchors[b, source, 0]
                trajectories[b, row, mode, step, 1] = y[0] + anchors[b, source, 1]

    return decode.with_attr("global_symbol", name)


def make_sigmoid_scores(batch, rows, *, name):
    """Convert flattened map logits to independent row/class probabilities."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def sigmoid(logits: T.Tensor((batch, rows), "float32"), output: T.Tensor((batch, rows), "float32")):
        with T.Kernel(batch, T.ceildiv(rows, POINTWISE_BLOCK), num_workers=4) as (b, block):
            for lane in T.Parallel(POINTWISE_BLOCK):
                row = block * POINTWISE_BLOCK + lane
                if row < rows:
                    output[b, row] = T.sigmoid(logits[b, row])

    return sigmoid.with_attr("global_symbol", name)


def make_map_results(batch, rows, classes, points, *, name):
    """Recover polyline and class indices from the flattened map top-k."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def gather(
        anchors: T.Tensor((batch, rows, points, 2), "float32"),
        indices: T.Tensor((batch, rows), "int32"),
        output: T.Tensor((batch, rows, points, 2), "float32"),
        labels: T.Tensor((batch, rows), "int64"),
    ):
        with T.Kernel(batch, rows, num_workers=4) as (b, row):
            selected = indices[b, row]
            labels[b, row] = T.Cast("int64", selected % classes)
            for point, axis in T.Parallel(points, 2):
                output[b, row, point, axis] = anchors[b, selected // classes, point, axis]

    return gather.with_attr("global_symbol", name)


def make_ego_history(batch, agents, length, *, name):
    """Extract the ego row for the planning output schema."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def gather(
        anchors: T.Tensor((batch, agents + 1, length, 11), "float32"),
        period: T.Tensor((batch, agents + 1), "int64"),
        output: T.Tensor((batch, length, 11), "float32"),
        output_period: T.Tensor((batch,), "int64"),
    ):
        with T.Kernel(batch, num_workers=4) as b:
            output_period[b] = period[b, agents]
            for slot, col in T.Parallel(length, 11):
                output[b, slot, col] = anchors[b, agents, slot, col]

    return gather.with_attr("global_symbol", name)


def make_planning_future_boxes(batch, agents, motion_modes, motion_steps, plan_modes, steps, config, *, name):
    """Build the ego modes and each agent's best motion mode for collision scoring."""
    from tilelang.hexagon import language as T

    ego_width, ego_length, ego_height = [extent * config.planning_box_scale for extent in config.planning_ego_box]
    static_distance = config.planning_static_distance
    threshold = config.planning_agent_score_threshold

    @T.macro
    def future_yaw(path, step, initial_yaw):
        # path[0] is the current pose. Output step j uses the yaw at path[j + 1],
        # with a centered difference except at the last point.
        dx = path[steps, 0] - path[0, 0]
        dy = path[steps, 1] - path[0, 1]
        following = T.min(step + 2, steps)
        estimated_yaw = T.atan2(
            path[following, 1] - path[step, 1],
            path[following, 0] - path[step, 0],
        )
        return T.if_then_else(
            T.sqrt(dx * dx + dy * dy) < T.float32(static_distance),
            initial_yaw,
            estimated_yaw,
        )

    @T.prim_func
    def ego(
        trajectories: T.Tensor((batch, 3, plan_modes, steps, 2), "float32"),
        command: T.Tensor((batch,), "int32"),
        output: T.Tensor((batch, plan_modes, steps, 7), "float32"),
    ):
        with T.Kernel(batch, plan_modes, num_workers=4) as (b, mode):
            path = T.alloc_local((steps + 1, 2), "float32")
            path[0, 0] = T.float32(0)
            path[0, 1] = T.float32(0)
            for step, axis in T.grid(steps, 2):
                path[step + 1, axis] = trajectories[b, command[b], mode, step, axis]
            for step in T.serial(steps):
                output[b, mode, step, 0] = path[step + 1, 0]
                output[b, mode, step, 1] = path[step + 1, 1]
                output[b, mode, step, 2] = T.float32(0)
                output[b, mode, step, 3] = T.float32(ego_width)
                output[b, mode, step, 4] = T.float32(ego_length)
                output[b, mode, step, 5] = T.float32(ego_height)
                output[b, mode, step, 6] = future_yaw(path, step, T.float32(1.5707963267948966))

    @T.prim_func
    def agent(
        anchors: T.Tensor((batch, agents, 11), "float32"),
        confidence: T.Tensor((batch, agents), "float32"),
        logits: T.Tensor((batch, agents, motion_modes), "float32"),
        offsets: T.Tensor((batch, agents, motion_modes, motion_steps, 2), "float32"),
        output: T.Tensor((batch, agents, steps, 7), "float32"),
    ):
        with T.Kernel(batch, agents, num_workers=4) as (b, row):
            if confidence[b, row] < T.float32(threshold):
                for step, col in T.grid(steps, 7):
                    output[b, row, step, col] = T.float32(1.0e6)
            else:
                best = T.alloc_local((1,), "int32")
                best[0] = 0
                for mode in T.serial(1, motion_modes):
                    if T.sigmoid(logits[b, row, mode]) > T.sigmoid(logits[b, row, best[0]]):
                        best[0] = mode
                path = T.alloc_local((steps + 1, 2), "float32")
                delta = T.alloc_local((2,), "float32")
                for axis in T.unroll(2):
                    path[0, axis] = anchors[b, row, axis]
                    delta[axis] = T.float32(0)
                for step, axis in T.grid(steps, 2):
                    delta[axis] = delta[axis] + offsets[b, row, best[0], step, axis]
                    path[step + 1, axis] = anchors[b, row, axis] + delta[axis]
                initial_yaw = T.atan2(anchors[b, row, 6], anchors[b, row, 7])
                for step in T.serial(steps):
                    output[b, row, step, 0] = path[step + 1, 0]
                    output[b, row, step, 1] = path[step + 1, 1]
                    output[b, row, step, 2] = T.float32(0)
                    for axis in T.unroll(3):
                        output[b, row, step, axis + 3] = T.exp(anchors[b, row, axis + 3])
                    output[b, row, step, 6] = future_yaw(path, step, initial_yaw)

    return ego.with_attr("global_symbol", f"{name}_ego"), agent.with_attr("global_symbol", f"{name}_agent")


def make_planning_select(batch, agents, modes, steps, *, rescore, name):
    """Rescore the selected command and return its highest-ranked trajectory."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def select(
        logits: T.Tensor((batch, 3, modes), "float32"),
        trajectories: T.Tensor((batch, 3, modes, steps, 2), "float32"),
        command: T.Tensor((batch,), "int32"),
        collisions: T.Tensor((batch, modes, agents), "int32"),
        scores: T.Tensor((batch, 3, modes), "float32"),
        output: T.Tensor((batch, steps, 2), "float32"),
    ):
        with T.Kernel(batch) as b:
            mode_hit = T.alloc_local((modes,), "int32")
            hits = T.alloc_local((1,), "int32")
            best = T.alloc_local((1,), "int32")
            best_logit = T.alloc_local((1,), "float32")
            hits[0] = 0
            best[0] = 0
            best_logit[0] = T.float32(-3.0e38)
            for mode in T.serial(modes):
                mode_hit[mode] = 0
                if rescore:
                    for row in T.serial(agents):
                        mode_hit[mode] = T.max(mode_hit[mode], collisions[b, mode, row])
                hits[0] = hits[0] + mode_hit[mode]
            for cmd, mode in T.grid(3, modes):
                offset = T.if_then_else(cmd == command[b] and hits[0] < modes and mode_hit[mode] != 0,
                                        T.float32(-999), T.float32(0))
                logit = logits[b, cmd, mode] + offset
                scores[b, cmd, mode] = T.sigmoid(logit)
                if cmd == command[b] and (mode == 0 or logit > best_logit[0]):
                    best_logit[0] = logit
                    best[0] = mode
            for step, axis in T.grid(steps, 2):
                output[b, step, axis] = trajectories[b, command[b], best[0], step, axis]

    return select.with_attr("global_symbol", name)


def make_layer_norm(rows, width, epsilon, *, name):
    """Apply affine LayerNorm over the last dimension."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def normalize(
        x: T.Tensor((rows, width), "float32"),
        gamma: T.Tensor((width,), "float32"),
        beta: T.Tensor((width,), "float32"),
        out: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(rows, num_workers=4) as row:
            values = T.alloc_fragment((1, width), "float32")
            squared = T.alloc_fragment((1, width), "float32")
            total = T.alloc_fragment((1,), "float32")
            variance = T.alloc_fragment((1,), "float32")
            for column in T.Parallel(width):
                values[0, column] = x[row, column]
            T.reduce_sum(values, total, dim=1)
            mean = total[0] / T.float32(width)
            for column in T.Parallel(width):
                delta = values[0, column] - mean
                squared[0, column] = delta * delta
            T.reduce_sum(squared, variance, dim=1)
            inverse_std = T.rsqrt(variance[0] / T.float32(width) + T.float32(epsilon))
            for column in T.Parallel(width):
                out[row, column] = (values[0, column] - mean) * inverse_std * gamma[column] + beta[column]

    return normalize.with_attr("global_symbol", name)


def make_feature_add(rows, width, *, name):
    """Add two row-major feature tensors."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def add(
        feed_forward: T.Tensor((rows, width), "float32"),
        identity: T.Tensor((rows, width), "float32"),
        output: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(rows) as row:
            for column in T.Parallel(width):
                output[row, column] = feed_forward[row, column] + identity[row, column]

    return add.with_attr("global_symbol", name)


def make_feature_concat(rows, width, *, name):
    """Concatenate two row-major feature tensors along their last dimension."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def concatenate(
        projected: T.Tensor((rows, width), "float32"),
        identity: T.Tensor((rows, width), "float32"),
        output: T.Tensor((rows, 2 * width), "float32"),
    ):
        with T.Kernel(rows) as row:
            for column in T.Parallel(width):
                output[row, column] = projected[row, column]
                output[row, width + column] = identity[row, column]

    return concatenate.with_attr("global_symbol", name)


def make_attention_input(rows, dims, *, box, name):
    """Combine box features and positions, or add positions for map queries."""
    from tilelang.hexagon import language as T

    output_dims = dims * 2 if box else dims

    @T.prim_func
    def combine(
        feature: T.Tensor((rows, dims), "float32"),
        position: T.Tensor((rows, dims), "float32"),
        output: T.Tensor((rows, output_dims), "float32"),
    ):
        with T.Kernel(rows) as row:
            for column in T.Parallel(dims):
                if box:
                    output[row, column] = feature[row, column]
                    output[row, dims + column] = position[row, column]
                else:
                    output[row, column] = feature[row, column] + position[row, column]

    return combine.with_attr("global_symbol", name)


def make_attention_scores(batch, queries, keys, dims, heads, *, name):
    """Compute tiled QK-transpose scores on HMX for all attention heads."""
    from tilelang.hexagon import language as T

    head_dims = dims // heads
    block_k = CONV_BLOCK_K
    scale = 1.0 / head_dims**0.5

    @T.prim_func
    def scores(
        query: T.Tensor((batch, queries, dims), "float32"),
        key: T.Tensor((batch, keys, dims), "float32"),
        output: T.Tensor((batch, heads, queries, keys), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(queries, CONV_BLOCK_M),
            T.ceildiv(keys, CONV_BLOCK_N),
            batch * heads,
            num_workers=4,
        ) as (query_block, key_block, head_batch):
            query_tile = T.alloc_shared((CONV_BLOCK_M, block_k), "float16")
            key_tile = T.alloc_shared((CONV_BLOCK_N, block_k), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")
            batch_index = head_batch // heads
            head = head_batch % heads
            for row, column in T.Parallel(CONV_BLOCK_M, block_k):
                query_index = query_block * CONV_BLOCK_M + row
                value = query[
                    batch_index,
                    T.min(query_index, queries - 1),
                    head * head_dims + T.min(column, head_dims - 1),
                ]
                query_tile[row, column] = T.if_then_else(
                    query_index < queries and column < head_dims,
                    T.Cast("float16", value),
                    T.float16(0),
                )
            for row, column in T.Parallel(CONV_BLOCK_N, block_k):
                key_index = key_block * CONV_BLOCK_N + row
                value = key[
                    batch_index,
                    T.min(key_index, keys - 1),
                    head * head_dims + T.min(column, head_dims - 1),
                ]
                key_tile[row, column] = T.if_then_else(
                    key_index < keys and column < head_dims,
                    T.Cast("float16", value),
                    T.float16(0),
                )
            T.gemm(query_tile, key_tile, accum, transpose_B=True, clear_accum=True)
            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                query_index = query_block * CONV_BLOCK_M + row
                key_index = key_block * CONV_BLOCK_N + column
                if query_index < queries and key_index < keys:
                    output[batch_index, head, query_index, key_index] = accum[row, column] * T.float32(scale)

    return scores.with_attr("global_symbol", name)


def make_attention_softmax(batch, queries, keys, heads, *, name):
    """Normalize each attention row and store fp16 probabilities for HMX."""
    from tilelang.hexagon import language as T

    padded_keys = (keys + 31) // 32 * 32

    @T.prim_func
    def softmax(
        scores: T.Tensor((batch, heads, queries, keys), "float32"),
        padding: T.Tensor((batch, keys), "int8"),
        probabilities: T.Tensor((batch, heads, queries, keys), "float16"),
    ):
        with T.Kernel(batch * heads * queries, num_workers=4) as row:
            batch_head = row // queries
            query = row % queries
            batch_index = batch_head // heads
            head = batch_head % heads
            values = T.alloc_fragment((1, padded_keys), "float32")
            maximum = T.alloc_fragment((1,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for key in T.Parallel(padded_keys):
                values[0, key] = T.if_then_else(
                    key < keys and padding[batch_index, T.min(key, keys - 1)] == 0,
                    scores[batch_index, head, query, T.min(key, keys - 1)],
                    T.float32(-3.0e38),
                )
            T.reduce_max(values, maximum, dim=1)
            for key in T.Parallel(padded_keys):
                values[0, key] = T.if_then_else(
                    key < keys and padding[batch_index, T.min(key, keys - 1)] == 0,
                    T.exp(values[0, key] - maximum[0]),
                    T.float32(0),
                )
            T.reduce_sum(values, total, dim=1)
            inverse_total = T.float32(1) / total[0]
            for key in T.Parallel(keys):
                probabilities[batch_index, head, query, key] = T.Cast(
                    "float16", values[0, key] * inverse_total,
                )

    return softmax.with_attr("global_symbol", name)


def make_attention_context(batch, queries, keys, dims, heads, *, name):
    """Multiply fp16 attention probabilities by the projected values on HMX."""
    from tilelang.hexagon import language as T

    head_dims = dims // heads
    reduction = (keys + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K

    @T.prim_func
    def context(
        probabilities: T.Tensor((batch, heads, queries, keys), "float16"),
        value: T.Tensor((batch, keys, dims), "float32"),
        output: T.Tensor((batch, queries, dims), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(queries, CONV_BLOCK_M),
            T.ceildiv(head_dims, CONV_BLOCK_N),
            batch * heads,
            num_workers=4,
        ) as (query_block, channel_block, head_batch):
            probability_tile = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_K), "float16")
            value_tile = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")
            batch_index = head_batch // heads
            head = head_batch % heads
            for reduction_block in T.serial(reduction // CONV_BLOCK_K):
                for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_K):
                    query_index = query_block * CONV_BLOCK_M + row
                    key_index = reduction_block * CONV_BLOCK_K + column
                    probability = probabilities[
                        batch_index,
                        head,
                        T.min(query_index, queries - 1),
                        T.min(key_index, keys - 1),
                    ]
                    probability_tile[row, column] = T.if_then_else(
                        query_index < queries and key_index < keys,
                        probability,
                        T.float16(0),
                    )
                for row, column in T.Parallel(CONV_BLOCK_N, CONV_BLOCK_K):
                    channel = channel_block * CONV_BLOCK_N + row
                    key_index = reduction_block * CONV_BLOCK_K + column
                    value_element = value[
                        batch_index,
                        T.min(key_index, keys - 1),
                        head * head_dims + T.min(channel, head_dims - 1),
                    ]
                    value_tile[row, column] = T.if_then_else(
                        key_index < keys and channel < head_dims,
                        T.Cast("float16", value_element),
                        T.float16(0),
                    )
                T.gemm(
                    probability_tile,
                    value_tile,
                    accum,
                    transpose_B=True,
                    clear_accum=(reduction_block == 0),
                )
            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                query_index = query_block * CONV_BLOCK_M + row
                channel = channel_block * CONV_BLOCK_N + column
                if query_index < queries and channel < head_dims:
                    output[
                        batch_index,
                        query_index,
                        head * head_dims + channel,
                    ] = accum[row, column]

    return context.with_attr("global_symbol", name)


def make_attention_flash(batch, queries, keys, dims, heads, *, name):
    """Compute masked attention with one online-softmax HMX kernel."""
    from tilelang.hexagon import language as T
    from tilelang.hexagon.intrinsics.crouton import make_hmx_output_layout

    if heads < 1 or dims % heads or not 1 <= dims // heads <= CONV_BLOCK_N:
        raise ValueError(f"SparseDrive attention requires 1 to {CONV_BLOCK_N} channels per head")
    head_dims = dims // heads
    block_keys = CONV_BLOCK_K
    scale = 1.0 / head_dims**0.5

    @T.prim_func
    def flash_attention(
        query: T.Tensor((batch, queries, dims), "float32"),
        key: T.Tensor((batch, keys, dims), "float32"),
        value: T.Tensor((batch, keys, dims), "float32"),
        padding: T.Tensor((batch, keys), "int8"),
        output: T.Tensor((batch, queries, dims), "float32"),
    ):
        with T.Kernel(
            T.ceildiv(queries, CONV_BLOCK_M),
            batch * heads,
            num_workers=4,
        ) as (query_block, head_batch):
            query_tile = T.alloc_shared((CONV_BLOCK_M, block_keys), "float16")
            key_tile = T.alloc_shared((block_keys, block_keys), "float16")
            value_tile = T.alloc_shared((CONV_BLOCK_N, block_keys), "float16")
            scores = T.alloc_shared((CONV_BLOCK_M, block_keys), "float16")
            value_accumulator = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_N), "float16")
            value_update = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_N), "float16")
            running_max = T.alloc_shared((CONV_BLOCK_M,), "float32")
            running_sum = T.alloc_shared((CONV_BLOCK_M,), "float32")
            block_max = T.alloc_shared((CONV_BLOCK_M,), "float32")
            block_sum = T.alloc_shared((CONV_BLOCK_M,), "float32")
            rescale = T.alloc_shared((CONV_BLOCK_M,), "float32")
            batch_index = head_batch // heads
            head = head_batch % heads
            T.annotate_layout({
                value_accumulator: make_hmx_output_layout(value_accumulator),
            })

            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                value_accumulator[row, column] = T.float16(0)
            for row in T.Parallel(CONV_BLOCK_M):
                running_max[row] = T.float32(-3.0e38)
                running_sum[row] = T.float32(0)

            for column, channel in T.Parallel(CONV_BLOCK_M, block_keys):
                query_index = query_block * CONV_BLOCK_M + column
                feature = query[
                    batch_index,
                    T.min(query_index, queries - 1),
                    head * head_dims + T.min(channel, head_dims - 1),
                ]
                query_tile[column, channel] = T.if_then_else(
                    query_index < queries and channel < head_dims,
                    T.Cast("float16", feature),
                    T.float16(0),
                )

            for key_block in T.serial(T.ceildiv(keys, block_keys)):
                for row, channel in T.Parallel(block_keys, block_keys):
                    key_index = key_block * block_keys + row
                    feature = key[
                        batch_index,
                        T.min(key_index, keys - 1),
                        head * head_dims + T.min(channel, head_dims - 1),
                    ]
                    key_tile[row, channel] = T.if_then_else(
                        key_index < keys and channel < head_dims,
                        T.Cast("float16", feature),
                        T.float16(0),
                    )

                T.gemm(query_tile, key_tile, scores, transpose_B=True, clear_accum=True)
                for row, column in T.Parallel(CONV_BLOCK_M, block_keys):
                    query_index = query_block * CONV_BLOCK_M + row
                    key_index = key_block * block_keys + column
                    is_valid = (
                        query_index < queries
                        and key_index < keys
                        and padding[batch_index, T.min(key_index, keys - 1)] == 0
                    )
                    score = T.Cast("float32", scores[row, column]) * T.float32(scale)
                    scores[row, column] = T.if_then_else(
                        is_valid,
                        T.Cast("float16", score),
                        T.float16(-65504.0),
                    )

                T.reduce_max(scores, block_max, dim=1)
                for row in T.Parallel(CONV_BLOCK_M):
                    block_max[row] = T.max(running_max[row], block_max[row])
                    rescale[row] = T.exp(running_max[row] - block_max[row])

                for row, column in T.Parallel(CONV_BLOCK_M, block_keys):
                    query_index = query_block * CONV_BLOCK_M + row
                    key_index = key_block * block_keys + column
                    is_valid = (
                        query_index < queries
                        and key_index < keys
                        and padding[batch_index, T.min(key_index, keys - 1)] == 0
                    )
                    scores[row, column] = T.if_then_else(
                        is_valid,
                        T.Cast(
                            "float16",
                            T.exp(T.Cast("float32", scores[row, column]) - block_max[row]),
                        ),
                        T.float16(0),
                    )
                T.reduce_sum(scores, block_sum, dim=1)
                for row in T.Parallel(CONV_BLOCK_M):
                    running_sum[row] = running_sum[row] * rescale[row] + block_sum[row]
                    running_max[row] = block_max[row]
                for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                    value_accumulator[row, column] = T.Cast(
                        "float16",
                        T.Cast("float32", value_accumulator[row, column]) * rescale[row],
                    )

                for channel, column in T.Parallel(CONV_BLOCK_N, block_keys):
                    key_index = key_block * block_keys + column
                    feature = value[
                        batch_index,
                        T.min(key_index, keys - 1),
                        head * head_dims + T.min(channel, head_dims - 1),
                    ]
                    value_tile[channel, column] = T.if_then_else(
                        key_index < keys and channel < head_dims,
                        T.Cast("float16", feature),
                        T.float16(0),
                    )
                T.gemm(
                    scores,
                    value_tile,
                    value_update,
                    transpose_B=True,
                    clear_accum=True,
                )
                for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                    value_accumulator[row, column] = T.Cast(
                        "float16",
                        T.Cast("float32", value_accumulator[row, column])
                        + T.Cast("float32", value_update[row, column]),
                    )

            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                query_index = query_block * CONV_BLOCK_M + row
                channel = head * head_dims + column
                denominator = T.max(running_sum[row], T.float32(1.0e-30))
                result = T.Cast("float32", value_accumulator[row, column]) / denominator
                if query_index < queries and column < head_dims:
                    output[batch_index, query_index, channel] = result

    return flash_attention.with_attr("global_symbol", name)


def make_sparse_refinement_decode(batch, queries, width, velocity_start, *, name):
    """Scale regression deltas, convert velocity deltas and update anchors."""
    from tilelang.hexagon import language as T

    rows = batch * queries

    @T.prim_func
    def decode(
        regression: T.Tensor((rows, width), "float32"),
        anchor: T.Tensor((rows, width), "float32"),
        time_interval: T.Tensor((batch,), "float32"),
        regression_scale: T.Tensor((width,), "float32"),
        anchor_out: T.Tensor((rows, width), "float32"),
    ):
        with T.Kernel(rows) as row:
            batch_index = row // queries
            for column in T.Parallel(width):
                delta = regression[row, column] * regression_scale[column]
                if velocity_start < width and column >= velocity_start:
                    anchor_out[row, column] = anchor[row, column] + delta / time_interval[batch_index]
                else:
                    anchor_out[row, column] = anchor[row, column] + delta

    return decode.with_attr("global_symbol", name)


def make_planning_collision(batch, anchors, plan_modes, steps, box_offset, *, name):
    """Check bidirectional corner overlap and reduce collisions over future steps."""
    from tilelang.hexagon import language as T

    @T.macro
    def corner_inside(center_x, center_y, width, length, cosine, sine, sign_x, sign_y, ref_width, ref_length):
        x = center_x + width * T.float32(sign_x) * cosine - length * T.float32(sign_y) * sine
        y = center_y + width * T.float32(sign_x) * sine + length * T.float32(sign_y) * cosine
        return T.abs(x) <= ref_width and T.abs(y) <= ref_length

    @T.macro
    def any_corner_inside(center_x, center_y, width, length, cosine, sine, ref_width, ref_length):
        # Expand the macros before combining their predicates.
        lower_left = corner_inside(
            center_x, center_y, width, length, cosine, sine, -0.5, -0.5, ref_width, ref_length,
        )
        upper_left = corner_inside(
            center_x, center_y, width, length, cosine, sine, -0.5, 0.5, ref_width, ref_length,
        )
        upper_right = corner_inside(
            center_x, center_y, width, length, cosine, sine, 0.5, 0.5, ref_width, ref_length,
        )
        lower_right = corner_inside(
            center_x, center_y, width, length, cosine, sine, 0.5, -0.5, ref_width, ref_length,
        )
        return lower_left or upper_left or upper_right or lower_right

    # The reference gathers one motion mode per agent, then flattens
    # [batch, agent, plan_mode, step, 7] down to individual box rows. It adds
    # offsets elementwise to rows 0 and 1 using the original values of row 6.
    # Derive those indices without expanding the shared ego boxes per agent.
    reference_row = 6
    ref_batch = reference_row // (anchors * plan_modes * steps)
    ref_mode = reference_row // steps % plan_modes
    ref_step = reference_row % steps
    apply_offset = ref_batch < batch and box_offset != 0

    @T.macro
    def ego_value(boxes, b, mode, step, index, column):
        value = boxes[b, mode, step, column]
        if apply_offset:
            reference = boxes[ref_batch, ref_mode, ref_step, column]
            return_value = T.if_then_else(index == 0, value + T.float32(box_offset) * T.cos(reference),
                T.if_then_else(index == 1, value + T.float32(box_offset) * T.sin(reference), value))
        else:
            return_value = value
        return return_value

    @T.prim_func
    def collision(
        ego_boxes: T.Tensor((batch, plan_modes, steps, 7), "float32"),
        agent_boxes: T.Tensor((batch, anchors, steps, 7), "float32"),
        output: T.Tensor((batch, plan_modes, anchors), "int32"),
    ):
        with T.Kernel(batch, plan_modes, anchors, num_workers=4) as (b, mode, agent):
            hit = T.alloc_local((1,), "int32")
            hit[0] = 0
            for step in T.serial(steps):
                if hit[0] == 0:
                    index = ((b * anchors + agent) * plan_modes + mode) * steps + step
                    ego_x = ego_value(ego_boxes, b, mode, step, index, 0)
                    ego_y = ego_value(ego_boxes, b, mode, step, index, 1)
                    ego_w = ego_value(ego_boxes, b, mode, step, index, 3)
                    ego_l = ego_value(ego_boxes, b, mode, step, index, 4)
                    ego_yaw = ego_value(ego_boxes, b, mode, step, index, 6)
                    agent_x = agent_boxes[b, agent, step, 0]
                    agent_y = agent_boxes[b, agent, step, 1]
                    agent_w = agent_boxes[b, agent, step, 3]
                    agent_l = agent_boxes[b, agent, step, 4]
                    agent_yaw = agent_boxes[b, agent, step, 6]

                    delta_x = agent_x - ego_x
                    delta_y = agent_y - ego_y
                    ego_cos = T.cos(ego_yaw)
                    ego_sin = T.sin(ego_yaw)
                    agent_cos = T.cos(agent_yaw)
                    agent_sin = T.sin(agent_yaw)
                    agent_yaw_delta = agent_yaw - ego_yaw
                    agent_relative_cos = T.cos(agent_yaw_delta)
                    agent_relative_sin = T.sin(agent_yaw_delta)
                    agent_center_x = delta_x * ego_cos + delta_y * ego_sin
                    agent_center_y = -delta_x * ego_sin + delta_y * ego_cos
                    ego_yaw_delta = ego_yaw - agent_yaw
                    ego_relative_cos = T.cos(ego_yaw_delta)
                    ego_relative_sin = T.sin(ego_yaw_delta)
                    ego_center_x = -delta_x * agent_cos - delta_y * agent_sin
                    ego_center_y = delta_x * agent_sin - delta_y * agent_cos
                    agent_inside_ego = any_corner_inside(
                        agent_center_x, agent_center_y, agent_w, agent_l,
                        agent_relative_cos, agent_relative_sin, ego_w * 0.5, ego_l * 0.5,
                    )
                    ego_inside_agent = any_corner_inside(
                        ego_center_x, ego_center_y, ego_w, ego_l,
                        ego_relative_cos, ego_relative_sin, agent_w * 0.5, agent_l * 0.5,
                    )
                    hit[0] = T.Cast("int32", agent_inside_ego or ego_inside_agent)
            output[b, mode, agent] = hit[0]

    return collision.with_attr("global_symbol", name)


def make_deformable_linear(rows, width, outputs, *, relu=False, name):
    """Project FP32 activations with packed FP16 weights and an FP32 epilogue."""
    from tilelang.hexagon import language as T

    reduction = (width + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    columns = (outputs + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N

    @T.prim_func
    def linear(
        x: T.Tensor((rows, width), "float32"),
        weight: T.Tensor((columns, reduction), "float16"),
        bias: T.Tensor((columns,), "float32"),
        out: T.Tensor((rows, outputs), "float32"),
    ):
        with T.Kernel(columns // CONV_BLOCK_N, T.ceildiv(rows, CONV_BLOCK_M)) as (bn, bm):
            a = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_K), "float16")
            b = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            acc = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")
            for k in T.serial(reduction // CONV_BLOCK_K):
                for i, j in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_K):
                    row = bm * CONV_BLOCK_M + i
                    col = k * CONV_BLOCK_K + j
                    value = x[T.min(row, rows - 1), T.min(col, width - 1)]
                    a[i, j] = T.if_then_else(row < rows and col < width, T.Cast("float16", value), T.float16(0))
                T.copy(weight[bn * CONV_BLOCK_N, k * CONV_BLOCK_K], b)
                T.gemm(a, b, acc, transpose_B=True, clear_accum=(k == 0))
            for i, j in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                row = bm * CONV_BLOCK_M + i
                col = bn * CONV_BLOCK_N + j
                value = acc[i, j] + bias[col]
                if row < rows and col < outputs:
                    out[row, col] = T.max(value, T.float32(0)) if relu else value

    return linear.with_attr("global_symbol", name)


def make_layer_norm_linear(rows, width, outputs, epsilon, *, relu=False, name):
    """Normalize each row once and run its following HMX projection."""
    from tilelang.hexagon import language as T

    reduction = (width + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    columns = (outputs + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N

    @T.prim_func
    def norm_linear(
        x: T.Tensor((rows, width), T.float32),
        gamma: T.Tensor((width,), T.float32),
        beta: T.Tensor((width,), T.float32),
        weight: T.Tensor((columns, reduction), T.float16),
        bias: T.Tensor((columns,), T.float32),
        out: T.Tensor((rows, outputs), T.float32),
    ):
        with T.Kernel(T.ceildiv(rows, CONV_BLOCK_M)) as block_m:
            T.annotate_restrict_buffers(x, out)
            values = T.alloc_fragment((CONV_BLOCK_M, width), "float32")
            squared = T.alloc_fragment((CONV_BLOCK_M, width), "float32")
            mean = T.alloc_fragment((CONV_BLOCK_M,), "float32")
            inverse_std = T.alloc_fragment((CONV_BLOCK_M,), "float32")
            normalized = T.alloc_shared((CONV_BLOCK_M, reduction), "float16")
            weight_tile = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")

            for i, j in T.Parallel(CONV_BLOCK_M, width):
                row = T.meta_var(block_m * CONV_BLOCK_M + i)
                values[i, j] = T.if_then_else(row < rows, x[T.min(row, rows - 1), j], T.float32(0))
            T.reduce_sum(values, mean, dim=1)
            for i in T.Parallel(CONV_BLOCK_M):
                mean[i] = mean[i] / T.float32(width)
            for i, j in T.Parallel(CONV_BLOCK_M, width):
                delta = T.meta_var(values[i, j] - mean[i])
                squared[i, j] = delta * delta
            T.reduce_sum(squared, inverse_std, dim=1)
            for i in T.Parallel(CONV_BLOCK_M):
                inverse_std[i] = T.rsqrt(inverse_std[i] / T.float32(width) + T.float32(epsilon))
            for i, j in T.Parallel(CONV_BLOCK_M, reduction):
                row = T.meta_var(block_m * CONV_BLOCK_M + i)
                col = T.meta_var(T.min(j, width - 1))
                value = T.meta_var((values[i, col] - mean[i]) * inverse_std[i] * gamma[col] + beta[col])
                normalized[i, j] = T.if_then_else(
                    row < rows and j < width, T.Cast("float16", value), T.float16(0),
                )

            for block_n in T.serial(columns // CONV_BLOCK_N):
                for block_k in T.serial(reduction // CONV_BLOCK_K):
                    T.copy(weight[block_n * CONV_BLOCK_N, block_k * CONV_BLOCK_K], weight_tile)
                    T.gemm(
                        normalized[:, block_k * CONV_BLOCK_K : (block_k + 1) * CONV_BLOCK_K],
                        weight_tile,
                        accum,
                        transpose_B=True,
                        clear_accum=(block_k == 0),
                    )
                for i, j in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                    row = T.meta_var(block_m * CONV_BLOCK_M + i)
                    col = T.meta_var(block_n * CONV_BLOCK_N + j)
                    value = T.meta_var(accum[i, j] + bias[col])
                    if row < rows and col < outputs:
                        out[row, col] = T.max(value, T.float32(0)) if relu else value

    return norm_linear.with_attr("global_symbol", name)


def make_asymmetric_ffn(rows, input_dims, hidden_dims, embed_dims, epsilon, *, name):
    """Fuse LayerNorm, the two FFN linears, and the projected residual."""
    from tilelang.hexagon import language as T

    input_reduction = (input_dims + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    hidden_reduction = (hidden_dims + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    hidden_columns = (hidden_dims + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N
    output_columns = (embed_dims + CONV_BLOCK_N - 1) // CONV_BLOCK_N * CONV_BLOCK_N

    @T.macro
    def project(source, weight, weight_tile, accum, block_n, reduction):
        for block_k in T.serial(reduction // CONV_BLOCK_K):
            T.copy(weight[block_n * CONV_BLOCK_N, block_k * CONV_BLOCK_K], weight_tile)
            T.gemm(
                source[:, block_k * CONV_BLOCK_K : (block_k + 1) * CONV_BLOCK_K],
                weight_tile,
                accum,
                transpose_B=True,
                clear_accum=(block_k == 0),
            )

    @T.prim_func
    def ffn(
        x: T.Tensor((rows, input_dims), "float32"),
        norm_gamma: T.Tensor((input_dims,), "float32"),
        norm_beta: T.Tensor((input_dims,), "float32"),
        hidden_weight: T.Tensor((hidden_columns, input_reduction), "float16"),
        hidden_bias: T.Tensor((hidden_columns,), "float32"),
        output_weight: T.Tensor((output_columns, hidden_reduction), "float16"),
        output_bias: T.Tensor((output_columns,), "float32"),
        identity_weight: T.Tensor((output_columns, input_reduction), "float16"),
        identity_bias: T.Tensor((output_columns,), "float32"),
        out: T.Tensor((rows, embed_dims), "float32"),
    ):
        with T.Kernel(T.ceildiv(rows, CONV_BLOCK_M)) as block_m:
            # Equal-width FFNs can reuse their resident output as the next input.
            T.annotate_restrict_buffers(x, out)
            values = T.alloc_fragment((CONV_BLOCK_M, input_dims), "float32")
            squared = T.alloc_fragment((CONV_BLOCK_M, input_dims), "float32")
            mean = T.alloc_fragment((CONV_BLOCK_M,), "float32")
            inv_std = T.alloc_fragment((CONV_BLOCK_M,), "float32")
            normalized = T.alloc_shared((CONV_BLOCK_M, input_reduction), "float16")
            hidden = T.alloc_shared((CONV_BLOCK_M, hidden_reduction), "float16")
            weight_tile = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")
            identity_accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")

            # Hexagon may duplicate vector loop bodies when broadcasting row statistics.
            # Keep the temporary expressions inline so the copies do not redefine TIR vars.
            for i, j in T.Parallel(CONV_BLOCK_M, input_dims):
                row = T.meta_var(block_m * CONV_BLOCK_M + i)
                values[i, j] = T.if_then_else(row < rows, x[T.min(row, rows - 1), j], T.float32(0))
            T.reduce_sum(values, mean, dim=1)
            for i in T.Parallel(CONV_BLOCK_M):
                mean[i] = mean[i] / T.float32(input_dims)
            for i, j in T.Parallel(CONV_BLOCK_M, input_dims):
                delta = T.meta_var(values[i, j] - mean[i])
                squared[i, j] = delta * delta
            T.reduce_sum(squared, inv_std, dim=1)
            for i in T.Parallel(CONV_BLOCK_M):
                inv_std[i] = T.rsqrt(inv_std[i] / T.float32(input_dims) + T.float32(epsilon))
            for i, j in T.Parallel(CONV_BLOCK_M, input_reduction):
                row = T.meta_var(block_m * CONV_BLOCK_M + i)
                col = T.meta_var(T.min(j, input_dims - 1))
                value = T.meta_var((values[i, col] - mean[i]) * inv_std[i] * norm_gamma[col] + norm_beta[col])
                normalized[i, j] = T.if_then_else(row < rows and j < input_dims, T.Cast("float16", value), T.float16(0))

            for block_n in T.serial(hidden_columns // CONV_BLOCK_N):
                project(normalized, hidden_weight, weight_tile, accum, block_n, input_reduction)
                for i, j in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                    row = T.meta_var(block_m * CONV_BLOCK_M + i)
                    col = T.meta_var(block_n * CONV_BLOCK_N + j)
                    value = T.meta_var(T.max(accum[i, j] + hidden_bias[col], T.float32(0)))
                    hidden[i, col] = T.if_then_else(row < rows and col < hidden_dims, T.Cast("float16", value), T.float16(0))
            # The down projection consumes 128 hidden channels per GEMM.
            if hidden_columns < hidden_reduction:
                T.clear(hidden[:, hidden_columns:hidden_reduction])

            for block_n in T.serial(output_columns // CONV_BLOCK_N):
                project(hidden, output_weight, weight_tile, accum, block_n, hidden_reduction)
                project(normalized, identity_weight, weight_tile, identity_accum, block_n, input_reduction)
                for i, j in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                    row = T.meta_var(block_m * CONV_BLOCK_M + i)
                    col = T.meta_var(block_n * CONV_BLOCK_N + j)
                    if row < rows and col < embed_dims:
                        feed_forward = T.meta_var(accum[i, j] + output_bias[col])
                        identity = T.meta_var(identity_accum[i, j] + identity_bias[col])
                        out[row, col] = feed_forward + identity

    return ffn.with_attr("global_symbol", name)


def make_deformable_camera_ops(batch, cameras, queries, dims, epsilon, *, name):
    """Extract the camera coefficients, normalize embeddings and broadcast queries."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def extract(
        projection: T.Tensor((batch * cameras, 16), "float32"),
        coefficients: T.Tensor((batch * cameras, 12), "float32"),
    ):
        with T.Kernel(batch * cameras) as camera:
            for i in T.Parallel(12):
                coefficients[camera, i] = projection[camera, i]

    @T.prim_func
    def normalize(
        x: T.Tensor((batch * cameras, dims), "float32"),
        gamma: T.Tensor((dims,), "float32"),
        beta: T.Tensor((dims,), "float32"),
        out: T.Tensor((batch * cameras, dims), "float32"),
    ):
        with T.Kernel(batch * cameras) as camera:
            values = T.alloc_fragment((1, dims), "float32")
            squared = T.alloc_fragment((1, dims), "float32")
            total = T.alloc_fragment((1,), "float32")
            variance = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(dims):
                values[0, i] = x[camera, i]
            T.reduce_sum(values, total, dim=1)
            mean = total[0] / T.float32(dims)
            for i in T.Parallel(dims):
                delta = values[0, i] - mean
                squared[0, i] = delta * delta
            T.reduce_sum(squared, variance, dim=1)
            inv_std = T.rsqrt(variance[0] / T.float32(dims) + T.float32(epsilon))
            for i in T.Parallel(dims):
                out[camera, i] = (values[0, i] - mean) * inv_std * gamma[i] + beta[i]

    @T.prim_func
    def broadcast(
        x: T.Tensor((batch * queries, dims), "float32"),
        position: T.Tensor((batch * queries, dims), "float32"),
        camera: T.Tensor((batch * cameras, dims), "float32"),
        out: T.Tensor((batch * queries * cameras, dims), "float32"),
    ):
        with T.Kernel(batch * queries * cameras) as row:
            query = row // cameras
            cam = query // queries * cameras + row % cameras
            for i in T.Parallel(dims):
                out[row, i] = x[query, i] + position[query, i] + camera[cam, i]

    return tuple(
        function.with_attr("global_symbol", f"{name}_{suffix}")
        for function, suffix in ((extract, "extract"), (normalize, "normalize"), (broadcast, "broadcast"))
    )


def make_deformable_grid(
    batch, cameras, queries, points, anchor_dims, learned, *, box, fixed_points=0, repeats=1, heights=1, name,
):
    """Generate box or polyline keypoints and project them into the image grid."""
    from tilelang.hexagon import language as T

    prior_shape = (fixed_points, 3) if box else (heights,)
    has_offsets = learned > 0

    @T.macro
    def box_scale(prior, offsets, row, point, axis):
        fixed = T.min(point, fixed_points - 1)
        offset = T.max(point - fixed_points, 0) * 3 + axis
        return (
            T.if_then_else(
                point < fixed_points,
                prior[fixed, axis],
                T.sigmoid(offsets[row, offset]) - T.float32(0.5),
            )
            if has_offsets else prior[point, axis]
        )

    @T.macro
    def project_point(projection, image_wh, grid, sample, camera, query, point, x, y, z):
        cam = sample * cameras + camera
        px = projection[cam, 0, 0] * x + projection[cam, 0, 1] * y + projection[cam, 0, 2] * z + projection[cam, 0, 3]
        py = projection[cam, 1, 0] * x + projection[cam, 1, 1] * y + projection[cam, 1, 2] * z + projection[cam, 1, 3]
        depth = projection[cam, 2, 0] * x + projection[cam, 2, 1] * y + projection[cam, 2, 2] * z + projection[cam, 2, 3]
        safe_depth = T.max(depth, T.float32(1e-5))
        u = px / safe_depth / image_wh[cam, 0]
        v = py / safe_depth / image_wh[cam, 1]
        valid = u > 0 and u < 1 and v > 0 and v < 1
        grid[sample, camera, query, point, 0] = T.if_then_else(valid, u * T.float32(2) - T.float32(1), T.float32(-3))
        grid[sample, camera, query, point, 1] = T.if_then_else(valid, v * T.float32(2) - T.float32(1), T.float32(-3))

    @T.prim_func
    def project(
        anchor: T.Tensor((batch * queries, anchor_dims), "float32"),
        offsets: T.Tensor((batch * queries, max(1, learned)), "float32"),
        prior: T.Tensor(prior_shape, "float32"),
        projection: T.Tensor((batch * cameras, 4, 4), "float32"),
        image_wh: T.Tensor((batch * cameras, 2), "float32"),
        grid: T.Tensor((batch, cameras, queries, points, 2), "float32"),
    ):
        with T.Kernel(queries, cameras, batch, num_workers=4) as (query, camera, sample):
            row = sample * queries + query
            for point in T.Parallel(points):
                if box:
                    dx = box_scale(prior, offsets, row, point, 0) * T.exp(anchor[row, 3])
                    dy = box_scale(prior, offsets, row, point, 1) * T.exp(anchor[row, 4])
                    dz = box_scale(prior, offsets, row, point, 2) * T.exp(anchor[row, 5])
                    sin_yaw = anchor[row, 6]
                    cos_yaw = anchor[row, 7]
                    x = (cos_yaw * dx - sin_yaw * dy) + anchor[row, 0]
                    y = (sin_yaw * dx + cos_yaw * dy) + anchor[row, 1]
                    z = dz + anchor[row, 2]
                    project_point(projection, image_wh, grid, sample, camera, query, point, x, y, z)
                else:
                    vertex = point // (heights * repeats)
                    x = anchor[row, vertex * 2] + offsets[row, point * 2]
                    y = anchor[row, vertex * 2 + 1] + offsets[row, point * 2 + 1]
                    z = prior[point // repeats % heights]
                    project_point(projection, image_wh, grid, sample, camera, query, point, x, y, z)

    return project.with_attr("global_symbol", name)


def make_deformable_softmax(batch, cameras, queries, points, groups, *, name):
    """Normalize across cameras, levels and points independently for each group."""
    from tilelang.hexagon import language as T

    choices = cameras * 4 * points
    padded = (choices + 31) // 32 * 32

    @T.prim_func
    def softmax(
        logits: T.Tensor((batch * queries, choices, groups), "float32"),
        weights: T.Tensor((batch * queries, choices, groups), "float32"),
    ):
        with T.Kernel(batch * queries, groups, num_workers=4) as (query, group):
            values = T.alloc_fragment((1, padded), "float32")
            peak = T.alloc_fragment((1,), "float32")
            total = T.alloc_fragment((1,), "float32")
            for i in T.Parallel(padded):
                values[0, i] = T.if_then_else(i < choices, logits[query, T.min(i, choices - 1), group], T.float32(-3.0e38))
            T.reduce_max(values, peak, dim=1)
            for i in T.Parallel(padded):
                values[0, i] = T.if_then_else(i < choices, T.exp(values[0, i] - peak[0]), T.float32(0))
            T.reduce_sum(values, total, dim=1)
            inverse_total = T.float32(1) / total[0]
            for i in T.Parallel(choices):
                weights[query, i, group] = values[0, i] * inverse_total

    return softmax.with_attr("global_symbol", name)


def make_deformable_sample_level(
    batch: int,
    num_cameras: int,
    num_queries: int,
    num_points: int,
    num_groups: int,
    group_dims: int,
    height: int,
    width: int,
    level: int,
    *,
    name: str,
):
    """Bilinearly sample one level and reduce its weighted camera/keypoints."""
    from tilelang.hexagon import language as T

    channels = num_groups * group_dims

    @T.prim_func
    def sample_level(
        grid: T.Tensor((batch, num_cameras, num_queries, num_points, 2), "float32"),
        weights: T.Tensor((batch, num_queries, num_cameras, 4, num_points, num_groups), "float32"),
        feature: T.Tensor((batch * num_cameras, channels, height, width), "float16"),
        partial: T.Tensor((batch, num_queries, channels), "float32"),
    ):
        with T.Kernel(num_queries, num_groups, batch, num_workers=4) as (query, group, batch_index):
            accum = T.alloc_fragment((1, group_dims), "float32")
            for dim in T.Parallel(group_dims):
                accum[0, dim] = T.float32(0)

            for camera in T.serial(num_cameras):
                for point in T.serial(num_points):
                    grid_x = grid[batch_index, camera, query, point, 0]
                    grid_y = grid[batch_index, camera, query, point, 1]
                    # Invalid projections use the (-3, -3) sentinel.
                    if grid_x >= -1 and grid_x <= 1 and grid_y >= -1 and grid_y <= 1:
                        pixel_x = (grid_x + T.float32(1)) * T.float32(width * 0.5) - T.float32(0.5)
                        pixel_y = (grid_y + T.float32(1)) * T.float32(height * 0.5) - T.float32(0.5)
                        # align_corners=False maps valid coordinates to [-0.5, extent - 0.5].
                        x0 = T.if_then_else(pixel_x < 0, -1, T.Cast("int32", pixel_x))
                        y0 = T.if_then_else(pixel_y < 0, -1, T.Cast("int32", pixel_y))
                        dx = pixel_x - T.Cast("float32", x0)
                        dy = pixel_y - T.Cast("float32", y0)
                        sample = batch_index * num_cameras + camera
                        weight = weights[batch_index, query, camera, level, point, group]
                        for corner in T.unroll(4):
                            x = x0 + corner % 2
                            y = y0 + corner // 2
                            if x >= 0 and x < width and y >= 0 and y < height:
                                wx = T.if_then_else(corner % 2 == 0, T.float32(1) - dx, dx)
                                wy = T.if_then_else(corner // 2 == 0, T.float32(1) - dy, dy)
                                coefficient = wx * wy * weight
                                for dim in T.Parallel(group_dims):
                                    channel = group * group_dims + dim
                                    value = T.Cast("float32", feature[sample, channel, y, x])
                                    accum[0, dim] += value * coefficient

            for dim in T.Parallel(group_dims):
                partial[batch_index, query, group * group_dims + dim] = accum[0, dim]

    return sample_level.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))


def make_deformable_sum(batch: int, num_queries: int, channels: int, *, name: str):
    """Sum four per-level deformable-sampling results into one feature tensor."""
    from tilelang.hexagon import language as T

    @T.prim_func
    def sum_levels(
        level0: T.Tensor((batch * num_queries, channels), "float32"),
        level1: T.Tensor((batch * num_queries, channels), "float32"),
        level2: T.Tensor((batch * num_queries, channels), "float32"),
        level3: T.Tensor((batch * num_queries, channels), "float32"),
        output: T.Tensor((batch * num_queries, channels), "float32"),
    ):
        with T.Kernel(batch * num_queries) as query:
            for channel in T.Parallel(channels):
                output[query, channel] = (
                    level0[query, channel] + level1[query, channel]
                    + level2[query, channel] + level3[query, channel]
                )

    return sum_levels.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))


def make_conv2d(
    batch: int,
    input_channels: int,
    output_channels: int,
    height: int,
    width: int,
    kernel_size: int,
    padding: int,
    *,
    stride: int = 1,
    relu: bool = False,
    residual_add: bool = False,
    input_cameras: int = 1,
    name: str,
):
    """Build a static NCHW convolution using HMX tiled matrix products.

    The input tile is gathered as an im2col tile in shared memory. The weight
    tile remains a conventional fp16 matrix and TileLang lowers the GEMM for
    Hexagon. The reduction is padded to the GEMM K block size.
    """
    from tilelang.hexagon import language as T

    output_height = (height + 2 * padding - kernel_size) // stride + 1
    output_width = (width + 2 * padding - kernel_size) // stride + 1
    logical_reduction = input_channels * kernel_size * kernel_size
    reduction = (logical_reduction + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    rows = batch * output_height * output_width
    if output_channels % CONV_BLOCK_N:
        raise ValueError("Convolution output channels must match the configured HMX tiles")

    @T.prim_func
    def conv2d(
        x: T.Tensor((batch * input_cameras, input_channels, height, width), "float16"),
        weight: T.Tensor((output_channels, reduction), "float16"),
        bias: T.Tensor((output_channels,), "float16"),
        residual: T.Tensor((batch, output_channels, output_height, output_width), "float16"),
        output: T.Tensor((batch, output_channels, output_height, output_width), "float16"),
    ):
        with T.Kernel(output_channels // CONV_BLOCK_N, T.ceildiv(rows, CONV_BLOCK_M)) as (block_n, block_m):
            x_tile = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_K), "float16")
            weight_tile = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")

            for block_k in T.Pipelined(reduction // CONV_BLOCK_K, num_stages=2):
                for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_K):
                    output_row = block_m * CONV_BLOCK_M + row
                    sample = T.min(output_row // (output_height * output_width), batch - 1)
                    pixel = output_row % (output_height * output_width)
                    output_y = pixel // output_width
                    output_x = pixel % output_width
                    reduction_index = block_k * CONV_BLOCK_K + column
                    input_channel = T.min(
                        reduction_index // (kernel_size * kernel_size), input_channels - 1
                    )
                    kernel_y = (reduction_index // kernel_size) % kernel_size
                    kernel_x = reduction_index % kernel_size
                    input_y = output_y * stride + kernel_y - padding
                    input_x = output_x * stride + kernel_x - padding
                    safe_y = T.max(T.min(input_y, height - 1), 0)
                    safe_x = T.max(T.min(input_x, width - 1), 0)
                    # A camera-strided input selects camera zero for ego encoding.
                    value = x[sample * input_cameras, input_channel, safe_y, safe_x]
                    in_bounds = (
                        output_row < rows
                        and reduction_index < logical_reduction
                        and input_y >= 0
                        and (input_y < height)
                        and (input_x >= 0)
                        and (input_x < width)
                    )
                    x_tile[row, column] = T.if_then_else(in_bounds, value, T.float16(0))

                T.copy(weight[block_n * CONV_BLOCK_N, block_k * CONV_BLOCK_K], weight_tile)
                T.gemm(
                    x_tile,
                    weight_tile,
                    accum,
                    transpose_B=True,
                    clear_accum=(block_k == 0),
                )

            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                output_row = block_m * CONV_BLOCK_M + row
                sample = output_row // (output_height * output_width)
                pixel = output_row % (output_height * output_width)
                output_y = pixel // output_width
                output_x = pixel % output_width
                output_channel = block_n * CONV_BLOCK_N + column
                value = accum[row, column] + T.Cast("float32", bias[output_channel])
                if output_row < rows:
                    if residual_add:
                        value = value + T.Cast("float32", residual[sample, output_channel, output_y, output_x])
                    if relu:
                        value = T.max(value, T.float32(0))
                    output[sample, output_channel, output_y, output_x] = T.Cast("float16", value)

    return conv2d.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))


def make_resnet_bottleneck_tail(
    batch: int,
    input_channels: int,
    middle_channels: int,
    output_channels: int,
    height: int,
    width: int,
    kernel_size: int,
    padding: int,
    *,
    stride: int,
    name: str,
):
    """Fuse a ResNet bottleneck's 3x3 Conv-ReLU and 1x1 residual Conv-ReLU."""
    from tilelang.hexagon import language as T

    output_height = (height + 2 * padding - kernel_size) // stride + 1
    output_width = (width + 2 * padding - kernel_size) // stride + 1
    conv2_reduction = input_channels * kernel_size * kernel_size
    conv2_padded_reduction = (
        (conv2_reduction + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    )
    conv3_padded_reduction = (
        (middle_channels + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    )
    middle_blocks = middle_channels // CONV_BLOCK_N
    output_blocks = output_channels // CONV_BLOCK_N
    rows = batch * output_height * output_width
    if rows % CONV_BLOCK_M:
        raise ValueError("Convolution rows must match the configured HMX tiles")
    if middle_channels % CONV_BLOCK_N or output_channels % CONV_BLOCK_N:
        raise ValueError("Bottleneck channels must match the configured HMX tiles")

    @T.macro
    def compute_conv2_block(
        block_m,
        middle_block,
        x,
        conv2_weight,
        conv2_bias,
        x_tile,
        conv2_weight_tile,
        conv2_bias_tile,
        conv2_accum,
        conv2_output,
    ):
        for block_k in T.Pipelined(
            conv2_padded_reduction // CONV_BLOCK_K, num_stages=2
        ):
            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_K):
                output_row = block_m * CONV_BLOCK_M + row
                sample = output_row // (output_height * output_width)
                pixel = output_row % (output_height * output_width)
                output_y = pixel // output_width
                output_x = pixel % output_width
                reduction_index = block_k * CONV_BLOCK_K + column
                input_channel = T.min(
                    reduction_index // (kernel_size * kernel_size),
                    input_channels - 1,
                )
                kernel_y = (reduction_index // kernel_size) % kernel_size
                kernel_x = reduction_index % kernel_size
                input_y = output_y * stride + kernel_y - padding
                input_x = output_x * stride + kernel_x - padding
                safe_y = T.max(T.min(input_y, height - 1), 0)
                safe_x = T.max(T.min(input_x, width - 1), 0)
                value = x[sample, input_channel, safe_y, safe_x]
                in_bounds = (
                    (reduction_index < conv2_reduction)
                    and (input_y >= 0)
                    and (input_y < height)
                    and (input_x >= 0)
                    and (input_x < width)
                )
                x_tile[row, column] = T.if_then_else(
                    in_bounds, value, T.float16(0)
                )

            T.copy(
                conv2_weight[
                    middle_block * CONV_BLOCK_N,
                    block_k * CONV_BLOCK_K,
                ],
                conv2_weight_tile,
            )
            T.gemm(
                x_tile,
                conv2_weight_tile,
                conv2_accum,
                transpose_B=True,
                clear_accum=(block_k == 0),
            )

        T.copy(conv2_bias[middle_block * CONV_BLOCK_N], conv2_bias_tile)
        for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
            value = conv2_accum[row, column] + T.Cast(
                "float32", conv2_bias_tile[column]
            )
            conv2_output[row, column] = T.Cast(
                "float16", T.max(value, T.float32(0))
            )

    @T.macro
    def accumulate_conv3_block(
        conv3_block,
        conv3_input,
        conv3_weight,
        conv3_weight_tile,
        conv3_accum,
    ):
        for output_block in T.serial(output_blocks):
            T.copy(
                conv3_weight[
                    output_block * CONV_BLOCK_N,
                    conv3_block * CONV_BLOCK_K,
                ],
                conv3_weight_tile,
            )
            T.gemm(
                conv3_input,
                conv3_weight_tile,
                conv3_accum[output_block, :, :],
                transpose_B=True,
                clear_accum=(conv3_block == 0),
            )

    @T.prim_func
    def bottleneck_tail(
        x: T.Tensor((batch, input_channels, height, width), "float16"),
        conv2_weight: T.Tensor(
            (middle_channels, conv2_padded_reduction), "float16"
        ),
        conv2_bias: T.Tensor((middle_channels,), "float16"),
        conv3_weight: T.Tensor(
            (output_channels, conv3_padded_reduction), "float16"
        ),
        conv3_bias: T.Tensor((output_channels,), "float16"),
        residual: T.Tensor(
            (batch, output_channels, output_height, output_width), "float16"
        ),
        output: T.Tensor(
            (batch, output_channels, output_height, output_width), "float16"
        ),
    ):
        with T.Kernel(rows // CONV_BLOCK_M) as block_m:
            x_tile = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_K), "float16")
            conv2_weight_tile = T.alloc_shared(
                (CONV_BLOCK_N, CONV_BLOCK_K), "float16"
            )
            conv3_weight_tile = T.alloc_shared(
                (CONV_BLOCK_N, CONV_BLOCK_K), "float16"
            )
            conv2_bias_tile = T.alloc_shared((CONV_BLOCK_N,), "float16")
            zero_tile = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_N), "float16")
            conv2_accum = T.alloc_fragment(
                (CONV_BLOCK_M, CONV_BLOCK_N), "float32"
            )
            conv2_output = T.alloc_shared(
                (CONV_BLOCK_M, CONV_BLOCK_N), "float16"
            )
            conv3_input = T.alloc_shared(
                (CONV_BLOCK_M, CONV_BLOCK_K), "float16"
            )
            conv3_accum = T.alloc_shared(
                (output_blocks, CONV_BLOCK_M, CONV_BLOCK_N), "float32"
            )
            T.clear(zero_tile)

            if middle_blocks % 2 == 0:
                for conv3_block in T.serial(
                    conv3_padded_reduction // CONV_BLOCK_K
                ):
                    compute_conv2_block(
                        block_m,
                        conv3_block * 2,
                        x,
                        conv2_weight,
                        conv2_bias,
                        x_tile,
                        conv2_weight_tile,
                        conv2_bias_tile,
                        conv2_accum,
                        conv2_output,
                    )
                    T.copy(conv2_output, conv3_input[:, 0:CONV_BLOCK_N])
                    compute_conv2_block(
                        block_m,
                        conv3_block * 2 + 1,
                        x,
                        conv2_weight,
                        conv2_bias,
                        x_tile,
                        conv2_weight_tile,
                        conv2_bias_tile,
                        conv2_accum,
                        conv2_output,
                    )
                    T.copy(conv2_output, conv3_input[:, CONV_BLOCK_N:CONV_BLOCK_K])
                    accumulate_conv3_block(
                        conv3_block,
                        conv3_input,
                        conv3_weight,
                        conv3_weight_tile,
                        conv3_accum,
                    )
            else:
                if conv3_padded_reduction // CONV_BLOCK_K > 1:
                    for conv3_block in T.serial(
                        conv3_padded_reduction // CONV_BLOCK_K - 1
                    ):
                        compute_conv2_block(
                            block_m,
                            conv3_block * 2,
                            x,
                            conv2_weight,
                            conv2_bias,
                            x_tile,
                            conv2_weight_tile,
                            conv2_bias_tile,
                            conv2_accum,
                            conv2_output,
                        )
                        T.copy(conv2_output, conv3_input[:, 0:CONV_BLOCK_N])
                        compute_conv2_block(
                            block_m,
                            conv3_block * 2 + 1,
                            x,
                            conv2_weight,
                            conv2_bias,
                            x_tile,
                            conv2_weight_tile,
                            conv2_bias_tile,
                            conv2_accum,
                            conv2_output,
                        )
                        T.copy(conv2_output, conv3_input[:, CONV_BLOCK_N:CONV_BLOCK_K])
                        accumulate_conv3_block(
                            conv3_block,
                            conv3_input,
                            conv3_weight,
                            conv3_weight_tile,
                            conv3_accum,
                        )

                final_conv3_block = conv3_padded_reduction // CONV_BLOCK_K - 1
                final_middle_block = middle_blocks - 1
                compute_conv2_block(
                    block_m,
                    final_middle_block,
                    x,
                    conv2_weight,
                    conv2_bias,
                    x_tile,
                    conv2_weight_tile,
                    conv2_bias_tile,
                    conv2_accum,
                    conv2_output,
                )
                T.copy(conv2_output, conv3_input[:, 0:CONV_BLOCK_N])
                T.copy(zero_tile, conv3_input[:, CONV_BLOCK_N:CONV_BLOCK_K])
                accumulate_conv3_block(
                    final_conv3_block,
                    conv3_input,
                    conv3_weight,
                    conv3_weight_tile,
                    conv3_accum,
                )

            for output_block in T.serial(output_blocks):
                T.copy(
                    conv3_bias[output_block * CONV_BLOCK_N], conv2_bias_tile
                )
                for column in T.serial(CONV_BLOCK_N):
                    output_channel = output_block * CONV_BLOCK_N + column
                    for row in T.serial(CONV_BLOCK_M):
                        output_row = block_m * CONV_BLOCK_M + row
                        sample = output_row // (output_height * output_width)
                        pixel = output_row % (output_height * output_width)
                        output_y = pixel // output_width
                        output_x = pixel % output_width
                        value = conv3_accum[output_block, row, column]
                        value = value + T.Cast("float32", conv2_bias_tile[column])
                        value = value + T.Cast(
                            "float32",
                            residual[sample, output_channel, output_y, output_x],
                        )
                        output[sample, output_channel, output_y, output_x] = T.Cast(
                            "float16", T.max(value, T.float32(0))
                        )

    return bottleneck_tail.with_attr(
        "global_symbol", name.replace(".", "_").replace("-", "_")
    )


def make_nearest_add(
    batch: int,
    channels: int,
    low_height: int,
    low_width: int,
    *,
    name: str,
):
    """Add one feature level to its 2x nearest-neighbor upsample."""
    from tilelang.hexagon import language as T

    elements = batch * channels * low_height * low_width
    if elements % POINTWISE_BLOCK:
        raise ValueError("FPN merge size must be divisible by its vector tile")

    @T.prim_func
    def nearest_add(
        low: T.Tensor((batch, channels, low_height, low_width), "float16"),
        high: T.Tensor((batch, channels, low_height // 2, low_width // 2), "float16"),
        output: T.Tensor((batch, channels, low_height, low_width), "float16"),
    ):
        with T.Kernel(elements // POINTWISE_BLOCK) as block:
            for lane in T.Parallel(POINTWISE_BLOCK):
                index = block * POINTWISE_BLOCK + lane
                x = index % low_width
                y = index // low_width % low_height
                channel = index // (low_width * low_height) % channels
                sample = index // (low_width * low_height * channels)
                output[sample, channel, y, x] = T.Cast(
                    "float16",
                    T.Cast("float32", low[sample, channel, y, x])
                    + T.Cast("float32", high[sample, channel, y // 2, x // 2]),
                )

    return nearest_add.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))


def make_fpn_lateral_merge(
    batch: int,
    input_channels: int,
    channels: int,
    height: int,
    width: int,
    *,
    name: str,
):
    """Project one FPN level and add its upsampled top-down feature."""
    from tilelang.hexagon import language as T

    high_height = height // 2
    high_width = width // 2
    reduction = (input_channels + CONV_BLOCK_K - 1) // CONV_BLOCK_K * CONV_BLOCK_K
    rows = batch * height * width
    if height % 2 or width % 2:
        raise ValueError("FPN lateral merges require even spatial dimensions")
    if rows % CONV_BLOCK_M or channels % CONV_BLOCK_N:
        raise ValueError("FPN lateral merge rows and channels must match the HMX tiles")

    @T.prim_func
    def lateral_merge(
        x: T.Tensor((batch, input_channels, height, width), "float16"),
        weight: T.Tensor((channels, reduction), "float16"),
        bias: T.Tensor((channels,), "float16"),
        high: T.Tensor((batch, channels, high_height, high_width), "float16"),
        output: T.Tensor((batch, channels, height, width), "float16"),
    ):
        with T.Kernel(channels // CONV_BLOCK_N, rows // CONV_BLOCK_M) as (block_n, block_m):
            x_tile = T.alloc_shared((CONV_BLOCK_M, CONV_BLOCK_K), "float16")
            weight_tile = T.alloc_shared((CONV_BLOCK_N, CONV_BLOCK_K), "float16")
            accum = T.alloc_fragment((CONV_BLOCK_M, CONV_BLOCK_N), "float32")

            for block_k in T.Pipelined(reduction // CONV_BLOCK_K, num_stages=2):
                for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_K):
                    output_row = block_m * CONV_BLOCK_M + row
                    sample = output_row // (height * width)
                    pixel = output_row % (height * width)
                    output_y = pixel // width
                    output_x = pixel % width
                    input_channel = block_k * CONV_BLOCK_K + column
                    safe_channel = T.min(input_channel, input_channels - 1)
                    value = x[sample, safe_channel, output_y, output_x]
                    x_tile[row, column] = T.if_then_else(
                        input_channel < input_channels, value, T.float16(0)
                    )

                T.copy(weight[block_n * CONV_BLOCK_N, block_k * CONV_BLOCK_K], weight_tile)
                T.gemm(
                    x_tile,
                    weight_tile,
                    accum,
                    transpose_B=True,
                    clear_accum=(block_k == 0),
                )

            for row, column in T.Parallel(CONV_BLOCK_M, CONV_BLOCK_N):
                output_row = block_m * CONV_BLOCK_M + row
                sample = output_row // (height * width)
                pixel = output_row % (height * width)
                output_y = pixel // width
                output_x = pixel % width
                output_channel = block_n * CONV_BLOCK_N + column
                lateral = T.Cast(
                    "float16",
                    accum[row, column] + T.Cast("float32", bias[output_channel]),
                )
                value = T.Cast("float32", lateral) + T.Cast(
                    "float32", high[sample, output_channel, output_y // 2, output_x // 2]
                )
                output[sample, output_channel, output_y, output_x] = T.Cast(
                    "float16", value
                )

    return lateral_merge.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))


def make_maxpool2d(batch: int, channels: int, height: int, width: int, *, name: str):
    """Build ResNet's 3x3, stride-2, padding-1 max-pool kernel."""
    from tilelang.hexagon import language as T

    output_height = (height + 1) // 2
    output_width = (width + 1) // 2
    elements = batch * channels * output_height * output_width
    if elements % POINTWISE_BLOCK:
        raise ValueError("ResNet max-pool output must be divisible by its vector tile")

    @T.prim_func
    def maxpool(
        x: T.Tensor((batch, channels, height, width), "float16"),
        output: T.Tensor((batch, channels, output_height, output_width), "float16"),
    ):
        with T.Kernel(elements // POINTWISE_BLOCK) as block:
            for lane in T.Parallel(POINTWISE_BLOCK):
                index = block * POINTWISE_BLOCK + lane
                output_x = index % output_width
                output_y = index // output_width % output_height
                channel = index // (output_width * output_height) % channels
                sample = index // (output_width * output_height * channels)
                max_buf = T.alloc_local((1,), "float32")
                max_buf[0] = T.float32(-3.0e38)
                for kernel_y in T.serial(3):
                    for kernel_x in T.serial(3):
                        input_y = output_y * 2 + kernel_y - 1
                        input_x = output_x * 2 + kernel_x - 1
                        safe_y = T.max(T.min(input_y, height - 1), 0)
                        safe_x = T.max(T.min(input_x, width - 1), 0)
                        in_bounds = (
                            (input_y >= 0)
                            and (input_y < height)
                            and (input_x >= 0)
                            and (input_x < width)
                        )
                        val = T.if_then_else(
                            in_bounds,
                            T.Cast("float32", x[sample, channel, safe_y, safe_x]),
                            T.float32(-3.0e38),
                        )
                        max_buf[0] = T.max(max_buf[0], val)
                output[sample, channel, output_y, output_x] = T.Cast("float16", max_buf[0])

    return maxpool.with_attr("global_symbol", name.replace(".", "_").replace("-", "_"))
