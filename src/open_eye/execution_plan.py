# This file is part of the OpenEye project.
# © Fachhochschule Dortmund – University of Applied Sciences and Arts (until 2025), Universität Duisburg-Essen (since 2025).
# SPDX-License-Identifier: SHL-2.1
# For more details, see the LICENSE file in the root directory of this project.

import argparse
import copy
import logging
import os
import pickle
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

import open_eye.DRAM as DRAM
import open_eye.data_create as data_create
import open_eye.generic_test_utils as gtu
import open_eye.layer_parameters as lp
import open_eye.onnx2model as o2m
import open_eye.open_eye_parameters as oep
import open_eye.rtl_test_utils as rtl_test_utils
import open_eye.simple_layer_operations as slo
import open_eye.test_utils_main as tum
import open_eye.time_stamper as time_stamper

logger = logging.getLogger("cocotb")


@dataclass
class LayerArtifact:
    """Precomputed reference data, streams, and preload state for a single layer."""

    layer_number: int
    layer_name: str
    lpar: Any
    is_output_layer: bool
    next_layers: list[str]
    target_slots: list[tuple[str, int]] = field(default_factory=list)
    ref_results: Any = None
    quantized_results: Any = None
    output_order: Any = None
    streams: list[Any] = field(default_factory=list)
    preloaded_iact_words: dict[int, list[int]] | list[int] | None = None
    iact_input_branch: int = 0


@dataclass
class ModelExecutionPlan:
    """Complete precomputed execution bundle for an entire DNN model."""

    openeye_parameter: Any
    layer_parameters: dict[str, Any]
    rel_layers: dict[str, dict[str, list[str]]]
    dram: DRAM.DRAMContents
    artifacts: list[LayerArtifact]
    demo_dir: str = "demo"


def envvars_to_vars():
    """Load test configuration variables from environment variables."""
    only_files = gtu.load_env_to_variable("ONLY_FILES", 0)
    layer_mode = gtu.load_env_to_variable("LAYER", "Convolution")
    filters = gtu.load_env_to_variable("NUM_FILTERS", 4)
    kernelsize_x = gtu.load_env_to_variable("KERNEL_SIZE_X", 3)
    kernelsize_y = gtu.load_env_to_variable("KERNEL_SIZE_Y", 3)
    inputsize_x = gtu.load_env_to_variable("INPUT_SIZE_X", 64)
    inputsize_y = gtu.load_env_to_variable("INPUT_SIZE_Y", 1)
    outputsize = gtu.load_env_to_variable("OUTPUT_SIZE", 1)
    stride_val = gtu.load_env_to_variable("STRIDE", 1)
    strides = (stride_val, stride_val)
    channels = gtu.load_env_to_variable("INPUT_CHANNELS", 4)
    sparse_iacts = gtu.load_env_to_variable("USE_SPARSE_IACTS", 0)
    sparse_wghts = gtu.load_env_to_variable(
        "USE_SPARSE_WGHTS", gtu.load_env_to_variable("USE_SPARSE_WEIGHTS", 0)
    )
    return (
        only_files,
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        outputsize,
        strides,
        channels,
        sparse_iacts,
        sparse_wghts,
    )


def truncate_model(model):
    """Strip host-only reshape/recurrent wrapper layers not mapped to OpenEye hardware."""
    layers = model.layers if hasattr(model, "layers") else model
    return [
        layer
        for layer in layers
        if not isinstance(layer, (tf.keras.layers.Bidirectional, tf.keras.layers.Flatten)) and "pooling" not in layer.name
    ]


def _merge_pooling_layer(layer, previous_layers, next_layers, pooling, concat_axes):
    """Remove a pooling layer from the graph and let the previous conv layer do it.

    The hardware pools the results of a layer right after the quantization, so pooling is an
    option of that layer (pooling[name] = "max") and not a layer of its own. Behind a
    concatenation of channels every branch pools its own results, which gives the same values.
    """
    name = layer.name
    prevs, nexts = previous_layers[name], next_layers[name]
    if "average" in name or "avg" in name:
        raise ValueError(f"Pooling layer '{name}': average pooling is not implemented yet.")
    prev = prevs[0] if prevs else None
    sources = {prev: name}  # layers that do the pooling and their successor
    if prev in concat_axes:
        if concat_axes[prev] not in (-1, 3):
            raise ValueError(f"Pooling layer '{name}': '{prev}' must join channels (axis -1 or 3, not {concat_axes[prev]}).")
        if next_layers[prev] != [name]:
            raise ValueError(f"Pooling layer '{name}': '{prev}' must not have other successors: {next_layers[prev]}.")
        sources = {branch: prev for branch in previous_layers[prev]}
    for source, successor in sources.items():
        if source is None or "conv" not in source or "depthwise" in source or source in pooling:
            raise ValueError(
                f"Pooling layer '{name}' follows {source or 'the model input'}; pooling is only supported directly after "
                "a Conv2D layer or a concatenation of Conv2D layers."
            )
        if next_layers[source] != [successor]:
            raise ValueError(f"Pooling layer '{name}': '{source}' must not have other successors: {next_layers[source]}.")
    size, strides = (tuple(getattr(layer, key, (2, 2))) for key in ("pool_size", "strides"))
    in_shape, out_shape = (tuple(tensor.shape)[1:3] for tensor in (layer.input, layer.output))
    if size != (2, 2) or strides != (2, 2) or out_shape != tuple(s // 2 for s in in_shape) or min(out_shape) < 1:
        raise ValueError(
            f"Pooling layer '{name}': only 2x2 windows with stride 2 and padding 'valid' are supported "
            f"(window {size}, stride {strides}, {in_shape} -> {out_shape})."
        )
    del previous_layers[name], next_layers[name]
    next_layers[prev] = nexts
    for nxt in nexts:
        previous_layers[nxt] = [prev if q == name else q for q in previous_layers[nxt]]
    pooling.update(dict.fromkeys([prev, *sources], "max"))


def build_layer_topology(model):
    """Build directed graph maps ('Previous_Layer', 'Next_Layer') across hardware-mapped layers.

    'Pooling' holds the layers whose results are pooled, with the kind of pooling. For a
    concatenation it only means that its inputs are pooled.
    """
    previous_layers = {layer.name: [] for layer in model.layers}
    next_layers = {layer.name: [] for layer in model.layers}

    for layer in model.layers:
        inputs = layer.input if isinstance(layer.input, list) else [layer.input]
        for tensor in inputs:
            if hasattr(tensor, "_keras_history"):
                prev_layer = tensor._keras_history[0]
                next_layers.setdefault(prev_layer.name, [])
                previous_layers.setdefault(prev_layer.name, [])
                previous_layers[layer.name].append(prev_layer.name)
                next_layers[prev_layer.name].append(layer.name)

    for layer in model.layers:
        if not isinstance(layer, tf.keras.layers.Flatten):
            continue
        name = layer.name
        prevs = previous_layers.pop(name, [])
        nexts = next_layers.pop(name, [])
        for prev in prevs:
            next_layers[prev] = [n for n in next_layers[prev] if n != name] + nexts
        for nxt in nexts:
            previous_layers[nxt] = [q for q in previous_layers[nxt] if q != name] + prevs

    pooling = {}
    concat_axes = {layer.name: layer.axis for layer in model.layers if isinstance(layer, tf.keras.layers.Concatenate)}
    for layer in model.layers:
        if "pooling" in layer.name:
            _merge_pooling_layer(layer, previous_layers, next_layers, pooling, concat_axes)

    return {"Previous_Layer": previous_layers, "Next_Layer": next_layers, "Pooling": pooling}


def build_edge_to_slot_map(rel_layers):
    edge_to_slot = {}
    for target_layer, prev_layers in rel_layers["Previous_Layer"].items():
        for slot_idx, src_layer in enumerate(prev_layers):
            edge_to_slot[(src_layer, target_layer)] = slot_idx
    return edge_to_slot


def find_shared_iacts(order, rel_layers):
    """Layers whose activations share the iact buffer with those of another branch.

    Activations lie in the buffer from the layer that writes them to the last layer that reads
    them. Activations from the host are only there while their layer reads them. Where two of
    them are stored at the same time, each gets its own part of the buffer (BRANCHES). All
    others may use the whole buffer.

    Returns (layers with shared input, layers with shared output).
    """
    def on_hardware(name):
        return any(kind in name for kind in ("conv", "dense", "gemm", "matmul"))

    def readers(name):
        found = []
        for layer in rel_layers["Next_Layer"].get(name, ()):
            found += [layer] if on_hardware(layer) else readers(layer)
        return found

    # (first time, last time, writing layer, reading layers); layer n reads at 2n and writes at 2n + 1.
    step = {name: 2 * n for n, name in enumerate(order)}
    stored = []
    for name in order:
        targets = readers(name)
        if on_hardware(name) and name not in rel_layers["Host_Output"]:
            if targets:
                stored.append((step[name] + 1, max(step[t] for t in targets), name, targets))
        elif on_hardware(name) or "input" in name:
            stored += [(step[t], step[t], None, [t]) for t in targets]

    shared_inputs, shared_outputs = set(), set()
    for i, (first, last, writer, targets) in enumerate(stored):
        if any(i != j and first <= other[1] and other[0] <= last for j, other in enumerate(stored)):
            shared_inputs.update(targets)
            shared_outputs.add(writer)
    return shared_inputs, shared_outputs


def build_layer_parameters(model, params, rel_layers):
    """Compute the LayerParameters of all layers, last layer first.

    Normally a layer gets its activations from the previous one on the chip. If the results or
    the activations do not fit there, the previous layer sends its results to the host
    (rel_layers["Host_Output"]), which returns them with the stream of the next layer.
    """
    host_output = rel_layers["Host_Output"] = set()
    while True:
        rel_layers["Shared_Iacts"] = find_shared_iacts([layer.name for layer in model], rel_layers)
        if params.BRANCHES == 1 and rel_layers["Shared_Iacts"][1]:
            raise ValueError("The net has parallel branches, their activations need BRANCHES=2 or more.")
        layer_parameters = {}
        for layer_number, layer in reversed(list(enumerate(model))):
            lpar = lp.LayerParameters(layer_parameters, layer, params, rel_layers, layer_number)
            layer_parameters[lpar.layer_name] = lpar

        new = {name for name, lpar in layer_parameters.items() if lpar.needs_host_output}
        for name, lpar in layer_parameters.items():
            if lpar.needs_host_input:
                new.update(rel_layers["Previous_Layer"][name])
        if not new:
            return layer_parameters
        for name in sorted(new):
            consumers = rel_layers["Next_Layer"][name]
            if not any(kind in name for kind in ("conv", "dense")) or len(consumers) != 1 or (
                rel_layers["Previous_Layer"][consumers[0]] != [name]
                or not any(kind in consumers[0] for kind in ("conv", "dense"))
            ):
                raise ValueError(
                    f"The results of layer '{name}' do not fit into the on-chip buffers for {consumers}. Sending them "
                    "through the host is only supported for conv and dense layers with one conv or dense successor."
                )
            logger.info("Results of layer '%s' for '%s' go through the host.", name, consumers[0])
        host_output |= new


def load_benchmark_model(
    layer_mode,
    filters,
    kernelsize_x,
    kernelsize_y,
    inputsize_x,
    inputsize_y,
    strides,
    channels,
    outputsize,
    models_dir: Path | None = None,
):
    """Build or load the Keras model according to environment settings."""
    try:
        use_random = int(os.environ["USE_RANDOM_VALUES"])
    except Exception:
        use_random = 1
        logger.debug("USE_RANDOM_VALUES set to 1")

    gtu.select_gpu(0)

    if use_random:
        model = data_create.create_net(
            layer_mode,
            filters,
            kernelsize_x,
            kernelsize_y,
            inputsize_x,
            inputsize_y,
            strides,
            channels,
            outputsize,
        )
    else:
        if models_dir is None:
            models_dir = Path(__file__).resolve().parents[2] / "models"
        if str(models_dir) not in sys.path:
            sys.path.append(str(models_dir))
        from mnist_conv_net import SimpleMNISTConvNet

        model = SimpleMNISTConvNet()
        model = o2m.get_model(model)

    rel_layers = build_layer_topology(model)
    trunc_model = truncate_model(model)

    if os.environ.get("OPENEYE_EXPECT_LAYERS"):
        expected_layers = int(os.environ["OPENEYE_EXPECT_LAYERS"])
        assert len(trunc_model) == expected_layers, (
            f"{layer_mode}: expected {expected_layers} layers, got {len(trunc_model)}"
        )

    return trunc_model, rel_layers


def _is_standard_conv(name):
    return "conv" in str(name) and "depthwise" not in str(name)


def _log_layer_summaries(layer_parameters):
    """Log compact per-layer parameter summaries and optional full PAGU parameter dumps."""
    if os.environ.get("DUMP_LAYER_PARAMS"):
        extra_keys = {
            "iact_x_line_repetitions",
            "iact_rotation",
            "iact_group_rows",
            "psum_rotation",
            "iact_words_per_compute",
            "needed_Iact_writes",
            "channel_div_trans",
            "used_channels",
            "diff_iact_layer",
            "needed_wght_cycles",
            "iact_repetitions_per_write",
            "used_Y_cluster",
            "y_lines_per_calculation",
            "different_kernels_per_calculation",
            "padding_y",
            "padding_x",
            "strideY",
            "used_X_cluster",
            "iact_x_add_up",
            "psum_size_y",
            "psum_size_x",
            "filters",
            "fsm_psum_limit",
            "used_psum_per_PE",
            "iact_size_x",
            "iact_size_y",
            "diff_iact_layer_next_layer",
            "psum_storage_cycles",
        }
        for n, lpar in enumerate(layer_parameters.values()):
            fields = sorted(
                k
                for k in vars(lpar)
                if k.startswith(("iact_read_", "iact_write_", "psum_pagu_")) or k in extra_keys
            )
            logger.info("layerparams %d: %s", n, " ".join(f"{k}={getattr(lpar, k)}" for k in fields))

    for lpar in layer_parameters.values():
        logger.info(
            "layer %s: in=%sx%s ch=%s filters=%s send_values_out=%s "
            "store_in_psum=%s transmissions=%s output_cycles=%s psum_output_words=%s "
            "used_Y_cluster=%s used_X_cluster=%s",
            lpar.layer_name,
            getattr(lpar, "iact_size_x", "?"),
            getattr(lpar, "iact_size_y", "?"),
            getattr(lpar, "channels", "?"),
            getattr(lpar, "filters", "?"),
            lpar.send_values_out,
            getattr(lpar, "store_in_psum", "?"),
            getattr(lpar, "needed_total_transmissions", "?"),
            getattr(lpar, "output_cycles", "?"),
            getattr(lpar, "psum_output_words", "?"),
            getattr(lpar, "used_Y_cluster", "?"),
            getattr(lpar, "used_X_cluster", "?"),
        )


def _apply_debug_dram_overrides(dram: DRAM.DRAMContents, model, layer_parameters):
    """Apply vectorized debug overrides to NumPy-backed DRAM buffers when requested via env vars."""
    env = os.environ
    first_layer = model[0].name

    if env.get("OPENEYE_ZERO_IACTS"):
        dram.fmap[first_layer][0].fill(0)
        logger.info("OPENEYE_ZERO_IACTS: layer-0 input zeroed")

    if env.get("OPENEYE_CONST_IACTS"):
        const_iact = int(env["OPENEYE_CONST_IACTS"])
        dram.fmap[first_layer][0].fill(const_iact)
        logger.info("OPENEYE_CONST_IACTS: layer-0 input set to %d", const_iact)

    if env.get("OPENEYE_CONST_WGHTS"):
        const_wght = int(env["OPENEYE_CONST_WGHTS"])
        for w in dram.weights.values():
            w.fill(const_wght)
        logger.info("OPENEYE_CONST_WGHTS: all weights set to %d", const_wght)

    if env.get("OPENEYE_ASYMMETRIC_KERNEL"):
        for params in layer_parameters.values():
            if not _is_standard_conv(params.layer_name):
                continue
            w = dram.weights[params.layer_name]
            ky, kx = w.shape[2], w.shape[3]
            pattern = (1 + np.arange(kx)[None, :] + kx * np.arange(ky)[:, None]).astype(DRAM.DRAM_DTYPE)
            w[:] = pattern[None, None, :, :]
        logger.info("OPENEYE_ASYMMETRIC_KERNEL: weight[y][x] = 1 + x + kernel_width*y")

    if env.get("OPENEYE_MIX_WEIGHTS"):
        for params in layer_parameters.values():
            if not _is_standard_conv(params.layer_name):
                continue
            w = dram.weights[params.layer_name]
            c_dim, f_dim = w.shape[0], w.shape[1]
            pattern = (1 + np.arange(c_dim)[:, None] + 5 * np.arange(f_dim)[None, :]).astype(DRAM.DRAM_DTYPE)
            w[:] = pattern[:, :, None, None]
        logger.info("OPENEYE_MIX_WEIGHTS: weight[c][f] = 1 + c + 5*f")

    if env.get("OPENEYE_RAMP_IACTS"):
        arr = dram.fmap[first_layer][0]
        idx = np.arange(arr.size, dtype=DRAM.DRAM_DTYPE)
        if env.get("OPENEYE_RAMP_MULT"):
            mult = int(env["OPENEYE_RAMP_MULT"])
            vals = ((idx * mult) % 61) + 1
        else:
            vals = (idx % 100) + 1
        arr[:] = vals.reshape(arr.shape)
        logger.info("OPENEYE_RAMP_IACTS: layer-0 input set to 1..N in flat order")

    if env.get("OPENEYE_BIAS_STEP"):
        step = int(env["OPENEYE_BIAS_STEP"])
        for name, bias in dram.bias.items():
            if bias.size > 0:
                dram.bias[name] = 1 + step * np.arange(bias.size, dtype=DRAM.DRAM_DTYPE)
        logger.info("OPENEYE_BIAS_STEP: bias[f] = 1 + %d*f", step)

    if env.get("DUMP_INPUT_IACTS"):
        try:
            flat = np.asarray(dram.fmap[first_layer][0]).ravel()
            logger.info("layer-0 input activations (first 34): %s", flat[:34].tolist())
        except Exception as exc:
            logger.info("could not flatten layer-0 input (%s)", type(exc).__name__)


def precompute_model_artifacts(
    model,
    rel_layers,
    sparse_iacts: int,
    sparse_wghts: int,
    serial: int = 1,
    output_dir: str = "demo/",
    write_files: bool = True,
) -> ModelExecutionPlan:
    """
    Generate all layer parameters, NumPy DRAM contents, golden reference outputs,
    packed IACT preload images, and DMA bitstreams upfront before starting RTL simulation.
    """
    t_stamp = time_stamper.time_stamper()
    openeye_parameter = oep.get_oep(serial)
    t_stamp.timestamp("OpenEye parameters set.", logger)

    abs_demo_dir = os.path.abspath(output_dir)
    if write_files:
        os.makedirs(abs_demo_dir, exist_ok=True)
        gtu.delete_files_in_directory(abs_demo_dir)

    # 1. Reverse topological pass: propagate downstream channel requirements upstream
    layer_parameters = build_layer_parameters(model, openeye_parameter, rel_layers)

    _log_layer_summaries(layer_parameters)

    # 2. Initialize NumPy-backed DRAM and populate initial activations/weights/biases
    seed = int(os.environ["OPENEYE_SEED"]) if os.environ.get("OPENEYE_SEED") else None
    dram = DRAM.DRAMContents(model, layer_parameters, rel_layers, seed=seed)
    t_stamp.timestamp("Initialized DRAM.", logger)
    dram.write_initial_data_to_dram(
        model, layer_parameters, sparse_iacts, sparse_wghts, rel_layers, seed=seed
    )
    _apply_debug_dram_overrides(dram, model, layer_parameters)

    edge_to_slot = build_edge_to_slot_map(rel_layers)

    # Fan-out initial input activations into branch slots if needed
    if model and "input" in model[0].name:
        input_name = model[0].name
        for output_layer in rel_layers["Next_Layer"][input_name]:
            target_slot = edge_to_slot[(input_name, output_layer)]
            if 0 < target_slot < len(dram.fmap[output_layer]):
                dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                    dram.fmap[input_name][0],
                    dram.fmap[output_layer][target_slot],
                    layer_parameters[input_name],
                    layer_parameters[output_layer],
                )

    # Map: target_layer_name -> {branch_idx: packed_ram_words}
    pending_iact_preload: dict[str, dict[int, list[int]]] = {}

    # 3. Forward topological pass: compute golden references & DMA streams for ALL layers
    artifacts: list[LayerArtifact] = []
    for layer_number, layer in enumerate(model):
        layer_name = layer.name
        lpar = layer_parameters[layer_name]
        next_layers = rel_layers["Next_Layer"][layer_name]
        is_output_layer = len(next_layers) == 0

        calculated_results = tum.collect_results(lpar, dram, openeye_parameter.SERIAL)

        output_order = None
        streams = []
        if lpar.use_layer_on_hw:
            dram_layer_content = [
                dram.fmap[layer_name],
                dram.weights[layer_name],
                dram.bias[layer_name],
            ]
            output_order = tum.make_ref(
                openeye_parameter, lpar, layer_name, dram, calculated_results
            )
            streams = tum.write_stream(
                openeye_parameter, lpar, dram_layer_content, 0, 0
            )
            if write_files:
                for layer_repetition in range(lpar.needed_total_transmissions):
                    gtu.create_stream_file(streams[layer_repetition], lpar, layer_repetition)

        preload_map = pending_iact_preload.get(layer_name)
        preload_branch = next(iter(preload_map), 0) if preload_map else 0
        ref_snapshot = copy.deepcopy(calculated_results)

        quantized_results = calculated_results
        target_slots: list[tuple[str, int]] = []
        if lpar.quantize_output:
            quantized_results = slo.quantize_results(calculated_results, lpar)
        if ("input" not in layer_name) and not is_output_layer:
            if "add" not in layer_name and "concat" not in layer_name:
                quantized_results = slo.quantize_results(calculated_results, lpar)

            if "concat" in layer_name:
                # Concat does not run on hardware; forward each incoming branch's preloaded
                # IACT RAM words into its respective storage half on the downstream layer.
                incoming_branches = pending_iact_preload.get(layer_name, {})
                for output_layer in next_layers:
                    target_slot = edge_to_slot[(layer_name, output_layer)]
                    target_slots.append((output_layer, target_slot))
                    dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                        quantized_results,
                        dram.fmap[output_layer][target_slot],
                        lpar,
                        layer_parameters[output_layer],
                    )
                    if incoming_branches:
                        dest = pending_iact_preload.setdefault(output_layer, {})
                        for b_idx, words in incoming_branches.items():
                            dest[b_idx] = words
            else:
                packed_words = rtl_test_utils._to_ram_format(
                    rtl_test_utils._iact_buffer_words(openeye_parameter, lpar, quantized_results),
                    openeye_parameter,
                    lpar,
                )
                out_branch = int(getattr(lpar, "choose_iact_storage_output", 0))

                for output_layer in next_layers:
                    target_slot = edge_to_slot[(layer_name, output_layer)]
                    target_slots.append((output_layer, target_slot))
                    dram.fmap[output_layer][target_slot] = tum.fill_dram_with_ref(
                        quantized_results,
                        dram.fmap[output_layer][target_slot],
                        lpar,
                        layer_parameters[output_layer],
                    )
                    if packed_words is not None:
                        branch_key = target_slot if "concat" in output_layer else out_branch
                        pending_iact_preload.setdefault(output_layer, {})[branch_key] = packed_words

        artifacts.append(
            LayerArtifact(
                layer_number=layer_number,
                layer_name=layer_name,
                lpar=lpar,
                is_output_layer=is_output_layer,
                next_layers=list(next_layers),
                target_slots=target_slots,
                ref_results=ref_snapshot,
                quantized_results=quantized_results,
                output_order=output_order,
                streams=streams,
                preloaded_iact_words=preload_map,
                iact_input_branch=preload_branch,
            )
        )

    t_stamp.timestamp(
        f"Precomputed all {len(artifacts)} layer references and streams.", logger
    )
    return ModelExecutionPlan(
        openeye_parameter=openeye_parameter,
        layer_parameters=layer_parameters,
        rel_layers=rel_layers,
        dram=dram,
        artifacts=artifacts,
        demo_dir=abs_demo_dir,
    )


def _sanitize_dir_name(name: str) -> str:
    """Sanitize a Keras/ONNX layer name for safe filesystem directory usage."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or "layer"


def save_execution_plan(plan: ModelExecutionPlan, output_dir: str = "demo/") -> Path:
    """Persist precomputed ModelExecutionPlan and list of hardware layer indices/names to disk."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    plan_file = out_path / "plan.pkl"
    with open(plan_file, "wb") as f:
        pickle.dump(plan, f, protocol=pickle.HIGHEST_PROTOCOL)

    hw_arts = [art for art in plan.artifacts if art.lpar.use_layer_on_hw]
    hw_indices = [str(art.layer_number) for art in hw_arts]
    hw_entries = [
        f"{art.layer_number}:{art.layer_number}_{_sanitize_dir_name(art.layer_name)}"
        for art in hw_arts
    ]

    (out_path / "hw_layers.txt").write_text(" ".join(hw_indices) + "\n", encoding="utf-8")
    (out_path / "hw_layer_entries.txt").write_text(" ".join(hw_entries) + "\n", encoding="utf-8")
    logger.info("Saved execution plan to %s (HW layers: %s)", plan_file, hw_entries)
    return plan_file


class _PlanUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "__main__" and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def load_execution_plan(plan_path):
    with open(plan_path, "rb") as f:
        return _PlanUnpickler(f).load()


def run_precompute_only(output_dir: str = "demo/") -> ModelExecutionPlan:
    """Standalone entry point to generate all references, stream files, and plan.pkl without RTL sim."""
    raw_level = os.getenv("LOGGER_LEVEL")
    level = int(raw_level) if raw_level else logging.INFO
    logging.basicConfig(level=level, format="%(levelname)-8s %(name)-20s %(message)s")
    (
        _,
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        outputsize,
        strides,
        channels,
        sparse_iacts,
        sparse_wghts,
    ) = envvars_to_vars()

    trunc_model, rel_layers = load_benchmark_model(
        layer_mode,
        filters,
        kernelsize_x,
        kernelsize_y,
        inputsize_x,
        inputsize_y,
        strides,
        channels,
        outputsize,
    )
    plan = precompute_model_artifacts(
        model=trunc_model,
        rel_layers=rel_layers,
        sparse_iacts=sparse_iacts,
        sparse_wghts=sparse_wghts,
        serial=1,
        output_dir=output_dir,
        write_files=True,
    )
    save_execution_plan(plan, output_dir=output_dir)
    return plan


def main():
    parser = argparse.ArgumentParser(description="Precompute OpenEye model execution plan.")
    parser.add_argument("--out", default="demo/", help="Output directory for plan and stream files")
    args = parser.parse_args()
    run_precompute_only(output_dir=args.out)


if __name__ == "__main__":
    main()