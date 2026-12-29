"""Describe installed capabilities and delegate the joint decision to Rust."""
from __future__ import annotations

from .errors import NativeUnavailable
from .inference_domain import UINT32_MAX, resident_threads


def _legacy_plan(request, native_rows):
    """Mirror capability checks for source-only clients and older wheels."""
    selected = request["requested"]
    compiled = request["compiled"]
    if compiled is not None:
        if compiled not in ("cutlass", "libtorch") or selected not in ("auto", compiled):
            raise NativeUnavailable("existing runner inference backend does not match GPU selection")
        selected = compiled
    kind = request["model_backend"]
    outputs = request["output_dim"]
    unaligned = kind == "mlp" and outputs != 1 and outputs % 8
    if selected == "cutlass" and unaligned:
        raise NativeUnavailable("native MLP Q-head output_dim must be a multiple of 8 for CUTLASS row alignment")
    if kind == "piece_transformer" and selected == "cutlass":
        raise NativeUnavailable("the standalone piece transformer requires LibTorch")
    devices = request["devices"]
    if not devices:
        raise NativeUnavailable("inference backend selection requires at least one GPU")
    sm = min(device["sm"] for device in devices)
    if request["dtype"] == "bf16" and sm < 80:
        raise NativeUnavailable("native BF16 Stream1 requires SM80+ on every selected GPU")
    if request["dtype"] == "fp16" and sm < 75:
        raise NativeUnavailable("native FP16 Stream1 requires SM75+ on every selected GPU")
    if selected == "cutlass" and kind == "ensemble" and sm < 80:
        raise NativeUnavailable("ensemble CUTLASS requires SM80+ on every selected GPU")
    if selected == "auto":
        selected = "libtorch" if unaligned or kind == "piece_transformer" or sm < 80 else "cutlass"
    if selected not in ("libtorch", "cutlass"):
        raise NativeUnavailable("inference_backend must be auto, libtorch, or cutlass")
    factor = request["rows_per_parent"]
    threads = [device["resident_threads"] for device in devices]
    if all(threads):
        parents = min((max(threads) + factor - 1) // factor, UINT32_MAX // factor)
        policy, rows = "cohort-resident-rows-v2", parents * factor
    else:
        policy, rows = "native-row-default-v2", max(native_rows, factor)
    return dict(backend=selected, policy=policy, inference_row_limit=rows)


def device_observations(devices):
    import torch
    observations = []
    try:
        for device in devices:
            major, minor = torch.cuda.get_device_capability(device)
            threads = (resident_threads(torch.cuda.get_device_properties(device))
                       if torch.cuda.is_available() else None)
            observations.append(dict(sm=major * 10 + minor, resident_threads=threads))
    except (RuntimeError, AssertionError) as exc:
        raise NativeUnavailable(f"cannot inspect requested native CUDA architecture: {exc}") from exc
    return observations


def inference_plan(contract, model, options, devices, native_rows, *, cohort=None):
    import torch

    from .build import runner_manifest
    from .rust_control import resolve_inference_plan

    manifest = model.manifest
    outputs = manifest.get("output_dim", contract.move_count)
    heads = manifest.get("ensemble_output_dims", (outputs,))
    compiled = None
    if options.runner_path is not None:
        compiled = runner_manifest(options.runner_path).get("inference_backend", "cutlass")
        if compiled not in ("cutlass", "libtorch"):
            raise NativeUnavailable("existing runner has an invalid inference backend")
    if cohort is None:
        local = observations = device_observations(devices)
    else:
        local, observations = cohort
    request = dict(requested=options.inference_backend, model_backend=model.backend,
                   dtype=manifest.get("dtype"), output_dim=outputs, devices=observations,
                   rows_per_parent=contract.move_count if 1 in heads else 1, compiled=compiled)
    plan = resolve_inference_plan(request)
    if plan is None:
        plan = _legacy_plan(request, native_rows)
    return plan, tuple(sorted({device["sm"] for device in local}))
