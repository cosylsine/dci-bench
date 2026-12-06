#!/usr/bin/env python3
"""Exercise Qwen GDN Triton kernels on every visible GPU without model weights.

This is a kernel check, not a model/long-context/concurrent-service acceptance.
The serving worker repeats warmup in its own profiling process before KV cache.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from vllm.model_executor.layers.fla.ops import chunk_gated_delta_rule
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateDtypeCalculator
from vllm.triton_utils.allocation import set_triton_allocator

VLLM_VERSION = version("vllm")
if VLLM_VERSION == "0.17.0":
    from dci_bench.backends.vllm_gdn_worker import REPAIR_ID, WARMUP_LENGTHS, warmup_prefill
else:
    REPAIR_ID = f"vllm-{VLLM_VERSION}-upstream-gdn-warmup"
    WARMUP_LENGTHS = (16, 32, 64)

    @torch.inference_mode()
    def warmup_prefill(layer, mixed_qkv: torch.Tensor, lengths: tuple[int, ...] = WARMUP_LENGTHS) -> None:
        """Exercise GDN chunk prefill kernels across autotune BT lengths."""
        if getattr(layer, "_dci_prefill_warmed_up", False):
            return
        device, dtype = mixed_qkv.device, mixed_qkv.dtype
        key_heads = layer.num_k_heads // layer.tp_size
        value_heads = layer.num_v_heads // layer.tp_size
        _, state_dtype = layer.get_state_dtype()
        if device.type == "cuda":
            set_triton_allocator(device)
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            for length in lengths:
                q = torch.randn(1, length, key_heads, layer.head_k_dim, device=device, dtype=dtype)
                k = torch.randn_like(q)
                v = torch.randn(1, length, value_heads, layer.head_v_dim, device=device, dtype=dtype)
                g = torch.full((1, length, value_heads), -0.1, device=device, dtype=dtype)
                beta = torch.full_like(g, 0.5)
                state = torch.zeros(
                    1,
                    value_heads,
                    layer.head_v_dim,
                    layer.head_k_dim,
                    device=device,
                    dtype=state_dtype,
                )
                cu_seqlens = torch.tensor([0, length], device=device, dtype=torch.long)
                output, _ = layer.chunk_gated_delta_rule(
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                    initial_state=state,
                    output_final_state=False,
                    cu_seqlens=cu_seqlens,
                    use_qk_l2norm_in_kernel=True,
                )
                if not torch.isfinite(output).all().item():
                    raise RuntimeError(f"GDN prefill warmup produced nonfinite output: {layer.prefix}, T={length}")
                del q, k, v, g, beta, state, cu_seqlens, output
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        layer._dci_prefill_warmed_up = True

PROBE_LENGTHS = (*WARMUP_LENGTHS, 664, 2048)  # observed failing request and prefill chunk cap

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", required=True, type=Path)
    parser.add_argument("--tensor-parallel-size", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config_bytes = args.model_config.read_bytes()
    config = json.loads(config_bytes)["text_config"]
    if args.tensor_parallel_size < 1 or any(
        config[key] % args.tensor_parallel_size
        for key in ("linear_num_key_heads", "linear_num_value_heads")
    ):
        raise ValueError("GDN heads must divide evenly across tensor-parallel ranks")
    if not torch.cuda.is_available() or not torch.cuda.device_count():
        raise RuntimeError("GDN kernel probe requires a visible CUDA device")
    # Match Qwen3_5ForConditionalGenerationConfig's auto-cache resolution.
    state_dtypes = MambaStateDtypeCalculator.gated_delta_net_state_dtype(
        torch.bfloat16, "auto", config.get("mamba_ssm_dtype", "auto"))
    records = []
    for index in range(torch.cuda.device_count()):
        with torch.cuda.device(index):
            layer = SimpleNamespace(
                prefix=f"kernel-probe-gpu-{index}", tp_size=args.tensor_parallel_size,
                num_k_heads=config["linear_num_key_heads"], num_v_heads=config["linear_num_value_heads"],
                head_k_dim=config["linear_key_head_dim"], head_v_dim=config["linear_value_head_dim"],
                get_state_dtype=lambda: state_dtypes,
                chunk_gated_delta_rule=chunk_gated_delta_rule,
            )
            warmup_prefill(layer, torch.empty(0, device=f"cuda:{index}", dtype=torch.bfloat16), PROBE_LENGTHS)
            records.append({"index": index, "name": torch.cuda.get_device_name(index),
                            "capability": list(torch.cuda.get_device_capability(index)), "status": "passed"})
            print(f"[gdn-kernel-probe] GPU {index}: native Triton lengths={PROBE_LENGTHS} passed", flush=True)
    record = {"status": "passed", "repair_id": REPAIR_ID, "native_triton": True,
              "model_weights_loaded": False, "model_inference_completed": False,
              "model_config_sha256": hashlib.sha256(config_bytes).hexdigest(),
              "input_dtype": str(torch.bfloat16), "ssm_state_dtype": str(state_dtypes[1]),
              "tensor_parallel_size_for_head_shapes": args.tensor_parallel_size,
              "lengths": PROBE_LENGTHS, "gpus": records}
    with args.output.open("x") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
