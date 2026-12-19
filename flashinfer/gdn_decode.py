"""
Copyright (c) 2025 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

"""
Gated Delta Rule Decode - API Layer
====================================

This file provides the public API for gated delta rule decode operations.
Kernel implementations are accessed through the C++ bindings in this module.

Three APIs are provided:
- gated_delta_rule_decode_pretranspose: V-major state layout [B, HV, V, K], T=1
- gated_delta_rule_decode: K-major state layout [B, HV, K, V], T=1
- gated_delta_rule_mtp: Multi-token processing (T > 1) for speculative decoding
"""

import functools
import math
from types import SimpleNamespace
from typing import Optional, Tuple

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .api_logging import flashinfer_api
from .jit.core import logger
from .jit.gdn import gen_gdn_decode_module

# ============================================================================
# C++ binding and runtime support
# ============================================================================


_gdn_decode_module = None


def get_gdn_decode_module():
    global _gdn_decode_module
    if _gdn_decode_module is not None:
        return _gdn_decode_module

    module = gen_gdn_decode_module().build_and_load()

    @torch.library.custom_op(
        "flashinfer::gdn_decode",
        mutates_args=("output", "state", "intermediate_states"),
    )
    def gdn_decode(
        output: torch.Tensor,
        state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a_log: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        beta_input: torch.Tensor,
        input_state_indices: Optional[torch.Tensor],
        output_state_indices: Optional[torch.Tensor],
        intermediate_states: Optional[torch.Tensor],
        ssm_state_indices: Optional[torch.Tensor],
        scale: float,
        use_qk_l2norm: bool,
        disable_state_update: bool,
        state_is_k_major: bool,
    ) -> None:
        module.gdn_decode(
            output,
            state,
            q,
            k,
            v,
            a_log,
            a,
            dt_bias,
            beta_input,
            input_state_indices,
            output_state_indices,
            intermediate_states,
            ssm_state_indices,
            scale,
            use_qk_l2norm,
            disable_state_update,
            state_is_k_major,
        )

    @torch.library.register_fake("flashinfer::gdn_decode")
    def _fake_gdn_decode(
        output: torch.Tensor,
        state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a_log: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        beta_input: torch.Tensor,
        input_state_indices: Optional[torch.Tensor],
        output_state_indices: Optional[torch.Tensor],
        intermediate_states: Optional[torch.Tensor],
        ssm_state_indices: Optional[torch.Tensor],
        scale: float,
        use_qk_l2norm: bool,
        disable_state_update: bool,
        state_is_k_major: bool,
    ) -> None:
        del (
            output,
            state,
            q,
            k,
            v,
            a_log,
            a,
            dt_bias,
            beta_input,
            input_state_indices,
            output_state_indices,
            intermediate_states,
            ssm_state_indices,
            scale,
            use_qk_l2norm,
            disable_state_update,
            state_is_k_major,
        )

    _gdn_decode_module = SimpleNamespace(
        gdn_decode=gdn_decode, gdn_decode_eager=module.gdn_decode
    )
    return _gdn_decode_module


def _validate_copy_target(tensor: torch.Tensor, name: str) -> None:
    # Fail before the kernel call can advance the state. These targets cannot
    # accept the later copy_ used for layout or output-dtype adaptation.
    if tensor.is_inference() and not torch.is_inference_mode_enabled():
        raise RuntimeError(f"{name} cannot be copied outside inference mode")
    if torch.is_grad_enabled() and tensor.requires_grad:
        base = tensor._base
        if tensor.is_leaf or (base is not None and base.is_leaf and base.requires_grad):
            raise RuntimeError(
                f"{name} cannot be a leaf requiring grad or a view of one"
            )


def _validate_indices(
    name: str, indices: Optional[torch.Tensor], batch_size: int, device: torch.device
) -> None:
    if indices is None:
        return
    if indices.shape != (batch_size,):
        raise ValueError(f"{name} must have shape {(batch_size,)}, got {indices.shape}")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be int32 or int64, got {indices.dtype}")
    if indices.device != device or not indices.is_contiguous():
        raise ValueError(f"{name} must be contiguous and on the q device")


def _validate_common(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    output: Optional[torch.Tensor],
    input_state_indices: Optional[torch.Tensor],
    output_state_indices: Optional[torch.Tensor],
    state_is_k_major: bool,
) -> tuple[int, int, int]:
    for name, tensor in (("q", q), ("k", k), ("v", v)):
        if tensor.ndim != 4:
            raise ValueError(f"{name} must be 4D [B, T, H, D]")
        if tensor.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"{name} must be float16 or bfloat16")
        if tensor.device.type != "cuda":
            raise ValueError(f"{name} must be on a CUDA device")
        if tensor.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous in the last dimension")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    batch_size, num_tokens, num_q_heads, head_size = q.shape
    if head_size != 128 or k.shape != q.shape or v.shape[:2] != q.shape[:2]:
        raise ValueError("q and k must match and q, k, v must use head_size=128")
    num_v_heads = v.shape[2]
    if v.shape[3] != 128 or num_q_heads <= 0 or num_v_heads % num_q_heads != 0:
        raise ValueError("num_v_heads must be a positive multiple of num_q_heads")
    if state.ndim != 4 or state.shape[1:] != (num_v_heads, 128, 128):
        raise ValueError(
            f"state must have shape [pool, {num_v_heads}, 128, 128], got {state.shape}"
        )
    if state.dtype != torch.float32 or state.device != q.device:
        raise ValueError("state must be float32 and on the q device")
    if state.stride(-1) != 1:
        contiguous_dimension = "V" if state_is_k_major else "K"
        raise ValueError(
            f"state must be {contiguous_dimension}-contiguous (stride[-1] == 1)"
        )
    if input_state_indices is None and state.shape[0] != batch_size:
        raise ValueError("direct state must have one row per batch entry")
    _validate_indices(
        "initial_state_indices", input_state_indices, batch_size, q.device
    )
    _validate_indices(
        "output_state_indices", output_state_indices, batch_size, q.device
    )
    if a_log.shape != (num_v_heads,) or a_log.dtype != torch.float32:
        raise ValueError(f"A_log must be float32 with shape {(num_v_heads,)}")
    if a.shape != (batch_size, num_tokens, num_v_heads) or a.dtype != q.dtype:
        raise ValueError("a must match [B, T, HV] and q dtype")
    if b.shape != a.shape or b.dtype != q.dtype:
        raise ValueError("b must match a shape and dtype")
    if dt_bias.shape != (num_v_heads,) or dt_bias.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise ValueError("dt_bias must be bfloat16 or float32 with shape [HV]")
    for name, tensor in (
        ("state", state),
        ("A_log", a_log),
        ("a", a),
        ("b", b),
        ("dt_bias", dt_bias),
    ):
        if tensor.device != q.device:
            raise ValueError(f"{name} must be on the q device")
        if name != "state" and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if output is not None:
        expected_shape = (batch_size, num_tokens, num_v_heads, 128)
        if output.shape != expected_shape or output.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            raise ValueError(
                f"output must have shape {expected_shape} and a supported floating-point dtype"
            )
        if output.device != q.device:
            raise ValueError("output must be on the q device")
        if not output.is_contiguous():
            raise ValueError("output must be contiguous")
    return batch_size, num_tokens, num_v_heads


def _run_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    a_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float],
    output: Optional[torch.Tensor],
    use_qk_l2norm: bool,
    input_state_indices: Optional[torch.Tensor],
    output_state_indices: Optional[torch.Tensor],
    intermediate_states: Optional[torch.Tensor],
    ssm_state_indices: Optional[torch.Tensor],
    disable_state_update: bool,
    state_is_k_major: bool = False,
) -> torch.Tensor:
    # Keep the public BF16/FP32 bias contract even though the C++ binding
    # also understands FP16 bias.
    if dt_bias.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("dt_bias must be bfloat16 or float32")
    requested_state = state
    if input_state_indices is None and state.ndim == 4 and state.stride(-1) != 1:
        _validate_copy_target(state, "state")
        state = state.contiguous()
    requested_output = output
    if output is not None and output.dtype != q.dtype:
        _validate_copy_target(output, "output")
    grad_enabled = torch.is_grad_enabled()
    use_custom_op = (
        torch.compiler.is_compiling()
        or _get_current_dispatch_mode() is not None
        or torch._C._are_functorch_transforms_active()
        or any(
            type(tensor) is not torch.Tensor or (grad_enabled and tensor.requires_grad)
            for tensor in (
                q,
                k,
                v,
                state,
                a_log,
                a,
                dt_bias,
                b,
                output,
                input_state_indices,
                output_state_indices,
                intermediate_states,
                ssm_state_indices,
            )
            if tensor is not None
        )
    )
    # The binding validates tensor metadata before launching. Avoid repeating
    # those checks in Python for ordinary single-token pool inference.
    fast_pool = (
        not use_custom_op
        and not state_is_k_major
        and input_state_indices is not None
        and output_state_indices is None
        and intermediate_states is None
        and ssm_state_indices is None
        and q.ndim == 4
        and q.shape[1] == 1
        and v.ndim == 4
        and (output is None or output.dtype == q.dtype)
    )
    if fast_pool:
        batch_size, num_tokens = q.shape[:2]
        num_v_heads = v.shape[2]
    else:
        batch_size, num_tokens, num_v_heads = _validate_common(
            q,
            k,
            v,
            state,
            a_log,
            a,
            dt_bias,
            b,
            output,
            input_state_indices,
            output_state_indices,
            state_is_k_major,
        )
    resolved_scale = 1.0 / math.sqrt(128) if scale is None else float(scale)
    if not math.isfinite(resolved_scale):
        raise ValueError("scale must be finite")
    if intermediate_states is not None:
        expected_tail = (num_v_heads, 128, 128)
        if (
            intermediate_states.ndim != 5
            or intermediate_states.shape[0] < batch_size
            or intermediate_states.shape[1] < num_tokens
            or intermediate_states.shape[2:] != expected_tail
            or intermediate_states.dtype != torch.float32
            or intermediate_states.device != q.device
            or not intermediate_states.is_contiguous()
        ):
            raise ValueError(
                "intermediate_states_buffer must be contiguous float32 "
                "[>=B, >=T, HV, 128, 128] on the q device"
            )
        if intermediate_states.shape[0] > batch_size:
            # The C++ binding expects B rows; this view preserves the
            # caller's allocation and the full row/time strides.
            intermediate_states = intermediate_states[:batch_size]
    if ssm_state_indices is not None:
        if (
            ssm_state_indices.shape != (batch_size, num_tokens)
            or ssm_state_indices.dtype != torch.int32
            or ssm_state_indices.device != q.device
            or not ssm_state_indices.is_contiguous()
        ):
            raise ValueError("ssm_state_indices must be contiguous int32 [B, T]")
    if intermediate_states is not None and ssm_state_indices is not None:
        raise ValueError(
            "intermediate_states_buffer and ssm_state_indices are mutually exclusive"
        )
    if output is None or output.dtype != q.dtype:
        # Every kernel overwrites the full output, including inactive pool entries.
        output = torch.empty(
            (batch_size, num_tokens, num_v_heads, 128),
            dtype=q.dtype,
            device=q.device,
        )
    module = get_gdn_decode_module()
    # Keep the custom op visible to graph tracing and tensor dispatch modes.
    # Ordinary eager inference can call the already validated binding directly.
    if use_custom_op:
        decode = module.gdn_decode
    else:
        decode = module.gdn_decode_eager
    try:
        decode(
            output,
            state,
            q,
            k,
            v,
            a_log,
            a,
            dt_bias,
            b,
            input_state_indices,
            output_state_indices,
            intermediate_states,
            ssm_state_indices,
            resolved_scale,
            use_qk_l2norm,
            disable_state_update,
            state_is_k_major,
        )
    except Exception:
        if fast_pool:
            # Preserve public validation errors without duplicating work on
            # successful calls. Other binding/launch errors propagate unchanged.
            _validate_common(
                q,
                k,
                v,
                state,
                a_log,
                a,
                dt_bias,
                b,
                output,
                input_state_indices,
                output_state_indices,
                state_is_k_major,
            )
        raise
    if not use_custom_op:
        mutated = (output, state)
        if intermediate_states is not None:
            mutated += (intermediate_states,)
        torch.autograd.graph.increment_version(mutated)
    if state is not requested_state:
        requested_state.copy_(state)
    if requested_output is not None and requested_output is not output:
        requested_output.copy_(output)
        output = requested_output
    return output


@functools.lru_cache(maxsize=1)
def _warn_mtp_default_cached():
    logger.warning(
        "gated_delta_rule_mtp(): the 'disable_state_update' parameter currently "
        "defaults to True, but this default will change to False in a future "
        "release. Please pass disable_state_update=True or "
        "disable_state_update=False explicitly to suppress this warning."
    )


@torch.compiler.assume_constant_result
def _warn_mtp_default():
    # Resolve the tensor-independent warning while building a compiled graph;
    # the cached emitter also keeps it once-only across eager calls/recompiles.
    _warn_mtp_default_cached()


# ============================================================================
# API: Pretranspose Decode (V-major / K-last state layout)
# ============================================================================


@flashinfer_api
def gated_delta_rule_decode_pretranspose(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: Optional[torch.Tensor],
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Gated Delta Rule Decode kernel for single-token generation.

    Implements the decode phase of gated delta rule linear attention,
    processing one token at a time and updating the recurrent state.

    Parameters
    ----------
    q : torch.Tensor
        Current query of shape ``[B, 1, H, K]``.  Must be float16/bfloat16.
    k : torch.Tensor
        Current key of shape ``[B, 1, H, K]``.  Must be float16/bfloat16.
    v : torch.Tensor
        Current value of shape ``[B, 1, HV, V]``.  Must be float16/bfloat16.
    state : torch.Tensor, optional
        Current state of shape ``[B, HV, V, K]`` (v-major / K-last layout).
        Must be float32. Updated in-place. Pass ``None``
        when using ``initial_state`` / ``initial_state_indices`` instead.
    A_log : torch.Tensor
        Log decay parameter of shape ``[HV]``.  Must be float32.
    a : torch.Tensor
        Input-dependent decay of shape ``[B, 1, HV]``.  Must be
        float16/bfloat16.
    dt_bias : torch.Tensor
        Decay bias of shape ``[HV]``.  Must be bfloat16 or float32.
    b : torch.Tensor
        Update gate (beta) input of shape ``[B, 1, HV]``.  Must be
        float16/bfloat16.
    scale : float, optional
        Scale factor for queries.  If ``None``, defaults to
        ``1 / sqrt(K)``.
    output : torch.Tensor, optional
        Pre-allocated output tensor of shape ``[B, 1, HV, V]``.  Allocated
        automatically when ``None``.
    use_qk_l2norm : bool
        Whether to apply L2 normalization to q and k.  Default: ``True``.
    initial_state : torch.Tensor, optional
        State pool of shape ``[pool_size, HV, V, K]`` (K-last /
        K-contiguous, same layout as the per-batch ``state`` argument).
        When provided, the kernel gathers directly from the pool using
        ``initial_state_indices`` and writes updates back in-place,
        eliminating the caller-side gather/scatter overhead. Requires
        float32 state with K=V=128.
    initial_state_indices : torch.Tensor, optional
        Per-batch indices of shape ``[B]`` (int32 or int64) mapping each
        batch entry to its slot in ``initial_state``.  Required when
        ``initial_state`` is provided.
    output_state_indices : torch.Tensor, optional
        Per-batch indices of shape ``[B]`` (int32 or int64) specifying
        where to write the updated state for each batch entry in the pool.
        Requires ``initial_state`` to be provided.  If ``None``, the kernel
        writes the updated state back to the same slot it read from (i.e.
        ``initial_state_indices``).

        **Padding / inactive sequences**: negative read indices skip state
        access and write zero output, including pre-allocated output buffers.
        Negative write indices skip writeback while the read still runs.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(output, state_or_initial_state)`` where ``output`` has shape
        ``[B, 1, HV, V]`` and the second element is the updated state
        (mutated in place).

    Notes
    -----
    - Requires float32 state and ``K = V = 128``.
    - State layout is v-major (K-last): ``[B, HV, V, K]``.
    - State is updated in-place. Pool indexing preserves strided storage.
    - FP32 pool requests with ``T > 1`` route to :func:`gated_delta_rule_mtp`.
      Direct-state requests require ``T = 1``.
    """
    # Validate input shapes
    B, T, H, K = q.shape
    _, _, HV, V = v.shape

    use_pool = initial_state is not None
    assert use_pool == (
        initial_state_indices is not None
    ), "initial_state and initial_state_indices must be provided together"
    if output_state_indices is not None:
        assert (
            use_pool
        ), "output_state_indices can only be used with initial_state (pool mode)"
        assert output_state_indices.shape == (B,), (
            f"Expected output_state_indices shape [{B}], "
            f"got {output_state_indices.shape}"
        )
        assert output_state_indices.dtype in (torch.int32, torch.int64), (
            f"output_state_indices must be int32 or int64, "
            f"got {output_state_indices.dtype}"
        )

    if use_pool:
        pool_size = initial_state.shape[0]
        assert initial_state.shape == (pool_size, HV, V, K), (
            f"Expected initial_state shape [pool_size={pool_size}, HV={HV}, V={V}, K={K}], "
            f"got {initial_state.shape}"
        )
        assert initial_state.stride(-1) == 1, (
            "initial_state must be K-contiguous (stride[-1] == 1) for pretranspose decode, "
            f"got stride={initial_state.stride()}"
        )
    else:
        assert state is not None, "Either state or initial_state must be provided"
        # Validate state shape (K-last: [B, HV, V, K])
        assert state.shape == (
            B,
            HV,
            V,
            K,
        ), f"Expected state shape [B={B}, HV={HV}, V={V}, K={K}], got {state.shape}"

    # Only float32 state kernels are supported.
    if use_pool:
        assert (
            initial_state.dtype == torch.float32
        ), f"initial_state must be float32, got {initial_state.dtype}"
    else:
        assert state is not None, "Either state or initial_state must be provided"
        assert state.dtype == torch.float32, f"state must be float32, got {state.dtype}"

    # Route fp32 + T>1 through the MTP kernel (supports separate read/write
    # indices via output_state_indices). Direct-state (non-pool) callers must
    # still use T=1 — wrapping a per-batch state as a pool of size B is the
    # caller's responsibility if they want T>1.
    if T > 1:
        assert use_pool, (
            f"fp32 state with T={T} > 1 requires pool mode (pass initial_state "
            f"and initial_state_indices instead of state)."
        )
        out, return_state = gated_delta_rule_mtp(
            q=q,
            k=k,
            v=v,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            b=b,
            scale=scale,
            output=output,
            intermediate_states_buffer=None,
            disable_state_update=False,
            use_qk_l2norm=use_qk_l2norm,
            output_state_indices=output_state_indices,
        )
        return out, return_state

    assert T == 1, f"Decode only supports T=1, got T={T}"

    # Validate K and V constraints
    assert K == 128, f"K must be 128, got K={K}"
    assert V == 128, f"V must be 128, got V={V}"

    # Validate dtypes
    assert q.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"q must be float16/bfloat16, got {q.dtype}"
    assert A_log.dtype == torch.float32, f"A_log must be float32, got {A_log.dtype}"
    assert dt_bias.dtype in (
        torch.bfloat16,
        torch.float32,
    ), f"dt_bias must be bfloat16 or float32, got {dt_bias.dtype}"
    if use_pool:
        assert initial_state_indices.dtype in (torch.int32, torch.int64), (
            f"initial_state_indices must be int32 or int64, "
            f"got {initial_state_indices.dtype}"
        )

    # Set default scale
    if scale is None:
        scale = K**-0.5

    # Allocate output if not provided
    output_provided = output is not None
    target_dtype = output.dtype if output_provided else q.dtype

    if output is None:
        output = torch.empty((B, T, HV, V), dtype=q.dtype, device=q.device)

    # The binding accepts 4D state and preserves the original pool strides.
    if use_pool:
        h0_source = initial_state
        return_state = initial_state
    else:
        h0_source = state
        return_state = state

    # Execute kernel
    output = _run_gdn(
        q,
        k,
        v,
        h0_source,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        use_qk_l2norm,
        initial_state_indices,
        output_state_indices,
        None,
        None,
        False,
    )

    # Convert output to target dtype if needed
    if output.dtype != target_dtype:
        output = output.to(target_dtype)

    return output, return_state


# ============================================================================
# API: Nontranspose Decode (K-major state layout, recommended)
# ============================================================================


@flashinfer_api
def gated_delta_rule_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Gated Delta Rule Decode kernel (K-major layout, no transpose needed).

    Implements the decode phase of gated delta rule linear attention,
    processing one token at a time and updating the recurrent state.  This
    variant uses K-major state layout ``[B, HV, K, V]`` (no transposition).

    Parameters
    ----------
    q : torch.Tensor
        Current query of shape ``[B, 1, H, K]``.  Must be float16/bfloat16.
    k : torch.Tensor
        Current key of shape ``[B, 1, H, K]``.  Must be float16/bfloat16.
    v : torch.Tensor
        Current value of shape ``[B, 1, HV, V]``.  Must be float16/bfloat16.
    state : torch.Tensor
        Current state of shape ``[B, HV, K, V]`` (k-major layout).  Must be
        float32.  Updated in-place.
    A_log : torch.Tensor
        Log decay parameter of shape ``[HV]``.  Must be float32.
    a : torch.Tensor
        Input-dependent decay of shape ``[B, 1, HV]``.  Must be
        float16/bfloat16.
    dt_bias : torch.Tensor
        Decay bias of shape ``[HV]``.  Must be bfloat16 or float32.
    b : torch.Tensor
        Update gate (beta) input of shape ``[B, 1, HV]``.  Must be
        float16/bfloat16.
    scale : float, optional
        Scale factor for queries.  If ``None``, defaults to ``1 /
        sqrt(K)``.
    output : torch.Tensor, optional
        Pre-allocated output tensor of shape ``[B, 1, HV, V]``.  Allocated
        automatically when ``None``.
    use_qk_l2norm : bool
        Whether to apply L2 normalization to q and k.  Default: ``True``.

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(output, state)`` where ``output`` has shape ``[B, 1, HV, V]``
        and ``state`` has shape ``[B, HV, K, V]`` (updated in-place).

    Notes
    -----
    - Requires float32 state and ``K = V = 128``.
    - State is updated in-place, including non-contiguous direct states.
    - State layout is k-major: ``[B, HV, K, V]`` (no transpose needed).
    """
    # Validate input shapes
    B, T, H, K = q.shape
    assert T == 1, f"Decode only supports T=1, got T={T}"
    _, _, HV, V = v.shape

    # Validate state shape
    assert state.shape == (
        B,
        HV,
        K,
        V,
    ), f"Expected state shape [B={B}, HV={HV}, K={K}, V={V}], got {state.shape}"

    # Validate K and V constraints
    assert K == 128, f"K must be 128, got K={K}"
    assert V == 128, f"V must be 128, got V={V}"
    # Validate dtypes
    assert q.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"q must be float16/bfloat16, got {q.dtype}"
    assert state.dtype == torch.float32, f"state must be float32, got {state.dtype}"
    assert A_log.dtype == torch.float32, f"A_log must be float32, got {A_log.dtype}"
    assert dt_bias.dtype in (
        torch.bfloat16,
        torch.float32,
    ), f"dt_bias must be bfloat16 or float32, got {dt_bias.dtype}"

    # Set default scale
    if scale is None:
        scale = K**-0.5

    # Allocate output if not provided
    output_provided = output is not None
    target_dtype = output.dtype if output_provided else q.dtype

    if output is None:
        output = torch.empty((B, T, HV, V), dtype=q.dtype, device=q.device)

    # State is in K-major layout [B, HV, K, V]. The binding adapter handles
    # non-contiguous direct-state copies and writes back to the caller's tensor.
    output = _run_gdn(
        q,
        k,
        v,
        state,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        use_qk_l2norm,
        None,
        None,
        None,
        None,
        False,
        state_is_k_major=True,
    )

    # Convert output to target dtype if needed
    if output.dtype != target_dtype:
        output = output.to(target_dtype)

    return output, state


# ============================================================================
# API: MTP Decode (Multiple Token Processing, T > 1)
# ============================================================================


@flashinfer_api
def gated_delta_rule_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    disable_state_update: Optional[bool] = None,
    use_qk_l2norm: bool = True,
    output_state_indices: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Gated Delta Rule MTP kernel (Multiple Token Processing).

    Processes multiple tokens (``T > 1``) per call, typically used for
    speculative decoding verification.  Supports intermediate state caching
    for potential rollback scenarios.

    Parameters
    ----------
    q : torch.Tensor
        Query tensor of shape ``[B, T, H, K]``.
    k : torch.Tensor
        Key tensor of shape ``[B, T, H, K]``.
    v : torch.Tensor
        Value tensor of shape ``[B, T, HV, V]``.
    initial_state : torch.Tensor
        Initial state pool of shape ``[pool_size, HV, V, K]`` (K-last
        layout). **Must be float32**. The kernel reads and writes the
        original strided pool in-place without densification.
    initial_state_indices : torch.Tensor
        Read indices mapping each batch to its slot in ``initial_state``,
        shape ``[B]``. Negative entries are treated as padding — the
        kernel skips both the read and the writeback for that batch and
        output slot is set to zero, including pre-allocated output buffers.
    A_log : torch.Tensor
        Log decay parameter of shape ``[HV]``.
    a : torch.Tensor
        Input-dependent decay of shape ``[B, T, HV]``.
    dt_bias : torch.Tensor
        Decay bias of shape ``[HV]``.
    b : torch.Tensor
        Update gate input of shape ``[B, T, HV]``.
    scale : float, optional
        Scaling factor for queries.  If ``None``, uses ``1 / sqrt(K)``.
    output : torch.Tensor, optional
        Pre-allocated output tensor of shape ``[B, T, HV, V]``.
    intermediate_states_buffer : torch.Tensor, optional
        Buffer for caching intermediate states, shape ``[B, T, HV, V, K]``
        (first dim is indexed per-batch, not per-pool-slot — buffer must
        be at least ``B`` rows and contiguous; must be float32 when
        provided). When ``None``, intermediate states are not cached.
        Mutually exclusive with ``ssm_state_indices``.
    ssm_state_indices : torch.Tensor, optional
        Per-token pool scatter indices of shape ``[B, T]`` and dtype
        ``torch.int32``.  When provided, the kernel writes each intermediate
        hidden state ``h_{t+1}`` directly to
        ``initial_state[ssm_state_indices[i, t]]`` instead of accumulating
        into a dense ``intermediate_states_buffer``.  Useful for FLA-style
        speculative-decoding flows where each draft token needs its own pool
        slot.  Constraints: ``T >= 2``, ``disable_state_update=False``,
        mutually exclusive with ``intermediate_states_buffer``.
        Default: ``None``.
    disable_state_update : bool, optional
        If ``True``, the initial state is not updated.  Currently defaults
        to ``True``; pass this argument explicitly to silence the
        deprecation warning - the default will change to ``False`` in
        a future release.

        .. deprecated::
            The implicit default of ``True`` is deprecated and will change
            to ``False`` in a future release. Pass
            ``disable_state_update=True`` or ``disable_state_update=False``
            explicitly to silence the warning.
    use_qk_l2norm : bool
        Whether to apply L2 normalization to q and k.  Default: ``True``.
    output_state_indices : torch.Tensor, optional
        Write indices of shape ``[B]`` (int32 or int64) specifying the
        destination pool slot for each batch's updated state.  Defaults
        to ``initial_state_indices`` (read and write target the same
        slot).  Negative entries skip the writeback for that batch
        (the read still runs).

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        ``(output, initial_state)`` where ``output`` has shape
        ``[B, T, HV, V]`` and ``initial_state`` is the updated state
        (unchanged when ``disable_state_update=True``).

    Notes
    -----
    - Requires float32 state and ``K = V = 128``.
    - Supports ``T >= 1``; per-token pool scatter requires ``T >= 2``.
    - State layout is K-last: ``[pool_size, HV, V, K]``.
    - Optimized for speculative decoding verification scenarios.
    """
    # Handle deprecation of disable_state_update default value
    if disable_state_update is None:
        _warn_mtp_default()
        disable_state_update = True

    # Validate input shapes
    B, T, H, K = q.shape
    assert T >= 1, f"MTP requires T >= 1, got T={T}"
    assert (
        initial_state_indices is not None
    ), "initial_state_indices is required for MTP"
    _, _, HV, V = v.shape
    pool_size = initial_state.shape[0]

    # Validate state shape
    assert initial_state.shape == (
        pool_size,
        HV,
        V,
        K,
    ), f"Expected initial_state shape [pool_size={pool_size}, HV={HV}, V={V}, K={K}], got {initial_state.shape}"

    # Validate K and V constraints
    assert K == 128, f"K must be 128, got K={K}"
    assert V == 128, f"V must be 128, got V={V}"

    # Validate dtypes
    assert q.dtype in (
        torch.float16,
        torch.bfloat16,
    ), f"q must be float16/bfloat16, got {q.dtype}"
    assert (
        initial_state.dtype == torch.float32
    ), f"initial_state must be float32, got {initial_state.dtype}"
    assert A_log.dtype == torch.float32, f"A_log must be float32, got {A_log.dtype}"
    assert dt_bias.dtype in (
        torch.bfloat16,
        torch.float32,
    ), f"dt_bias must be bfloat16 or float32, got {dt_bias.dtype}"
    assert initial_state_indices.dtype in (torch.int32, torch.int64), (
        f"initial_state_indices must be int32 or int64, "
        f"got {initial_state_indices.dtype}"
    )

    # Validate output indices shape/dtype
    if output_state_indices is not None:
        assert output_state_indices.shape == (B,), (
            f"Expected output_state_indices shape [{B}], "
            f"got {output_state_indices.shape}"
        )
        assert output_state_indices.dtype in (torch.int32, torch.int64), (
            f"output_state_indices must be int32 or int64, "
            f"got {output_state_indices.dtype}"
        )

    # Set default scale
    if scale is None:
        scale = K**-0.5

    # Allocate output if not provided
    output_provided = output is not None
    target_dtype = output.dtype if output_provided else q.dtype

    if output is None:
        output = torch.empty((B, T, HV, V), dtype=q.dtype, device=q.device)

    # Pass the original 4D pool through without densification.
    h0_source = initial_state

    # Handle intermediate states. The kernel indexes the buffer by batch,
    # not by pool slot. It must have at least B rows and T steps, and be
    # contiguous so writes land in the caller-owned storage.
    cache_intermediate_states = intermediate_states_buffer is not None
    if cache_intermediate_states:
        buffer_size = intermediate_states_buffer.shape[0]
        cache_steps = intermediate_states_buffer.shape[1]

        assert buffer_size >= B, (
            f"intermediate_states_buffer first dim ({buffer_size}) must be "
            f"at least B={B}: the kernel indexes it by batch (i_n in [0, B)), "
            f"so a smaller buffer causes out-of-bounds writes."
        )
        assert cache_steps >= T, (
            f"intermediate_states_buffer second dimension (cache_steps={cache_steps}) "
            f"must be at least T={T} to prevent out-of-bounds indexing"
        )
        assert intermediate_states_buffer.dtype == torch.float32, (
            f"intermediate_states_buffer must be float32, "
            f"got {intermediate_states_buffer.dtype}"
        )
        assert intermediate_states_buffer.is_contiguous(), (
            "intermediate_states_buffer must be contiguous so the kernel writes "
            "land in the caller-owned tensor (reshape would otherwise materialize "
            "a throwaway copy)."
        )

        intermediate_states = intermediate_states_buffer
    else:
        intermediate_states = None

    # FLA-style per-token pool scatter. When provided, the kernel writes each
    # h_{t+1} directly to initial_state[ssm_state_indices[i, t]] instead of
    # to a dense intermediate_states_buffer. same_pool semantics only — the
    # final-state writeback to initial_state_indices[i] is skipped to avoid
    # clobbering h_0 (the per-token scatter at t=T-1 already wrote h_T to
    # its assigned pool slot). Caller pre-allocates B*T fresh slots from
    # the free-list and sizes the pool for at least B*(T+1) slots.
    per_token_pool_scatter = ssm_state_indices is not None
    if per_token_pool_scatter:
        assert (
            intermediate_states_buffer is None
        ), "ssm_state_indices and intermediate_states_buffer are mutually exclusive"
        assert (
            not disable_state_update
        ), "ssm_state_indices requires state writes; disable_state_update must be False"
        assert T >= 2, f"ssm_state_indices requires T >= 2 (got T={T})"
        assert ssm_state_indices.shape == (B, T), (
            f"ssm_state_indices must have shape [B={B}, T={T}], "
            f"got {tuple(ssm_state_indices.shape)}"
        )
        assert (
            ssm_state_indices.dtype == torch.int32
        ), f"ssm_state_indices must be int32, got {ssm_state_indices.dtype}"
        assert (
            ssm_state_indices.device == q.device
        ), f"ssm_state_indices device {ssm_state_indices.device} != q device {q.device}"

    # Execute kernel. The binding writes directly to the pool and the caller's
    # intermediate buffer; no post-kernel scatter is needed.
    output = _run_gdn(
        q,
        k,
        v,
        h0_source,
        A_log,
        a,
        dt_bias,
        b,
        scale,
        output,
        use_qk_l2norm,
        initial_state_indices,
        output_state_indices,
        intermediate_states,
        ssm_state_indices,
        disable_state_update,
    )

    # Convert output to target dtype if needed
    if output.dtype != target_dtype:
        output = output.to(target_dtype)

    return output, initial_state
