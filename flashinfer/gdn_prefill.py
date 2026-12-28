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

import functools
import math
import os
from types import SimpleNamespace
from typing import Literal, Optional, Tuple, Union

import torch

from .api_logging import flashinfer_api
from .jit.gdn import gen_gdn_prefill_module
from .utils import _get_cache_buf, register_custom_op, register_fake_op

_GDN_BACKENDS = ("fi", "fla")
_fla_chunk_gated_delta_rule = None


def _resolve_gdn_prefill_backend(device: torch.device) -> str:
    backend = os.environ.get("FLASHINFER_GDN_PREFILL_BACKEND")
    if backend is None:
        props = torch.cuda.get_device_properties(device)
        # HPCC exposes CUDA-compatible capabilities: htcore1000 is 8.0,
        # htcore1500 is 8.6, and htcore1600 is 8.9. The fi-native kernel is
        # verified on htcore1000 (8.0) with fp32 state (realcard, Qwen4-MoE
        # tp=2, 2026-12-28), so route it there by default.
        return "fi" if (props.major, props.minor) >= (8, 0) else "fla"
    backend = backend.lower()
    if backend not in _GDN_BACKENDS:
        raise ValueError(
            "FLASHINFER_GDN_PREFILL_BACKEND must be one of "
            f"{_GDN_BACKENDS}, got {backend!r}"
        )
    return backend


def _get_fla_chunk_gated_delta_rule():
    global _fla_chunk_gated_delta_rule
    if _fla_chunk_gated_delta_rule is None:
        try:
            from fla.ops.gated_delta_rule import fi_chunk_gated_delta_rule
        except ImportError as error:
            raise ImportError(
                "FLA GDN prefill was selected but fla is not installed. "
                "Install the Mars flash-linear-attention wheel or set "
                "FLASHINFER_GDN_PREFILL_BACKEND=fi."
            ) from error
        _fla_chunk_gated_delta_rule = fi_chunk_gated_delta_rule
    return _fla_chunk_gated_delta_rule


@functools.cache
def get_gdn_prefill_module():
    module = gen_gdn_prefill_module().build_and_load()

    @register_custom_op(
        "flashinfer::gdn_prefill_mars",
        mutates_args=("output", "output_state", "state_checkpoints"),
    )
    def gdn_prefill(
        output: torch.Tensor,
        output_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        scale: float,
        workspace_buffer: torch.Tensor,
        state_checkpoints: Optional[torch.Tensor],
        checkpoint_cu_starts: Optional[torch.Tensor],
        checkpoint_every_n_tokens: int,
        use_qk_l2norm_in_kernel: bool,
        use_persistent: bool,
    ) -> None:
        module.gdn_prefill(
            output,
            output_state,
            q,
            k,
            v,
            cu_seqlens,
            initial_state,
            g,
            beta,
            scale,
            workspace_buffer,
            state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            use_qk_l2norm_in_kernel,
            use_persistent,
        )

    @register_fake_op("flashinfer::gdn_prefill_mars")
    def _fake_gdn_prefill(
        output: torch.Tensor,
        output_state: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        scale: float,
        workspace_buffer: torch.Tensor,
        state_checkpoints: Optional[torch.Tensor],
        checkpoint_cu_starts: Optional[torch.Tensor],
        checkpoint_every_n_tokens: int,
        use_qk_l2norm_in_kernel: bool,
        use_persistent: bool,
    ) -> None:
        del (
            output,
            output_state,
            q,
            k,
            v,
            cu_seqlens,
            initial_state,
            g,
            beta,
            scale,
            workspace_buffer,
            state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
            use_qk_l2norm_in_kernel,
            use_persistent,
        )

    return SimpleNamespace(gdn_prefill=gdn_prefill)


def _validate_checkpoint_arguments(
    state_checkpoints: Optional[torch.Tensor],
    checkpoint_cu_starts: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int,
) -> None:
    if checkpoint_every_n_tokens < 0:
        raise ValueError(
            "checkpoint_every_n_tokens must be non-negative, "
            f"got {checkpoint_every_n_tokens}"
        )
    if checkpoint_every_n_tokens > 2**31 - 1:
        raise ValueError(
            "checkpoint_every_n_tokens must fit in int32, "
            f"got {checkpoint_every_n_tokens}"
        )
    if checkpoint_every_n_tokens > 0:
        if checkpoint_every_n_tokens % 64 != 0:
            raise ValueError(
                "checkpoint_every_n_tokens must be a multiple of the chunk size "
                f"(64), got {checkpoint_every_n_tokens}"
            )
        if state_checkpoints is None or checkpoint_cu_starts is None:
            raise ValueError(
                "state_checkpoints and checkpoint_cu_starts must both be provided "
                "when checkpoint_every_n_tokens > 0"
            )
    elif state_checkpoints is not None or checkpoint_cu_starts is not None:
        raise ValueError(
            "state_checkpoints and checkpoint_cu_starts must be None "
            "when checkpoint_every_n_tokens == 0"
        )


def _validate_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    initial_state: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    output: Optional[torch.Tensor],
    output_state: Optional[torch.Tensor],
    state_checkpoints: Optional[torch.Tensor],
    checkpoint_cu_starts: Optional[torch.Tensor],
    checkpoint_every_n_tokens: int,
) -> tuple[int, int, int]:
    tensors = {"q": q, "k": k, "v": v}
    for name, tensor in tensors.items():
        if tensor.ndim != 3:
            raise ValueError(f"{name} must be 3D [T, H, D], got {tensor.ndim}D")
        if tensor.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(f"{name} must be float16 or bfloat16, got {tensor.dtype}")
        if tensor.device.type != "cuda":
            raise ValueError(f"{name} must be on a CUDA device")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")

    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise ValueError("q, k, and v must have the same dtype")
    if q.device != k.device or q.device != v.device:
        raise ValueError("q, k, and v must be on the same device")
    if q.shape[0] != k.shape[0] or q.shape[0] != v.shape[0]:
        raise ValueError("q, k, and v must have the same total sequence length")
    if q.shape[2] != 128 or k.shape[2] != 128 or v.shape[2] != 128:
        raise ValueError("GDN prefill only supports head_size=128")

    num_q_heads = q.shape[1]
    num_k_heads = k.shape[1]
    num_v_heads = v.shape[1]
    if min(num_q_heads, num_k_heads, num_v_heads) <= 0:
        raise ValueError("q, k, and v head counts must be positive")
    num_sab_heads = max(num_q_heads, num_v_heads)
    if num_q_heads >= num_v_heads:
        if num_k_heads != num_v_heads or num_q_heads % num_v_heads != 0:
            raise ValueError(
                "GQA requires num_k_heads == num_v_heads and "
                "num_q_heads divisible by num_v_heads"
            )
    elif num_k_heads != num_q_heads or num_v_heads % num_q_heads != 0:
        raise ValueError(
            "GVA requires num_k_heads == num_q_heads and "
            "num_v_heads divisible by num_q_heads"
        )

    if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int64:
        raise ValueError("cu_seqlens must be a 1D int64 tensor")
    if cu_seqlens.numel() < 2:
        raise ValueError("cu_seqlens must contain at least two elements")
    if cu_seqlens.device != q.device or not cu_seqlens.is_contiguous():
        raise ValueError("cu_seqlens must be contiguous and on the q device")
    num_seqs = cu_seqlens.numel() - 1
    state_shape = (num_seqs, num_sab_heads, 128, 128)
    output_shape = (q.shape[0], num_sab_heads, 128)

    for name, tensor in (("g", g), ("beta", beta)):
        if tensor is not None:
            if tensor.shape != (q.shape[0], num_sab_heads):
                raise ValueError(
                    f"{name} must have shape {(q.shape[0], num_sab_heads)}, "
                    f"got {tuple(tensor.shape)}"
                )
            if tensor.dtype != torch.float32:
                raise ValueError(f"{name} must be float32, got {tensor.dtype}")
            if tensor.device != q.device or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous and on the q device")

    for name, tensor in (
        ("initial_state", initial_state),
        ("output_state", output_state),
    ):
        if tensor is not None:
            if tensor.shape != state_shape:
                raise ValueError(
                    f"{name} must have shape {state_shape}, got {tuple(tensor.shape)}"
                )
            if tensor.dtype != torch.float32:
                raise ValueError(f"{name} must be float32, got {tensor.dtype}")
            if tensor.device != q.device or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous and on the q device")

    if output is not None:
        if output.shape != output_shape or output.dtype != q.dtype:
            raise ValueError(
                f"output must have shape {output_shape} and dtype {q.dtype}, "
                f"got {tuple(output.shape)} and {output.dtype}"
            )
        if output.device != q.device or not output.is_contiguous():
            raise ValueError("output must be contiguous and on the q device")

    if checkpoint_every_n_tokens > 0:
        assert state_checkpoints is not None and checkpoint_cu_starts is not None
        if (
            state_checkpoints.ndim != 4
            or state_checkpoints.shape[1:] != state_shape[1:]
        ):
            raise ValueError(
                "state_checkpoints must have shape "
                f"[*, {num_sab_heads}, 128, 128], got {tuple(state_checkpoints.shape)}"
            )
        if state_checkpoints.dtype != torch.float32:
            raise ValueError(
                f"state_checkpoints must be float32, got {state_checkpoints.dtype}"
            )
        if (
            state_checkpoints.device != q.device
            or not state_checkpoints.is_contiguous()
        ):
            raise ValueError("state_checkpoints must be contiguous and on the q device")
        if checkpoint_cu_starts.ndim != 1 or checkpoint_cu_starts.dtype != torch.int64:
            raise ValueError("checkpoint_cu_starts must be a 1D int64 tensor")
        if checkpoint_cu_starts.numel() != num_seqs + 1:
            raise ValueError(
                f"checkpoint_cu_starts must have {num_seqs + 1} elements, "
                f"got {checkpoint_cu_starts.numel()}"
            )
        if (
            checkpoint_cu_starts.device != q.device
            or not checkpoint_cu_starts.is_contiguous()
        ):
            raise ValueError(
                "checkpoint_cu_starts must be contiguous and on the q device"
            )

    return num_seqs, num_sab_heads, q.shape[0]


@flashinfer_api
def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    use_cp: Literal["auto"] | bool = "auto",
    state_indices: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Chunked Gated Delta Rule (GDN) attention for prefill.

    Implements the gated delta rule linear attention mechanism. Supports both
    GQA (grouped query attention) and GVA (grouped value attention).

    Parameters
    ----------
    q : torch.Tensor
        Queries of shape ``[total_seq_len, num_q_heads, head_size]``. Must be
        contiguous and on CUDA.
    k : torch.Tensor
        Keys of shape ``[total_seq_len, num_k_heads, head_size]``. Must be
        contiguous and on CUDA.
    v : torch.Tensor
        Values of shape ``[total_seq_len, num_v_heads, head_size]``. Must be
        contiguous and on CUDA.
    g : torch.Tensor, optional
        Forget gate (alpha) of shape ``[total_seq_len, num_sab_heads]``, where
        ``num_sab_heads = max(num_q_heads, num_v_heads)``. Must be float32.
        Defaults to all ones when ``None``.
    beta : torch.Tensor, optional
        Update gate (beta) of shape ``[total_seq_len, num_sab_heads]``. Must be
        float32. Defaults to all ones when ``None``.
    scale : float, optional
        Scale factor for the attention scores. Defaults to
        ``1 / sqrt(head_size)`` when ``None`` or ``0``.
    initial_state : torch.Tensor, optional
        Initial KV state of shape
        ``[num_seqs, num_sab_heads, head_size, head_size]`` in k-last
        ``[N, H, V, K]`` layout. Must be float32. Starts from zero state when
        ``None``.
    output_final_state : bool
        Whether to return the final state. Default: ``False``.
    cu_seqlens : torch.Tensor
        Cumulative sequence lengths of shape ``[num_seqs + 1]``. Must be a
        contiguous int64 tensor on the same CUDA device as ``q``. Required for
        variable-length sequences and must not be ``None``.
    use_qk_l2norm_in_kernel : bool
        Whether to normalize Q and K with FP32 L2 normalization in the kernel.
        Default: ``False``.
    output : torch.Tensor, optional
        Pre-allocated output tensor of shape
        ``[total_seq_len, num_o_heads, head_size]``, where
        ``num_o_heads = max(num_q_heads, num_v_heads)``. Allocated automatically
        when ``None``.
    output_state : torch.Tensor, optional
        Pre-allocated final-state tensor of shape
        ``[num_seqs, num_sab_heads, head_size, head_size]`` in k-last
        ``[N, H, V, K]`` layout. Must be float32. Allocated automatically when
        ``None``; returned only when ``output_final_state=True``.
    state_checkpoints : torch.Tensor, optional
        Pre-allocated checkpoint tensor of shape
        ``[total_checkpoints, num_sab_heads, head_size, head_size]`` in k-last
        layout. Must be float32. Required when
        ``checkpoint_every_n_tokens > 0`` and must be ``None`` otherwise.
    checkpoint_cu_starts : torch.Tensor, optional
        Cumulative checkpoint counts of shape ``[num_seqs + 1]``. Must be a
        contiguous int64 tensor on the same CUDA device as ``q``. The number of
        checkpoints for sequence ``i`` is
        ``checkpoint_cu_starts[i + 1] - checkpoint_cu_starts[i]``. Required when
        ``checkpoint_every_n_tokens > 0`` and must be ``None`` otherwise.
    checkpoint_every_n_tokens : int
        Store an intermediate state every N tokens. Must be a non-negative
        multiple of the chunk size (64). ``0`` disables checkpointing.
    use_cp : Literal["auto"] | bool, optional
        Context-parallel dispatch option from the latest upstream API. The htcore
        implementation has no context-parallel kernel: ``"auto"`` and ``False``
        use the non-CP path, while ``True`` raises ``NotImplementedError``.
    state_indices : torch.Tensor, optional
        Indexed state-pool selector from the latest upstream API. The htcore and
        FLA backends do not support indexed state pools; this must be ``None``.

    Returns
    -------
    torch.Tensor or Tuple[torch.Tensor, torch.Tensor]
        When ``output_final_state=False``, returns the output tensor of shape
        ``[total_seq_len, num_o_heads, head_size]``. Otherwise returns
        ``(output, final_state)``, where ``final_state`` has shape
        ``[num_seqs, num_sab_heads, head_size, head_size]``.

    Notes
    -----
    - Supports GQA (``num_q_heads > num_k_heads = num_v_heads``) and GVA
      (``num_v_heads > num_q_heads = num_k_heads``).
    - The final state layout is k-last ``[N, H, V, K]``.
    - By default, htcore1000 uses ``fla`` and htcore1500 or newer uses ``fi``.
      Set ``FLASHINFER_GDN_PREFILL_BACKEND`` to ``fi`` or ``fla`` to override.
    - This implementation currently supports ``head_size == 128`` only.
      Set ``FLASHINFER_GDN_PREFILL_BACKEND=fla`` to select the FLA backend.
    """

    if use_cp not in ("auto", True, False):
        raise ValueError(f'use_cp must be "auto", True, or False, got {use_cp!r}')
    if use_cp is True:
        raise NotImplementedError("use_cp=True is not supported by the htcore backend")
    if state_indices is not None:
        raise NotImplementedError(
            "state_indices is not supported by the htcore or FLA backend"
        )
    _validate_checkpoint_arguments(
        state_checkpoints, checkpoint_cu_starts, checkpoint_every_n_tokens
    )
    if scale is not None and not math.isfinite(float(scale)):
        raise ValueError(f"scale must be finite, got {scale}")
    if cu_seqlens is None:
        raise ValueError("cu_seqlens is required for varlen mode")

    backend = _resolve_gdn_prefill_backend(q.device)
    if backend == "fla":
        if state_checkpoints is not None or checkpoint_cu_starts is not None:
            raise NotImplementedError(
                "The FLA GDN prefill backend does not support state "
                "checkpoints (fla's fi_chunk_gated_delta_rule rejects the "
                "checkpoint trio). The FLA backend is auto-selected below "
                "compute capability 8.6 (e.g. X201/htcore1000). Options: set "
                "FLASHINFER_GDN_PREFILL_BACKEND=fi for the native kernel "
                "(supports checkpoints; capability >= 8.6), or avoid "
                "requesting state checkpoints."
            )
        return _get_fla_chunk_gated_delta_rule()(
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens,
            use_qk_l2norm_in_kernel,
            output,
            output_state,
            state_checkpoints,
            checkpoint_cu_starts,
            checkpoint_every_n_tokens,
        )

    # --- fi-native dtype boundary bridge ---
    # The native kernel accumulates in fp32 and validates fp32 state tensors,
    # but callers backed by bf16 state pools (--mamba-ssm-dtype bfloat16) pass
    # bf16 initial_state/output_state (the indexed branch shares one tensor
    # for both). Cast at the boundary: read-cast into fp32, run, cast the
    # final state back into the caller's buffer so pool continuity holds.
    _out_state_orig = output_state
    if initial_state is not None and initial_state.dtype != torch.float32:
        initial_state = initial_state.to(torch.float32)
    if output_state is not None and output_state.dtype != torch.float32:
        output_state = torch.empty(
            output_state.shape, dtype=torch.float32, device=output_state.device
        )

    num_seqs, num_sab_heads, total_tokens = _validate_inputs(
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens,
        output,
        output_state,
        state_checkpoints,
        checkpoint_cu_starts,
        checkpoint_every_n_tokens,
    )
    if output is None:
        output = torch.empty(
            (total_tokens, num_sab_heads, 128), dtype=q.dtype, device=q.device
        )
    if output_state is None:
        output_state = torch.empty(
            (num_seqs, num_sab_heads, 128, 128),
            dtype=torch.float32,
            device=q.device,
        )

    resolved_scale = (
        1.0 / math.sqrt(128) if scale is None or scale == 0.0 else float(scale)
    )
    sm_count = torch.cuda.get_device_properties(q.device).multi_processor_count
    num_chunk_slots = (total_tokens + 63) // 64 + num_seqs
    workspace_size = (
        256
        + num_chunk_slots * num_sab_heads * 64 * 128 * q.element_size()
        + num_chunk_slots * num_sab_heads * 128 * 128 * q.element_size()
        + num_chunk_slots * num_sab_heads * 64 * 4 * 4
    )
    workspace_size = max(workspace_size, sm_count * 128)
    workspace_bucket = 1 << (workspace_size - 1).bit_length()
    workspace_buffer = _get_cache_buf(
        f"gdn_prefill_mars_workspace_{workspace_bucket}", workspace_bucket, q.device
    )
    use_persistent = os.environ.get("FLASHINFER_GDN_PREFILL_STATIC_GRID", "0") != "1"
    get_gdn_prefill_module().gdn_prefill(
        output,
        output_state,
        q,
        k,
        v,
        cu_seqlens,
        initial_state,
        g,
        beta,
        resolved_scale,
        workspace_buffer,
        state_checkpoints,
        checkpoint_cu_starts,
        checkpoint_every_n_tokens,
        use_qk_l2norm_in_kernel,
        use_persistent,
    )

    if _out_state_orig is not None and _out_state_orig.dtype != torch.float32:
        _out_state_orig.copy_(output_state.to(_out_state_orig.dtype))
        output_state = _out_state_orig
    if output_final_state:
        return output, output_state
    return output
