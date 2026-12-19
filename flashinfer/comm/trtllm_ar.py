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
import logging
from ctypes import c_void_p, cast, create_string_buffer
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union
from typing_extensions import deprecated

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from ..jit.comm import gen_trtllm_comm_module
from ..utils import register_custom_op
from .cuda_ipc import create_shared_buffer, cudart, free_shared_buffer

logger = logging.getLogger(__name__)


class AllReduceFusionPattern:
    # NOTE: for trtllm_allreduce_fusion
    # Basic all-reduce pattern
    kAllReduce = 0
    # All-reduce followed by residual add and RMS norm
    kARResidualRMSNorm = 1
    # The remaining upstream patterns require quantization or MoE kernels that
    # have not been ported to HPCC.
    # kARResidualRMSNormFP8Quant = 2
    # kARResidualRMSNormFP4Quant = 3
    # kARResidualRMSNormOutFP8Quant = 4
    # kARResidualRMSNormOutFP4Quant = 5
    # kMoEReductionARResidualRMSNorm = 6
    # kMoEFinalizeARResidualRMSNorm = 7
    # kARResidualRMSNormPerTokenGroupFP8PackedQuant = 8
    # kARResidualRMSNormOutPerTokenGroupFP8PackedQuant = 9
    # kARResidualRMSNormDynamicFP8Quant = 10
    # kARResidualRMSNormOutDynamicFP8Quant = 11


# QuantizationSFLayout is intentionally not exposed on HPCC until the quantized
# fusion patterns above are ported.
# class QuantizationSFLayout:
#     SWIZZLED_128x4 = 0
#     SWIZZLED_8x4 = 1
#     LINEAR = 2


def round_up(x: int, y: int) -> int:
    return ((x + y - 1) // y) * y


@functools.cache
def get_trtllm_comm_module():
    module = gen_trtllm_comm_module().build_and_load()

    @register_custom_op(
        "flashinfer::trtllm_lamport_initialize", mutates_args=["buffer"]
    )
    def trtllm_lamport_initialize(
        buffer_ptr: int, size: int, dtype: torch.dtype
    ) -> None:
        # The HPCC launcher writes the 16-bit negative-zero bit pattern, which is
        # shared by FP16 and BF16. FP32 Lamport initialization is not ported.
        if dtype not in (torch.float16, torch.bfloat16):
            raise NotImplementedError("FP32 Lamport buffers are not supported on HPCC")
        module.trtllm_lamport_initialize(buffer_ptr, size)

    @register_custom_op(
        "flashinfer::trtllm_allreduce_fusion",
        mutates_args=[
            "allreduce_in",
            "world_size",
            "world_rank",
            "token_num",
            "hidden_dim",
            "workspace_ptrs",
            "launch_with_pdl",
            "use_oneshot",
            "trigger_completion_at_end",
            "fp32_acc",
            "pattern_code",
            "allreduce_out",
            "residual_in",
            "residual_out",
            "norm_out",
            # Quantized output arguments are retained in the Python API below,
            # but are not forwarded to the HPCC launcher.
            # "quant_out",
            # "scale_out",
            "rms_gamma",
            "rms_eps",
            # "scale_factor",
            # "layout_code",
            # "block_quant_group_size",
        ],
    )
    def trtllm_allreduce_fusion(
        allreduce_in: torch.Tensor,
        world_size: int,
        world_rank: int,
        token_num: int,
        hidden_dim: int,
        workspace_ptrs: torch.Tensor,
        launch_with_pdl: bool,
        use_oneshot: bool,
        trigger_completion_at_end: bool,
        fp32_acc: bool,
        pattern_code: AllReduceFusionPattern,
        allreduce_out: Optional[torch.Tensor],
        residual_in: Optional[torch.Tensor],
        residual_out: Optional[torch.Tensor],
        norm_out: Optional[torch.Tensor],
        quant_out: Optional[torch.Tensor],
        scale_out: Optional[torch.Tensor],
        rms_gamma: Optional[torch.Tensor],
        rms_eps: Optional[float],
        scale_factor: Optional[Union[torch.Tensor, float]],
        layout_code: Optional[int],
        block_quant_group_size: Optional[int] = None,
        weight_bias: Optional[float] = None,
    ) -> None:
        if quant_out is not None or scale_out is not None:
            raise NotImplementedError(
                "quantized all-reduce fusion is not supported on HPCC"
            )
        if scale_factor is not None or layout_code is not None:
            raise NotImplementedError(
                "quantized all-reduce fusion is not supported on HPCC"
            )
        if block_quant_group_size not in (None, 0):
            raise NotImplementedError("block quantization is not supported on HPCC")
        if weight_bias not in (None, 0.0):
            raise NotImplementedError("RMSNorm weight bias is not supported on HPCC")

        module.trtllm_allreduce_fusion(
            allreduce_in,
            world_size,
            world_rank,
            token_num,
            hidden_dim,
            workspace_ptrs,
            launch_with_pdl,
            use_oneshot,
            trigger_completion_at_end,
            fp32_acc,
            pattern_code,
            allreduce_out,
            residual_in,
            residual_out,
            norm_out,
            # quant_out,
            # scale_out,
            rms_gamma,
            rms_eps,
            # scale_factor,
            # layout_code,
            # block_quant_group_size,
            # weight_bias,
        )

    # Upstream also registers trtllm_custom_all_reduce and the MoE fusion
    # launchers here. Those source files are not part of this HPCC port.
    return SimpleNamespace(
        trtllm_lamport_initialize=trtllm_lamport_initialize,
        trtllm_allreduce_fusion=trtllm_allreduce_fusion,
    )


# NOTE(Yingyi): The customAllReduce and allReduceFusion require different buffer
# sizes since allreduceFusion kernels are an improved implementation.
OneShotMaxToken = 128

_symm_workspace_refs: dict[int, list[object]] = {}

BarrierFlagCount = 256

MAX_COMM_SIZE = 2147483647 & ~((1 << 21) - 1)  # MAX_INT32 rounded down to 2MB


def _initialize_allreduce_fusion_protocol(
    ipc_handles: List[List[int]],
    tp_rank: int,
    flag_size: int,
    lamport_buffer_size: int,
    lamport_comm_size: int,
    use_fp32_lamport: bool,
    control_flag_ptr: int,
) -> None:
    cudart.cudaMemset(c_void_p(ipc_handles[1][tp_rank]), 0, flag_size)

    lamport_dtype = torch.float32 if use_fp32_lamport else torch.float16
    aligned_size = round_up(lamport_buffer_size, 16)
    trtllm_lamport_initialize(
        ipc_handles[2][tp_rank],
        aligned_size // (4 if use_fp32_lamport else 2),
        lamport_dtype,
    )

    cudart.cudaMemset(c_void_p(control_flag_ptr), 0, 5 * 4)
    lamport_comm_size_bytes = create_string_buffer(
        lamport_comm_size.to_bytes(4, byteorder="little"), 4
    )
    cudart.cudaMemcpy(
        c_void_p(control_flag_ptr + 3 * 4), cast(lamport_comm_size_bytes, c_void_p), 4
    )


@deprecated(
    "use the unified API allreduce.py instead. It will internally call "
    "trtllm_create_ipc_workspace_for_all_reduce_fusion."
)
def trtllm_create_ipc_workspace_for_all_reduce_fusion(
    tp_rank: int,
    tp_size: int,
    max_token_num: int,
    hidden_dim,
    use_fp32_lamport: bool = False,
    group: Optional[ProcessGroup] = None,
    create_metadata: bool = False,
    comm_backend: Optional[object] = None,
    use_symm_dev_mem: bool = False,
) -> Union[
    Tuple[List[List[int]], torch.Tensor],
    Tuple[List[List[int]], torch.Tensor, dict],
]:
    """
    Parameters:
    - tp_rank: the rank of the current process.
    - tp_size: the size of the process group.
    - max_token_num: the maximum number of tokens in a sequence.
    - hidden_dim: the dimension of the hidden states.
    - use_fp32_lamport: if True, we will use fp32 datatype in allreduce fusion.
    - group: the process group to use.
    - create_metadata: if True, return metadata dict as third element (default: False).
    - comm_backend: the communication backend to use.
    - use_symm_dev_mem: if True, we will use symmetric device memory for the workspace.

    Returns:
    - If create_metadata=False: (ipc_handles, workspace_tensor)
    - If create_metadata=True: (ipc_handles, workspace_tensor, metadata)

    Note:
    We would init 3 IPC buffers for trtllm_custom_all_reduce_fusion.
    They are sized as follows:
    [buffer_size, flag_size, lamport_buffer_size * 3]
    where:
    - buffer_size: tp_size * max_token_num * hidden_dim * sizeof(half)
    - flag_size: tp_size * BarrierFlagCount * sizeof(int)
    - lamport_buffer_size: tp_size * max_token_num * hidden_dim * sizeof(half)
      where sizeof(elem) = 2 (fp16/bf16) or 4 (fp32 when use_fp32_lamport=True)
    The workspace is passed as workspace field in AllReduceFusionParams.

    We use tp_size and world_size here interchangeably (allReduceFusion).

    Reference: trtllm,
    cpp/tensorrt_llm/kernels/communicationKernels/allReduceWorkspace.cu,
    Workspace init
    """
    if tp_size not in (2, 4):
        raise ValueError("tp_size must be 2 or 4 on HPCC")
    if tp_rank < 0 or tp_rank >= tp_size:
        raise ValueError("tp_rank must be in [0, tp_size)")
    if max_token_num <= 0 or hidden_dim <= 0:
        raise ValueError("max_token_num and hidden_dim must be positive")

    # The upstream SymmDeviceMemory/MNNVL allocation branch is not ported.
    if comm_backend is not None or use_symm_dev_mem:
        raise NotImplementedError("symmetric device memory is not supported on HPCC")
    if use_fp32_lamport:
        raise NotImplementedError("FP32 Lamport buffers are not supported on HPCC")
    if group is None:
        group = dist.group.WORLD

    buffer_size = tp_size * max_token_num * hidden_dim * 2
    flag_size = tp_size * BarrierFlagCount * 4
    # lamport_comm_size = tp_size * max(max_token_num, OneShotMaxToken) * hidden_dim * 2
    # enable larger workspace for cases > OneShotMaxToken
    lamport_comm_size = (
        tp_size * max_token_num * hidden_dim * 2
        if not use_fp32_lamport
        else tp_size * max_token_num * hidden_dim * 4
    )
    if lamport_comm_size > MAX_COMM_SIZE:
        logging.warning(
            "warning: lamport_comm_size %s is greater than MAX_COMM_SIZE %s, "
            "set to MAX_COMM_SIZE",
            lamport_comm_size,
            MAX_COMM_SIZE,
        )
        lamport_comm_size = MAX_COMM_SIZE

    lamport_buffer_size = lamport_comm_size * 3

    # Upstream uses _alloc_symm_buffer_bytes or SymmDeviceMemory here. HPCC uses
    # fine-grained HPCC IPC allocations to provide multi-card L2 coherency.
    ipc_handles: List[List[int]] = list()
    for size, _dtype in [
        (buffer_size, torch.float32),
        (flag_size, torch.int32),
        (lamport_buffer_size, torch.float16),
    ]:
        aligned_size = round_up(size, 16)
        ptrs = create_shared_buffer(aligned_size, group=group, fine_grained=True)
        ipc_handles.append(ptrs)

    logger.debug(
        "rank %s allocated ipc_handles: %s",
        tp_rank,
        [[hex(handle) for handle in sublist] for sublist in ipc_handles],
    )

    # initialize workspace
    workspace = list()
    # add ipc handles to workspace
    for ipc_handle in ipc_handles:
        for rank in range(tp_size):
            workspace.append(ipc_handle[rank])

    # add flags to workspace
    """
    NOTE:
    The flags are for the lamport communication states.
    atomic flag read counter: kernel_flag_ptr[0] = 0;
    non-lamport flag: kernel_flag_ptr[1] = 0;
    lamport flag: kernel_flag_ptr[2] = 0;
    lamport triple buffer offset: kernel_flag_ptr[3] = lamport_comm_size;
    lamport clear size: kernel_flag_ptr[4] = 0;
    """
    # malloc cuda memory of int32_t * 5
    flag_ptr = cudart.cudaMalloc(5 * 4)
    # initialize the lamport
    _initialize_allreduce_fusion_protocol(
        ipc_handles,
        tp_rank,
        flag_size,
        lamport_buffer_size,
        lamport_comm_size,
        use_fp32_lamport,
        flag_ptr.value,
    )
    # add flag_ptr to workspace
    workspace.append(flag_ptr.value)

    for i in range(len(workspace)):
        logger.debug("Rank %s workspace[%d] %s", tp_rank, i, hex(workspace[i]))

    # Store workspace pointers in device tensor
    workspace_tensor = torch.tensor(
        workspace, dtype=torch.int64, device=torch.device("cuda")
    )

    # Hold the control allocation until the matching destroy call. The three
    # IPC allocations are released explicitly by the HPCC destroy path.
    _symm_workspace_refs[id(ipc_handles)] = [flag_ptr.value]

    torch.cuda.synchronize()
    dist.barrier(group=group)

    if create_metadata:
        metadata = {
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "max_token_num": max_token_num,
            "hidden_dim": hidden_dim,
            "use_fp32_lamport": use_fp32_lamport,
            "buffer_size": buffer_size,
            "flag_size": flag_size,
            "lamport_comm_size": lamport_comm_size,
            "lamport_buffer_size": lamport_buffer_size,
        }
        return ipc_handles, workspace_tensor, metadata
    return ipc_handles, workspace_tensor


def trtllm_destroy_ipc_workspace_for_all_reduce_fusion(
    workspace: List[List[int]], group: Optional[ProcessGroup] = None
) -> None:
    """Destroy a workspace created by trtllm_create_ipc_workspace_for_all_reduce_fusion.

    Releases the symmetric memory references held internally. The workspace
    list should not be used after this call.

    Args:
        workspace: The ipc_handles list returned by the create function.
        group: Process group used to create the HPCC IPC allocations.
    """
    if group is None:
        group = dist.group.WORLD

    torch.cuda.synchronize()
    dist.barrier(group=group)

    refs = _symm_workspace_refs.pop(id(workspace), [])
    if refs:
        cudart.cudaFree(c_void_p(refs[0]))
    for ipc_handle in workspace:
        free_shared_buffer(ipc_handle, group=group)


def trtllm_lamport_initialize(buffer_ptr: int, size: int, dtype: torch.dtype) -> None:
    r"""Initialize a single Lamport-style buffer to negative zero.

    Parameters
    ----------
    buffer_ptr : int
        Device pointer to the buffer.
    size : int
        Number of elements in the buffer.
    dtype : torch.dtype
        Element dtype of the buffer.
    """
    get_trtllm_comm_module().trtllm_lamport_initialize(buffer_ptr, size, dtype)


# Heuristics based on all configs of trtllm_allreduce_fusion on B200.
# Empirically, the fusion pattern and fp32_acc are irrelevant to the decision.
_use_oneshot_heuristics: dict[int, int] = {
    2: 512,
    4: 64,
    # TP8 is not supported by the HPCC kernel.
    # 8: 42,
}


def _should_use_oneshot(
    token_num: int, hidden_dim: int, dtype: torch.dtype, world_size: int
) -> bool:
    comm_size_mb = (
        token_num * hidden_dim * 2 * world_size * dtype.itemsize / 1024 / 1024
    )
    return comm_size_mb <= _use_oneshot_heuristics[world_size]


def check_trtllm_allreduce_fusion_workspace_metadata(
    token_num: int,
    hidden_dim: int,
    world_size: int,
    dtype: torch.dtype,
    metadata: dict,
) -> None:
    errors = []
    required_keys = ["max_token_num", "tp_size", "hidden_dim", "use_fp32_lamport"]
    for key in required_keys:
        if key not in metadata:
            errors.append(f"Workspace metadata is missing required key: {key}")
    if errors:
        error_msg = "Workspace metadata validation failed:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(error_msg)

    # world_size must match tp_size (flag size depends on it)
    if world_size != metadata["tp_size"]:
        errors.append(
            f"world_size ({world_size}) does not match workspace tp_size "
            f"({metadata['tp_size']}). Workspace was created for "
            f"tp_size={metadata['tp_size']}."
        )

    # token_num * hidden_dim must not exceed max_token_num * hidden_dim
    if token_num * hidden_dim > metadata["max_token_num"] * metadata["hidden_dim"]:
        errors.append(
            f"token_num ({token_num}) * hidden_dim ({hidden_dim}) exceeds workspace "
            f"max_token_num ({metadata['max_token_num']}) * hidden_dim "
            f"({metadata['hidden_dim']}). This may cause Illegal Memory Access."
        )

    # use_fp32_lamport must match
    if metadata["use_fp32_lamport"] != (dtype == torch.float32):
        errors.append(
            f"use_fp32_lamport ({metadata['use_fp32_lamport']}) does not match "
            f"allreduce_in.dtype ({dtype}). Workspace was created for "
            f"use_fp32_lamport={metadata['use_fp32_lamport']}."
        )
    if errors:
        error_msg = "Workspace validation failed:\n" + "\n".join(
            f"  - {e}" for e in errors
        )
        raise ValueError(error_msg)


@deprecated(
    "use the unified API allreduce.py instead. It will internally call "
    "trtllm_allreduce_fusion."
)
def trtllm_allreduce_fusion(
    allreduce_in: torch.Tensor,
    world_size: int,
    world_rank: int,
    token_num: int,
    hidden_dim: int,
    workspace_ptrs: torch.Tensor,
    launch_with_pdl: bool,
    trigger_completion_at_end: bool,
    fp32_acc: bool,
    pattern_code: AllReduceFusionPattern,
    use_oneshot: Optional[bool],
    allreduce_out: Optional[torch.Tensor],
    residual_in: Optional[torch.Tensor],
    residual_out: Optional[torch.Tensor],
    norm_out: Optional[torch.Tensor],
    quant_out: Optional[torch.Tensor],
    scale_out: Optional[torch.Tensor],
    rms_gamma: Optional[torch.Tensor],
    rms_eps: Optional[float],
    scale_factor: Optional[Union[torch.Tensor, float]],
    layout_code: Optional[int],
    metadata: Optional[dict] = None,
    block_quant_group_size: Optional[int] = None,
    weight_bias: Optional[float] = None,
) -> None:
    """
    Parameters:
    - allreduce_in: the input tensor. [token_num, hidden_dim]
    - world_size: the size of the process group.
    - world_rank: the rank of the current process.
    - token_num: the number of tokens in the sequence.
    - hidden_dim: the dimension of the hidden states.
    - workspace_ptrs: the workspace pointers.
    - launch_with_pdl: whether to launch with pdl.
    - use_oneshot: whether to use oneshot. If None, internal heuristics will be used.
    - trigger_completion_at_end: whether to trigger completion at the end.
    - fp32_acc: whether to use fp32 accumulation.
    - pattern_code: the pattern code.
    - allreduce_out: the output tensor. [token_num, hidden_dim]
    - residual_in: the residual input tensor. [token_num, hidden_dim]
    - residual_out: the residual output tensor. [token_num, hidden_dim]
    - norm_out: the norm output tensor. [token_num, hidden_dim]
    - quant_out: the quant output tensor. Not supported on HPCC.
    - scale_out: the scale output tensor. Not supported on HPCC.
    - rms_gamma: the rms gamma tensor. [hidden_dim]
    - rms_eps: the rms epsilon value.
    - scale_factor: the quantization scale factor. Not supported on HPCC.
    - layout_code: the quantization layout code. Not supported on HPCC.
    - metadata: optional workspace metadata dict from the create function.
    - block_quant_group_size: block quantization group size. Not supported on HPCC.
    - weight_bias: bias added to rms_gamma before scaling. Only 0.0 is supported.
    """
    # Validate against workspace metadata if provided
    if metadata is not None:
        check_trtllm_allreduce_fusion_workspace_metadata(
            token_num, hidden_dim, world_size, allreduce_in.dtype, metadata
        )

    if world_size not in (2, 4):
        raise ValueError("world_size must be 2 or 4 on HPCC")
    if pattern_code not in (
        AllReduceFusionPattern.kAllReduce,
        AllReduceFusionPattern.kARResidualRMSNorm,
    ):
        raise NotImplementedError(
            "this all-reduce fusion pattern is not supported on HPCC"
        )
    if launch_with_pdl:
        raise NotImplementedError(
            "programmatic dependent launch is not supported on HPCC"
        )
    if trigger_completion_at_end:
        raise NotImplementedError("completion trigger is not supported on HPCC")
    if allreduce_in.dtype not in (torch.float16, torch.bfloat16):
        raise NotImplementedError("HPCC supports FP16 and BF16 all-reduce inputs")
    if quant_out is not None or scale_out is not None:
        raise NotImplementedError(
            "quantized all-reduce fusion is not supported on HPCC"
        )
    if scale_factor is not None or layout_code is not None:
        raise NotImplementedError(
            "quantized all-reduce fusion is not supported on HPCC"
        )
    if block_quant_group_size not in (None, 0):
        raise NotImplementedError("block quantization is not supported on HPCC")
    if weight_bias not in (None, 0.0):
        raise NotImplementedError("RMSNorm weight bias is not supported on HPCC")

    # HPCC kernels use 16-byte vector loads.
    if allreduce_in.numel() != token_num * hidden_dim:
        raise ValueError("allreduce_in.numel() must equal token_num * hidden_dim")
    if hidden_dim % (16 // allreduce_in.element_size()) != 0:
        raise ValueError("hidden_dim must be aligned to a 16-byte vector")

    if use_oneshot is None:
        use_oneshot = _should_use_oneshot(
            token_num, hidden_dim, allreduce_in.dtype, world_size
        )

    if not use_oneshot:
        assert token_num > world_size, "sequence length should be larger than tp_size"

    required_lamport_comm_size = (
        token_num * hidden_dim * 2 * world_size
        if allreduce_in.dtype != torch.float32
        else token_num * hidden_dim * 4 * world_size
    )

    if required_lamport_comm_size > MAX_COMM_SIZE and use_oneshot:
        logging.warning(
            "required_lamport_comm_size %s is greater than MAX_COMM_SIZE %s. "
            "Cannot use oneshot in this case.",
            required_lamport_comm_size,
            MAX_COMM_SIZE,
        )
        use_oneshot = False

    # Upstream converts scale_factor to an FP32 tensor here. Quantization is not
    # forwarded by the HPCC binding, so the conversion remains intentionally absent.
    get_trtllm_comm_module().trtllm_allreduce_fusion(
        allreduce_in=allreduce_in,
        world_size=world_size,
        world_rank=world_rank,
        token_num=token_num,
        hidden_dim=hidden_dim,
        workspace_ptrs=workspace_ptrs,
        launch_with_pdl=launch_with_pdl,
        use_oneshot=use_oneshot,
        trigger_completion_at_end=trigger_completion_at_end,
        fp32_acc=fp32_acc,
        pattern_code=pattern_code,
        allreduce_out=allreduce_out,
        residual_in=residual_in,
        residual_out=residual_out,
        norm_out=norm_out,
        quant_out=quant_out,
        scale_out=scale_out,
        rms_gamma=rms_gamma,
        rms_eps=rms_eps,
        weight_bias=weight_bias,
        scale_factor=scale_factor,
        layout_code=layout_code,
        block_quant_group_size=block_quant_group_size,
    )
