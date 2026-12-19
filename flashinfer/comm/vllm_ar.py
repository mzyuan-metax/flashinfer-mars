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
from types import SimpleNamespace
from typing import List

import torch

from ..jit.comm import gen_vllm_comm_module
from ..utils import register_custom_op


@functools.cache
def get_vllm_comm_module():
    module = gen_vllm_comm_module().build_and_load()

    # torch library for all
    @register_custom_op(
        "flashinfer::init_custom_ar",
        mutates_args=["ipc_ptrs", "rank_data", "rank", "full_nvlink"],
    )
    def init_custom_ar(
        ipc_ptrs: List[int], rank_data: torch.Tensor, rank: int, full_nvlink: bool
    ) -> int:
        return module.init_custom_ar(ipc_ptrs, rank_data, rank, full_nvlink)

    @register_custom_op("flashinfer::dispose", mutates_args=["fa"])
    def dispose(fa: int) -> None:
        module.dispose(fa)

    @register_custom_op(
        "flashinfer::register_buffer", mutates_args=["fa", "fake_ipc_ptrs"]
    )
    def register_buffer(fa: int, fake_ipc_ptrs: List[int]) -> None:
        return module.register_buffer(fa, fake_ipc_ptrs)

    @register_custom_op("flashinfer::meta_size", mutates_args=[])
    def meta_size() -> int:
        return module.meta_size()

    @register_custom_op(
        "flashinfer::all_reduce",
        mutates_args=["out", "reg_buffer", "reg_buffer_sz_bytes"],
    )
    def all_reduce(
        fa: int,
        inp: torch.Tensor,
        out: torch.Tensor,
        reg_buffer: int,
        reg_buffer_sz_bytes: int,
        num_ctas: int,
    ) -> None:
        module.all_reduce(fa, inp, out, reg_buffer, reg_buffer_sz_bytes, num_ctas)

    return SimpleNamespace(
        init_custom_ar=init_custom_ar,
        dispose=dispose,
        register_buffer=register_buffer,
        meta_size=meta_size,
        all_reduce=all_reduce,
    )


def init_custom_ar(
    ipc_tensors: List[int], rank_data: torch.Tensor, rank: int, full_nvlink: bool
) -> int:
    r"""Initialize the vLLM custom all-reduce backend.

    Parameters
    ----------
    ipc_tensors : list[int]
        IPC pointers to the per-rank communication buffers.
    rank_data : torch.Tensor
        Scratch tensor (one per rank) used for metadata exchange.
    rank : int
        Current rank within the all-reduce world.
    full_nvlink : bool
        ``True`` when every pair of ranks is connected via NVLink (enables
        the fully-NVLink-optimized kernel path).

    Returns
    -------
    int
        Opaque handle (``fa``) to be passed to subsequent ``vllm_ar`` calls.
    """
    return get_vllm_comm_module().init_custom_ar(
        ipc_tensors, rank_data, rank, full_nvlink
    )


def dispose(fa: int) -> None:
    r"""Release the resources held by a vLLM custom all-reduce handle.

    Parameters
    ----------
    fa : int
        Handle returned by :func:`init_custom_ar`.
    """
    get_vllm_comm_module().dispose(fa)


def all_reduce(
    fa: int,
    inp: torch.Tensor,
    out: torch.Tensor,
    reg_buffer: int,
    reg_buffer_sz_bytes: int,
    num_ctas: int,
) -> None:
    r"""Perform an out-of-place all-reduce via the vLLM custom kernel.

    Parameters
    ----------
    fa : int
        Handle returned by :func:`init_custom_ar`.
    inp : torch.Tensor
        Input tensor (rank-local contribution).
    out : torch.Tensor
        Pre-allocated output tensor (receives the reduced result).
    reg_buffer : int
        Device pointer to the registered buffer used by the kernel.
    reg_buffer_sz_bytes : int
        Size of ``reg_buffer`` in bytes.
    num_ctas : int
        Number of CTAs to launch.  Upper bound is 36; small values are
        usually enough to saturate NVLink bandwidth.
    """
    get_vllm_comm_module().all_reduce(
        fa, inp, out, reg_buffer, reg_buffer_sz_bytes, num_ctas
    )


def register_buffer(fa: int, fake_ipc_ptrs: List[int]) -> None:
    r"""Register a peer's IPC-shared buffer with the local all-reduce handle.

    Parameters
    ----------
    fa : int
        Handle returned by :func:`init_custom_ar`.
    fake_ipc_ptrs : list[int]
        Per-rank IPC pointers obtained from each peer.
    """
    return get_vllm_comm_module().register_buffer(fa, fake_ipc_ptrs)


def meta_size() -> int:
    r"""Return the size of the vLLM all-reduce metadata structure in bytes."""
    return get_vllm_comm_module().meta_size()
