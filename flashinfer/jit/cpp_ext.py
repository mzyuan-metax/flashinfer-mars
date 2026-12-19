"""
2025 - Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""

# Adapted from https://github.com/pytorch/pytorch/blob/v2.7.0/torch/utils/cpp_extension.py

import dataclasses
import importlib.util
import os
import site
import subprocess
import sys
import sysconfig
from pathlib import Path
from typing import List, Optional

import torch
from torch.utils.cpp_extension import (
    CUDA_HOME,
    _get_cuda_arch_flags,
    _get_num_workers,
)

from . import env as jit_env

@dataclasses.dataclass(frozen=True)
class HtCompileVariant:
    source: Path
    name: str
    extra_cuda_cflags: Optional[List[str]] = None


def _get_glibcxx_abi_build_flags() -> List[str]:
    glibcxx_abi_cflags = [
        "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI))
    ]
    return glibcxx_abi_cflags


def join_multiline(vs: List[str]) -> str:
    return " $\n    ".join(vs)


def _get_tvm_ffi_include_dirs() -> List[Path]:
    candidates: List[Path] = []
    env_include_dirs = os.environ.get("FLASHINFER_TVM_FFI_INCLUDE_DIRS")
    if env_include_dirs:
        candidates.extend(Path(p) for p in env_include_dirs.split(os.pathsep) if p)

    spec = importlib.util.find_spec("tvm_ffi")
    if spec is not None and spec.submodule_search_locations:
        package_dir = Path(next(iter(spec.submodule_search_locations)))
        candidates.append(package_dir / "include")
        candidates.append(package_dir / "3rdparty" / "dlpack" / "include")

    for site_dir in site.getsitepackages():
        package_dir = Path(site_dir) / "tvm_ffi"
        candidates.append(package_dir / "include")
        candidates.append(package_dir / "3rdparty" / "dlpack" / "include")

    purelib = sysconfig.get_paths().get("purelib")
    if purelib:
        package_dir = Path(purelib) / "tvm_ffi"
        candidates.append(package_dir / "include")
        candidates.append(package_dir / "3rdparty" / "dlpack" / "include")

    include_dirs: List[Path] = []
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        if (resolved / "tvm" / "ffi" / "container" / "array.h").exists() or (
            resolved / "dlpack" / "dlpack.h"
        ).exists():
            seen.add(resolved)
            include_dirs.append(resolved)
    return include_dirs


def _has_ht_arch_flags(flags: Optional[List[str]]) -> bool:
    return flags is not None and any(
        flag.startswith("--offload-arch=") for flag in flags
    )


def _get_ht_compile_variant_flags(variant: HtCompileVariant) -> List[str]:
    flags = list(variant.extra_cuda_cflags or [])
    if _has_ht_arch_flags(flags):
        return flags

    return [f"--offload-arch={variant.name}"] + flags


def generate_ninja_build_for_op(
    name: str,
    sources: List[Path],
    extra_cflags: Optional[List[str]],
    extra_cuda_cflags: Optional[List[str]],
    extra_ldflags: Optional[List[str]],
    extra_include_dirs: Optional[List[Path]],
    ht_compile_variants: Optional[List[HtCompileVariant]] = None,
) -> str:
    system_includes = [
        sysconfig.get_path("include"),
        "$cuda_home/include",
        jit_env.FLASHINFER_INCLUDE_DIR.resolve(),
        jit_env.FLASHINFER_CSRC_DIR.resolve(),
    ]
    system_includes += _get_tvm_ffi_include_dirs()
    system_includes += [p.resolve() for p in jit_env.CUTLASS_INCLUDE_DIRS]
    system_includes.append(jit_env.SPDLOG_INCLUDE_DIR.resolve())

    common_cflags = ["-DPy_LIMITED_API=0x03090000"]
    common_cflags += _get_glibcxx_abi_build_flags()
    if extra_include_dirs is not None:
        for dir in extra_include_dirs:
            common_cflags.append(f"-I{dir.resolve()}")
    for dir in system_includes:
        common_cflags.append(f"-isystem {dir}")

    cflags = [
        "$common_cflags",
        "-fPIC",
    ]
    if extra_cflags is not None:
        cflags += extra_cflags

    cuda_cflags: List[str] = []
    cc_env = os.environ.get("CC")
    if cc_env is not None:
        cuda_cflags += ["-ccbin", cc_env]
    cuda_cflags += [
        "$common_cflags",
        "--compiler-options=-fPIC",
        "--expt-relaxed-constexpr",
    ]
    cuda_cflags += _get_cuda_arch_flags(extra_cuda_cflags)
    if extra_cuda_cflags is not None:
        cuda_cflags += extra_cuda_cflags

    ldflags = [
        "-shared",
        "-L$cuda_home/lib64",
        "-lcudart",
    ]
    if extra_ldflags is not None:
        ldflags += extra_ldflags

    cxx = os.environ.get("CXX", "c++")
    cuda_home = CUDA_HOME or "/usr/local/cuda"
    nvcc = os.environ.get("PYTORCH_NVCC", "$cuda_home/bin/cucc")

    lines = [
        "ninja_required_version = 1.3",
        f"name = {name}",
        f"cuda_home = {cuda_home}",
        f"cxx = {cxx}",
        f"nvcc = {nvcc}",
        "",
        "common_cflags = " + join_multiline(common_cflags),
        "cflags = " + join_multiline(cflags),
        "post_cflags =",
        "cuda_cflags = " + join_multiline(cuda_cflags),
        "cuda_post_cflags =",
        "ldflags = " + join_multiline(ldflags),
        "",
        "rule compile",
        "  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule cuda_compile",
        "  command = $nvcc --generate-dependencies-with-compile --dependency-output $out.d $cuda_cflags -c $in -o $out $cuda_post_cflags",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule ht_compile_variant",
        "  command = $nvcc --generate-dependencies-with-compile --dependency-output $out.d $cuda_cflags $cuda_variant_cflags -c $in -o $out $cuda_post_cflags",
        "  depfile = $out.d",
        "  deps = gcc",
        "",
        "rule link",
        "  command = $cxx $in $ldflags -o $out",
        "",
    ]

    objects = []
    for source in sources:
        is_cuda = source.suffix == ".cu"
        object_suffix = ".cuda.o" if is_cuda else ".o"
        cmd = "cuda_compile" if is_cuda else "compile"
        obj_name = source.with_suffix(object_suffix).name
        obj = f"$name/{obj_name}"
        objects.append(obj)
        lines.append(f"build {obj}: {cmd} {source.resolve()}")

    if ht_compile_variants is not None:
        for variant in ht_compile_variants:
            obj_name = f"{variant.source.with_suffix('').name}.{variant.name}.cuda.o"
            obj = f"$name/{obj_name}"
            objects.append(obj)
            lines.append(f"build {obj}: ht_compile_variant {variant.source.resolve()}")
            variant_flags = _get_ht_compile_variant_flags(variant)
            lines.append("  cuda_variant_cflags = " + join_multiline(variant_flags))

    lines.append("")
    lines.append("build $name/$name.so: link " + " ".join(objects))
    lines.append("default $name/$name.so")
    lines.append("")

    return "\n".join(lines)


def run_ninja(workdir: Path, ninja_file: Path, verbose: bool) -> None:
    workdir.mkdir(parents=True, exist_ok=True)
    command = [
        "ninja",
        "-v",
        "-C",
        str(workdir.resolve()),
        "-f",
        str(ninja_file.resolve()),
    ]
    num_workers = _get_num_workers(verbose)
    if num_workers is not None:
        command += ["-j", str(num_workers)]

    sys.stdout.flush()
    sys.stderr.flush()
    try:
        subprocess.run(
            command,
            stdout=None if verbose else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(workdir.resolve()),
            check=True,
            text=True,
        )
    except subprocess.CalledProcessError as e:
        msg = "Ninja build failed."
        if e.output:
            msg += " Ninja output:\n" + e.output
        raise RuntimeError(msg) from e
