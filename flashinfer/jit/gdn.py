"""
Copyright (c) 2026 by Mars Integrated Circuits (Shanghai) Co., Ltd.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0
"""

import itertools
from pathlib import Path

import jinja2

from . import env as jit_env
from .core import JitSpec, gen_jit_spec
from .utils import write_if_different

GDN_PREFILL_URI = "gdn_prefill"
GDN_DECODE_URI = "gdn_decode"


def _extern_template_decl(
    dtype: str,
    is_gva: bool,
    needs_beta: bool,
    needs_alpha: bool,
    init_state: bool,
    enable_checkpointing: bool,
) -> str:
    bools = ", ".join(
        str(value).lower()
        for value in (
            is_gva,
            needs_beta,
            needs_alpha,
            init_state,
            enable_checkpointing,
        )
    )
    return f"""extern template cudaError_t launch_gdn_prefill<{dtype}, {bools}>(
    cudaStream_t, {dtype}*, float*, const {dtype}*, const {dtype}*, const {dtype}*,
    const float*, const float*, const float*, const int64_t*, uint8_t*, int32_t,
    int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, float, int32_t, int32_t,
    float*, const int64_t*, int32_t, bool, bool);"""


def gen_gdn_prefill_module() -> JitSpec:
    """Generate the GDN prefill JIT module."""

    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / GDN_PREFILL_URI
    gen_directory.mkdir(parents=True, exist_ok=True)

    template_path = jit_env.FLASHINFER_CSRC_DIR / "gdn_prefill_kernel_inst.jinja"
    template = jinja2.Template(template_path.read_text())

    generated_sources: list[Path] = []
    extern_declarations: list[str] = []
    dtypes = (("half", "half"), ("bf16", "__nv_bfloat16"))
    for dtype_name, dtype in dtypes:
        for values in itertools.product((False, True), repeat=5):
            is_gva, needs_beta, needs_alpha, init_state, enable_checkpointing = values
            suffix = (
                f"{dtype_name}_g{int(is_gva)}b{int(needs_beta)}a{int(needs_alpha)}"
                f"i{int(init_state)}c{int(enable_checkpointing)}"
            )
            destination = gen_directory / f"gdn_prefill_kernel_{suffix}.cu"
            write_if_different(
                destination,
                template.render(
                    dtype=dtype,
                    is_gva=str(is_gva).lower(),
                    needs_beta=str(needs_beta).lower(),
                    needs_alpha=str(needs_alpha).lower(),
                    init_state=str(init_state).lower(),
                    enable_checkpointing=str(enable_checkpointing).lower(),
                ),
            )
            generated_sources.append(destination)
            extern_declarations.append(_extern_template_decl(dtype, *values))

    extern_path = gen_directory / "gdn_prefill_extern.inc"
    write_if_different(
        extern_path,
        "#pragma once\n\nnamespace flat::htcore {\n\n"
        + "\n\n".join(extern_declarations)
        + "\n\n}  // namespace flat::htcore\n",
    )

    for filename in ("gdn_prefill.cu", "gdn_prefill_jit_binding.cu"):
        source_path = jit_env.FLASHINFER_CSRC_DIR / filename
        destination = gen_directory / filename
        write_if_different(destination, source_path.read_text())
        generated_sources.append(destination)

    return gen_jit_spec(
        GDN_PREFILL_URI,
        generated_sources,
        extra_cuda_cflags=["-std=c++20"],
    )


def gen_gdn_decode_module() -> JitSpec:
    """Generate the GDN decode and MTP JIT module."""

    gen_directory = jit_env.FLASHINFER_GEN_SRC_DIR / GDN_DECODE_URI
    gen_directory.mkdir(parents=True, exist_ok=True)
    template = jinja2.Template(
        (jit_env.FLASHINFER_CSRC_DIR / "gdn_decode_kernel_inst.jinja").read_text()
    )

    generated_sources: list[Path] = []
    extern_declarations: list[str] = []
    for dtype_name, dtype in (("half", "half"), ("bf16", "__nv_bfloat16")):
        destination = gen_directory / f"gdn_decode_kernel_{dtype_name}.cu"
        write_if_different(destination, template.render(dtype=dtype))
        generated_sources.append(destination)
        extern_declarations.append(
            f"extern template cudaError_t LaunchGdnDecode<{dtype}>("
            "cudaStream_t, GdnDecodeParams);"
        )

    write_if_different(
        gen_directory / "gdn_decode_extern.inc",
        "#pragma once\n\nnamespace flat::htcore {\n\n"
        + "\n\n".join(extern_declarations)
        + "\n\n}  // namespace flat::htcore\n",
    )
    for filename in ("gdn_decode.cu", "gdn_decode_jit_binding.cu"):
        source_path = jit_env.FLASHINFER_CSRC_DIR / filename
        destination = gen_directory / filename
        write_if_different(destination, source_path.read_text())
        generated_sources.append(destination)

    return gen_jit_spec(
        GDN_DECODE_URI,
        generated_sources,
        extra_cuda_cflags=["-std=c++20"],
    )
