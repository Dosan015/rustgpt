"""Compiles rust-cuda kernel sources with NVRTC for one architecture and prints ptxas's report
(registers, spills, shared memory). NVRTC needs no GPU, so kernels can be compile-checked on
any Linux machine, the phone (aarch64) included. Get libnvrtc from NVIDIA's wheel (no install):

    pip download --no-deps --only-binary=:all: --platform manylinux2014_aarch64 \
        --python-version 3.12 'nvidia-cuda-nvrtc==13.*' -d DL     # x86_64: manylinux2014_x86_64
    python3 -I -m zipfile -e DL/*.whl NVRTC     # libnvrtc.so.13 in NVRTC/nvidia/cu13/lib

usage (files are concatenated in order, as ops.rs does):
    python3 -I scripts/nvrtc_check.py NVRTC/nvidia/cu13/lib sm_89 \
        crates/rust-cuda/src/kernels/{common,gemm_bf16,gemm_bf16_cp,gemm_fp8}.cu
"""
import ctypes, sys
libdir, arch, files = sys.argv[1], sys.argv[2], sys.argv[3:]
lib = ctypes.CDLL(libdir + "/libnvrtc.so.13")
src = "\n".join(open(f).read() for f in files).encode()
prog = ctypes.c_void_p()
assert lib.nvrtcCreateProgram(ctypes.byref(prog), src, b"check.cu", 0, None, None) == 0
opts = [f"--gpu-architecture={arch}".encode(), b"--ptxas-options=-v"]
arr = (ctypes.c_char_p * len(opts))(*opts)
rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
n = ctypes.c_size_t()
lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
log = ctypes.create_string_buffer(n.value)
lib.nvrtcGetProgramLog(prog, log)
print(log.value.decode(errors="replace"))
if rc == 0:
    lib.nvrtcGetCUBINSize(prog, ctypes.byref(n)); print("OK cubin bytes", n.value)
else:
    print("FAILED", rc); sys.exit(1)
