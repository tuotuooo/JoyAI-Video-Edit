"""Runtime CUDA kernel JIT through NVRTC + CUDA driver API (no nvcc / no Triton).

The embedded Windows-ARM64 PyTorch ships ``nvrtc64_130_0.dll`` and
``nvrtc-builtins64_134.dll`` in ``torch/lib``; the NVIDIA driver exposes
``nvcuda.dll``.  That is everything needed to compile hand-written CUDA C++
kernels at runtime and launch them on PyTorch's current stream via ctypes.
Used to fuse JoyAI's chains of tiny elementwise kernels into single passes.
"""

from __future__ import annotations

import ctypes
import os
import pathlib

import torch

_LIBS: dict[str, ctypes.CDLL] = {}


def _load() -> tuple[ctypes.CDLL, ctypes.CDLL]:
    if _LIBS:
        return _LIBS["nvrtc"], _LIBS["cuda"]
    tlib = pathlib.Path(torch.__file__).resolve().parent / "lib"
    try:
        os.add_dll_directory(str(tlib))
    except (AttributeError, OSError):
        pass
    nvrtc = ctypes.CDLL(str(tlib / "nvrtc64_130_0.dll"))
    driver = ctypes.CDLL("nvcuda.dll")
    # minimal prototypes
    nvrtc.nvrtcCreateProgram.argtypes = [
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
    nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
    nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
    nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
    driver.cuModuleLoadData.restype = ctypes.c_int
    driver.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
    driver.cuModuleGetFunction.restype = ctypes.c_int
    driver.cuLaunchKernel.argtypes = [
        ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
    driver.cuLaunchKernel.restype = ctypes.c_int
    driver.cuModuleUnload.argtypes = [ctypes.c_void_p]
    _LIBS["nvrtc"], _LIBS["cuda"] = nvrtc, driver
    return nvrtc, driver


class NvrtcModule:
    """One compiled CUDA source module (PTX JIT-compiled by the driver)."""

    def __init__(self, src: str, arch: str = "compute_121", opts: tuple[str, ...] = ("--std=c++17",)):
        nvrtc, driver = _load()
        prog = ctypes.c_void_p()
        rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"joyai_kernel.cu", 0, None, None)
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed rc={rc}")
        try:
            cargs = [f"--gpu-architecture={arch}".encode(), *[o.encode() for o in opts]]
            opt_arr = (ctypes.c_char_p * len(cargs))(*cargs)
            rc = nvrtc.nvrtcCompileProgram(prog, len(cargs), opt_arr)
            log_n = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_n))
            log = ctypes.create_string_buffer(log_n.value + 1)
            if log_n.value:
                nvrtc.nvrtcGetProgramLog(prog, log)
            if rc != 0:
                raise RuntimeError(f"NVRTC compile failed rc={rc}\n{log.value.decode(errors='replace')}")
            ptx_n = ctypes.c_size_t()
            rc = nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_n))
            if rc != 0:
                raise RuntimeError(f"nvrtcGetPTXSize failed rc={rc}")
            ptx = ctypes.create_string_buffer(ptx_n.value)
            nvrtc.nvrtcGetPTX(prog, ptx)
        finally:
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        mod = ctypes.c_void_p()
        rc = driver.cuModuleLoadData(ctypes.byref(mod), ptx.raw)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
        self._mod = mod
        self._driver = driver
        self._funcs: dict[str, ctypes.c_void_p] = {}

    def func(self, name: str) -> ctypes.c_void_p:
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            rc = self._driver.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode())
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed rc={rc}")
            self._funcs[name] = fn
        return self._funcs[name]

    def launch(self, name: str, grid, block, args, *, stream: int | None = None, shared: int = 0) -> None:
        """Launch kernel; args is a list of tensors (passed as pointers) or int/float scalars."""
        holders = []
        ptrs = []
        for a in args:
            if isinstance(a, torch.Tensor):
                holders.append(ctypes.c_void_p(a.data_ptr()))
            elif a is None:
                # 8-byte null pointer for optional device buffers
                holders.append(ctypes.c_void_p(0))
            elif isinstance(a, bool):
                holders.append(ctypes.c_int(int(a)))
            elif isinstance(a, int):
                holders.append(ctypes.c_int64(a) if not (-2**31 <= a < 2**31) else ctypes.c_int(a))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            else:
                raise TypeError(f"unsupported kernel arg {type(a)}")
            ptrs.append(ctypes.addressof(holders[-1]))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        if stream is None:
            stream = torch.cuda.current_stream().cuda_stream
        gx, gy, gz = (grid if isinstance(grid, tuple) else (grid, 1, 1))
        bx, by, bz = (block if isinstance(block, tuple) else (block, 1, 1))
        rc = self._driver.cuLaunchKernel(
            self.func(name), gx, gy, gz, bx, by, bz, shared, ctypes.c_void_p(stream), arr, None)
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed rc={rc}")
