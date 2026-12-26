"""Read-only FP32 swing rows gathered by CUDA from a pinned host allocation.

The host tensor lives with the task. The alias is a gather source only. No
conversion, caching by question, async CPU writers, or trainer data transfers.
"""
import ctypes
import numpy as np
import torch


class _CudaView:
    def __init__(self, host, address):
        self.host = host
        self.__cuda_array_interface__ = {
            "version": 2, "typestr": "<f4", "shape": tuple(host.shape),
            "strides": None, "data": (address, False),
        }


def mapped_swing(path, rows, device):
    device = torch.device(device)
    if device.type != "cuda" or rows <= 0 or path.stat().st_size != rows * 20 * 4:
        raise ValueError("Expected the verified FP32 swing table and a CUDA device")
    with torch.cuda.device(device):
        host = torch.empty((rows, 20), dtype=torch.float32, device='cpu', pin_memory=True)
        # Fill only before publishing. The task never writes to this table again.
        with path.open("rb", buffering=0) as src:
            buf = memoryview(host.numpy()).cast('B')
            pos = 0
            while pos < len(buf):
                n = src.readinto(buf[pos:])
                if not n:
                    raise OSError("Truncated swing table")
                pos += n
        if not host.is_pinned() or not np.little_endian:
            raise RuntimeError("Expected pinned little-endian FP32 storage")
        driver = ctypes.CDLL("libcuda.so.1")
        get = driver.cuMemHostGetDevicePointer_v2
        get.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        get.restype = ctypes.c_int
        address = ctypes.c_uint64()
        err = get(ctypes.byref(address), host.data_ptr(), 0)
        if err or not address.value:
            raise RuntimeError(f"Could not map pinned swing rows to CUDA ({err})")
        alias = torch.as_tensor(_CudaView(host, address.value), device=device)
        if (not alias.is_cuda or alias.data_ptr() != address.value or alias.shape != host.shape
                or alias.dtype != host.dtype or not alias.is_contiguous()):
            raise RuntimeError("Expected an unconverted CUDA alias for the host swing table")
        sample = torch.tensor([0, rows//2, rows-1], dtype=torch.long)
        if not torch.equal(alias[sample.to(device)].cpu().view(torch.int32),host[sample].view(torch.int32)):
            raise RuntimeError("Mapped swing table readback failed")
    return host, alias
