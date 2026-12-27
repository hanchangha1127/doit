"""Cross-check free space on Windows gfx1151 UMA with the WDDM process budget."""

import ctypes as C
import sys
import uuid
import torch

P = C.c_void_p
U = C.c_uint32


def _guid(text):
    return (C.c_ubyte * 16).from_buffer_copy(uuid.UUID(text).bytes_le)


def _invoke(obj, index, types, *args):
    addr = C.cast(obj, C.POINTER(C.POINTER(P)))[0][index]
    return C.WINFUNCTYPE(C.c_int32, P, *types)(addr)(obj, *args)


class AdapterInfo(C.Structure):
    _fields_ = [
        ("description", C.c_wchar * 128),
        ("ids", U * 4),
        ("video", C.c_size_t),
        ("system", C.c_size_t),
        ("shared", C.c_size_t),
        ("luid", C.c_uint64),
        ("flags", U),
    ]


class Budget(C.Structure):
    _fields_ = [
        ("budget", C.c_uint64),
        ("usage", C.c_uint64),
        ("available_for_reservation", C.c_uint64),
        ("reserved", C.c_uint64),
    ]


def wddm_budget():
    """IDXGIAdapter3::QueryVideoMemoryInfo for the current UMA adapter."""
    if sys.platform != "win32":
        return None
    factory = P()
    if C.windll.dxgi.CreateDXGIFactory1(
        C.byref(_guid("770aae78-f26f-4dba-a829-253c83d1b387")), C.byref(factory)
    ):
        return None
    try:
        for i in range(16):
            adapter = P()
            if _invoke(factory, 12, [U, P], i, C.byref(adapter)):
                break
            try:
                info = AdapterInfo()
                if (
                    _invoke(adapter, 10, [P], C.byref(info))
                    or info.description != torch.cuda.get_device_name()
                ):
                    continue
                v3 = P()
                if _invoke(
                    adapter,
                    0,
                    [P, P],
                    C.byref(_guid("645967a4-1392-4310-a798-8053ce3e93fd")),
                    C.byref(v3),
                ):
                    continue
                try:
                    budget = Budget()
                    if not _invoke(v3, 14, [U, U, P], 0, 0, C.byref(budget)) and budget.budget:
                        return (
                            int(budget.budget),
                            int(budget.usage),
                            int(info.video),
                            int(info.shared),
                        )
                finally:
                    _invoke(v3, 2, [])
            finally:
                _invoke(adapter, 2, [])
    finally:
        _invoke(factory, 2, [])
    return None


def headroom(stats=None):
    free, total = torch.cuda.mem_get_info()
    if sys.platform != "win32" or not torch.cuda.get_device_properties(0).gcnArchName.startswith(
        "gfx1151"
    ):
        return free, total
    details = wddm_budget()
    if not details:
        return free, total
    budget, usage, video, shared = details
    if stats is not None:
        stats.update(
            wddm_budget=budget,
            wddm_usage=usage,
            dedicated_total=video,
            shared_total=shared,
            raw_hip_free=free,
        )
    # APU HIP free space can fall by 2 GiB for a 1 GiB shared allocation.
    # Bound by both the accounting of torch-owned blocks and the WDDM OS budget.
    return max(0, min(total - torch.cuda.memory_reserved(), budget - usage)), total
