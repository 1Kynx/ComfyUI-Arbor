"""CPU image storage for large region redraws."""

import logging
import math
import mmap
import os
import shutil
import stat
import tempfile

import torch


log = logging.getLogger("Arbor")
_GIB = 1024 ** 3
_WRITE_BYTES = 32 * 1024 ** 2
_MAP_MIN_BYTES = 128 * 1024 ** 2


def _windows_available_commit():
    """Limit Windows currently reports for additional commit by this process, in bytes."""
    import ctypes
    from ctypes import wintypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD),
                    ("total_phys", ctypes.c_uint64), ("avail_phys", ctypes.c_uint64),
                    ("total_page_file", ctypes.c_uint64), ("avail_page_file", ctypes.c_uint64),
                    ("total_virtual", ctypes.c_uint64), ("avail_virtual", ctypes.c_uint64),
                    ("avail_extended_virtual", ctypes.c_uint64)]

    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [ctypes.POINTER(MemoryStatus)]
    query.restype = wintypes.BOOL
    if not query(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    return status.avail_page_file


def windows_anonymous_frames(shape, dtype, *, reserve_bytes=0):
    """Allocate a Windows paging-file-backed tensor outside the CPU heap.

    This mapping needs commit for the entire tensor. Its storage and all derived views own
    the mapping through torch.frombuffer. The Windows call can still fail after the check.
    """
    if os.name != "nt":
        raise RuntimeError("anonymous Windows frame storage requires Windows")
    count = math.prod(shape)
    if count == 0:
        return torch.empty(shape, dtype=dtype, device="cpu")
    size = count * dtype.itemsize
    try:
        available = _windows_available_commit()
    except OSError as exc:
        raise MemoryError(f"Cannot query Windows commit for a {size / _GIB:.2f} GiB video canvas: {exc}") from exc
    reserve = max(0, reserve_bytes)
    if available < size + reserve:
        raise MemoryError(f"Windows video canvas needs {size / _GIB:.2f} GiB of commit "
                          f"with {reserve / _GIB:.2f} GiB reserved; {available / _GIB:.2f} GiB available")
    try:
        mapping = mmap.mmap(-1, size, access=mmap.ACCESS_WRITE)
    except (OSError, MemoryError, OverflowError) as exc:
        raise MemoryError(f"Windows could not map a {size / _GIB:.2f} GiB video canvas "
                          f"({available / _GIB:.2f} GiB commit available at check): {exc}") from exc
    return torch.frombuffer(mapping, dtype=dtype, count=count).reshape(shape)


def _write_views(block):
    """Preserve row-major order and bound any copy needed to obtain writable bytes."""
    if (block.nbytes <= _WRITE_BYTES or block.ndim == 0 or
            (block.is_contiguous() and not block.is_conj() and not block.is_neg())):
        yield block
        return
    item_bytes = block.nbytes // len(block)
    if item_bytes <= _WRITE_BYTES:
        yield from block.split(_WRITE_BYTES // item_bytes)
    else:
        # A single colour plane can span an entire video. Descend to frames or rows.
        for plane in block:
            yield from _write_views(plane)


def _reserve_windows_mapping(file, size):
    """Reserve disk space before touching a large local temporary mapping.

    The file is private and delete-on-close. Leave this view untouched while
    filling the file via short-lived windows. Never rely on extending a sparse
    file to reserve storage.
    """
    import ctypes
    import msvcrt
    from ctypes import wintypes

    if os.fstat(file.fileno()).st_file_attributes & (stat.FILE_ATTRIBUTE_SPARSE_FILE | stat.FILE_ATTRIBUTE_COMPRESSED):
        return None
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    drive_type = kernel.GetDriveTypeW
    drive_type.argtypes = [wintypes.LPCWSTR]
    drive_type.restype = wintypes.UINT
    if drive_type(os.path.splitdrive(os.path.abspath(file.name))[0] + os.sep) != 3:  # DRIVE_FIXED
        return None
    allocate = kernel.SetFileInformationByHandle
    allocate.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    allocate.restype = wintypes.BOOL
    allocation = ctypes.c_int64(size)
    handle = msvcrt.get_osfhandle(file.fileno())
    if not allocate(handle, 5, ctypes.byref(allocation), ctypes.sizeof(allocation)):  # FileAllocationInfo
        return None
    return mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)


def _write_mapped(file, offset, data):
    """Keep only the current write window in the process working set."""
    if not data.numel():
        return offset
    for part in data.split(max(1, _WRITE_BYTES // data.element_size())):
        # Windows view offsets must be allocation-granularity aligned. A frame
        # boundary need not be, so skip the prefix in the destination view.
        prefix = offset % mmap.ALLOCATIONGRANULARITY
        with mmap.mmap(file.fileno(), prefix + part.nbytes, access=mmap.ACCESS_WRITE,
                       offset=offset - prefix) as window:
            torch.frombuffer(window, dtype=part.dtype, offset=prefix).copy_(part)
        offset += part.nbytes
    return offset


def mapped_frame_chunks(shape, dtype, make_chunks, directory, *, reserve_bytes=0, check_interrupt=None):
    """Write batches of CPU images to a shared mapping, or return None on a storage failure.

    The shared mapping is owned by the tensor's storage, including any later views.
    TemporaryFile unlinks or marks the file delete-on-close, also on process exit.
    """
    count = math.prod(shape)
    if not shape or not count:
        return None
    size = count * dtype.itemsize
    try:
        if shutil.disk_usage(directory).free < size + max(0, reserve_bytes) + _GIB:
            return None
        with tempfile.TemporaryFile(dir=directory, prefix="arbor-region-", buffering=0) as file:
            mapping = None
            if os.name == "nt" and size >= _MAP_MIN_BYTES:
                try:
                    mapping = _reserve_windows_mapping(file, size)
                except OSError:
                    # The normal writer can still work on unsupported filesystems.
                    file.seek(0)
            # Without a guaranteed reservation, write real data before mapping.
            # Filling a sparse mapping can cause SIGBUS if the volume fills.
            frames = offset = 0
            chunks = iter(make_chunks())
            try:
                for block in chunks:
                    if check_interrupt is not None:
                        check_interrupt()
                    if block.device.type != "cpu" or block.dtype != dtype or tuple(block.shape[1:]) != tuple(shape[1:]):
                        raise ValueError("temporary image batch has unexpected shape, dtype or device")
                    frames += len(block)
                    if frames > shape[0]:
                        raise ValueError("too many frames for temporary image storage")
                    for part in _write_views(block.detach()):
                        data = part.resolve_conj().resolve_neg().contiguous().view(-1)
                        if mapping is not None:
                            offset = _write_mapped(file, offset, data)
                            del data, part
                            continue
                        raw = memoryview(data.view(torch.uint8).numpy()).cast("B")
                        while raw:
                            written = file.write(raw[:_WRITE_BYTES])
                            if not written:
                                raise OSError("no progress writing the temporary image")
                            raw = raw[written:]
                        del data, raw, part
                    del block
            finally:
                close = getattr(chunks, "close", None)
                if close is not None:
                    close()
            if frames != shape[0]:
                raise ValueError("too few frames for temporary image storage")
            if mapping is None:
                os.fsync(file.fileno())
                mapping = mmap.mmap(file.fileno(), size, access=mmap.ACCESS_WRITE)
            return torch.frombuffer(mapping, dtype=dtype, count=count).reshape(shape)
    except (OSError, OverflowError, MemoryError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not (
            isinstance(exc, torch.OutOfMemoryError)
            or "DefaultCPUAllocator: not enough memory" in str(exc)
            or "DefaultCPUAllocator: can't allocate memory" in str(exc)
        ):
            raise
        log.warning("H3 Region Redraw: temporary image storage unavailable in %s (%s)", directory, exc)
        return None
    finally:
        # A retained cancellation traceback must not keep a partially built file
        # alive. Successful tensors own the mapping, including through slices.
        mapping = None


def mapped_frame_copy(images, directory, *, reserve_bytes=0, check_interrupt=None):
    """Copy an IMAGE losslessly into an independent, writable CPU tensor."""
    if images.device.type != "cpu" or images.layout != torch.strided or images.is_quantized or not images.numel():
        return None
    step = max(1, _WRITE_BYTES // (images.nbytes // len(images)))
    return mapped_frame_chunks(images.shape, images.dtype,
                               lambda: (images[i:i + step] for i in range(0, len(images), step)),
                               directory, reserve_bytes=reserve_bytes, check_interrupt=check_interrupt)
