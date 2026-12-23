"""Sample whole-device NVML usage and dedicated process memory on Windows."""

import ctypes as C
import statistics
import threading
import time


class Memory(C.Structure):
    _fields_ = [("total", C.c_uint64), ("free", C.c_uint64), ("used", C.c_uint64)]


class Value(C.Structure):
    _fields_ = [("status", C.c_uint32), ("value", C.c_int64)]


class Item(C.Structure):
    _fields_ = [("name", C.c_wchar_p), ("reading", Value)]


def check(rc):
    if rc:
        raise RuntimeError(hex(rc & 0xFFFFFFFF))


class Meter:
    def __init__(self):
        self.n = C.WinDLL("nvml.dll")
        check(self.n.nvmlInit_v2())
        self.h = C.c_void_p()
        check(self.n.nvmlDeviceGetHandleByIndex_v2(0, C.byref(self.h)))
        self.p = C.WinDLL("pdh.dll")
        self.query = C.c_void_p()
        self.counter = C.c_void_p()
        check(self.p.PdhOpenQueryW(None, 0, C.byref(self.query)))
        check(
            self.p.PdhAddEnglishCounterW(
                self.query,
                r"\GPU Process Memory(*)\Dedicated Usage",
                0,
                C.byref(self.counter),
            )
        )
        self.base = statistics.median(self.used() for _ in range(5))
        self.samples = []
        self.phase = "load"
        self.done = threading.Event()
        self.err = None

    def used(self):
        mem = Memory()
        check(self.n.nvmlDeviceGetMemoryInfo(self.h, C.byref(mem)))
        return mem.used / 2**20

    def dedicated(self):
        check(self.p.PdhCollectQueryData(self.query))
        sz = C.c_uint32()
        count = C.c_uint32()
        for _ in range(3):
            buf = C.create_string_buffer(sz.value) if sz.value else None
            rc = self.p.PdhGetFormattedCounterArrayW(
                self.counter, 0x400, C.byref(sz), C.byref(count), buf
            )
            if (rc & 0xFFFFFFFF) == 0x800007D2:
                continue
            check(rc)
            items = C.cast(buf, C.POINTER(Item))
            return {
                items[i].name: items[i].reading.value / 2**20
                for i in range(count.value)
                if items[i].reading.status < 2
            }
        raise RuntimeError("PDH array changed repeatedly")

    def start(self, pid):
        self.prefix = f"pid_{pid}_"
        self.zero = time.monotonic()
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def loop(self):
        try:
            while not self.done.is_set():
                proc = sum(
                    v for k, v in self.dedicated().items() if k.startswith(self.prefix)
                )
                self.samples.append(
                    (
                        round(time.monotonic() - self.zero, 3),
                        self.phase,
                        round(self.used(), 2),
                        round(proc, 2),
                    )
                )
                self.done.wait(0.10)
        except (RuntimeError, OSError, ValueError, C.ArgumentError) as exc:
            self.err = exc

    def finish(self):
        time.sleep(0.22)
        self.done.set()
        self.worker.join()
        check(self.p.PdhCloseQuery(self.query))
        check(self.n.nvmlShutdown())
        if self.err:
            raise self.err
        return {
            "baseline_mib": self.base,
            "columns": ["t_s", "phase", "device_mib", "dedicated_mib"],
            "samples": self.samples,
        }
