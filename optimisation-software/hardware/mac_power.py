"""Reads how much energy a job uses on an Apple chip, without a password.

The GPU figure covers the whole Mac, so the screen and other apps are included.
The CPU figure covers this program only. The Mac's own CPU counter is not used
because it can stand still for half a minute on the M5. The memory, storage and
power supply are left out.

The GPU library is not documented by Apple, so `available()` must be checked
first.
"""
from __future__ import annotations

import ctypes
import os
import platform
from functools import lru_cache

_UNITS = {"mJ": 1e-3, "uJ": 1e-6, "nJ": 1e-9}
_UTF8 = 0x08000100
#: ri_energy_nj in rusage_info_v6, from Apple's sys/resource.h, counted in
#: 64-bit fields.
_RUSAGE_V6, _ENERGY_FIELD, _RUSAGE_FIELDS = 6, 42, 80


@lru_cache(maxsize=1)
def _libraries():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return None
    try:
        cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/"
                         "CoreFoundation")
        report = ctypes.CDLL("/usr/lib/libIOReport.dylib")
        process = ctypes.CDLL("/usr/lib/libproc.dylib")
    except OSError:
        return None
    pointer, index = ctypes.c_void_p, ctypes.c_long
    for library, name, result, arguments in (
        (cf, "CFStringCreateWithCString", pointer,
         [pointer, ctypes.c_char_p, ctypes.c_uint32]),
        (cf, "CFStringGetCString", ctypes.c_bool,
         [pointer, ctypes.c_char_p, index, ctypes.c_uint32]),
        (cf, "CFDictionaryGetValue", pointer, [pointer, pointer]),
        (cf, "CFArrayGetCount", index, [pointer]),
        (cf, "CFArrayGetValueAtIndex", pointer, [pointer, index]),
        (cf, "CFRelease", None, [pointer]),
        (report, "IOReportCopyChannelsInGroup", pointer,
         [pointer, pointer, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]),
        (report, "IOReportCreateSubscription", pointer,
         [pointer, pointer, ctypes.POINTER(pointer), ctypes.c_uint64, pointer]),
        (report, "IOReportCreateSamples", pointer, [pointer, pointer, pointer]),
        (report, "IOReportChannelGetChannelName", pointer, [pointer]),
        (report, "IOReportChannelGetUnitLabel", pointer, [pointer]),
        (report, "IOReportSimpleGetIntegerValue", ctypes.c_int64,
         [pointer, ctypes.c_int]),
        (process, "proc_pid_rusage", ctypes.c_int,
         [ctypes.c_int, ctypes.c_int, pointer]),
    ):
        try:
            function = getattr(library, name)
        except AttributeError:
            return None
        function.restype, function.argtypes = result, arguments
    return cf, report, process


class EnergyMeter:
    """`read()` gives the joules used so far by each part. Only the
    difference between two readings means anything."""

    def __init__(self) -> None:
        found = _libraries()
        if found is None:
            raise OSError("this computer's energy counters cannot be read")
        self._cf, self._report, self._process = found
        group = self._string("Energy Model")
        channels = self._report.IOReportCopyChannelsInGroup(group, None, 0, 0, 0)
        self._cf.CFRelease(group)
        if not channels:
            raise OSError("this Mac does not share its energy counters")
        self._channels = ctypes.c_void_p()
        self._source = self._report.IOReportCreateSubscription(
            None, channels, ctypes.byref(self._channels), 0, None)
        self._cf.CFRelease(channels)
        if not self._source or not self._channels:
            raise OSError("this Mac does not share its energy counters")
        self._list = self._string("IOReportChannels")
        if not self.read():
            self.close()
            raise OSError("this Mac's energy counters have changed")

    def close(self) -> None:
        """Give the counters back. The whole Mac shares about 1,000 of these
        connections, and once they are used up no program can read its energy."""
        for reference in (self._source, self._channels, self._list):
            if reference:
                self._cf.CFRelease(reference)
        self._source = self._channels = self._list = None

    def _string(self, text: str):
        return self._cf.CFStringCreateWithCString(None, text.encode(), _UTF8)

    def _text(self, reference) -> str:
        buffer = ctypes.create_string_buffer(256)
        if not reference or not self._cf.CFStringGetCString(
                reference, buffer, len(buffer), _UTF8):
            return ""
        return buffer.value.decode("utf-8", "replace").strip()

    def channels(self) -> dict[str, float]:
        """Joules for every counter, by Apple's own name."""
        sample = self._report.IOReportCreateSamples(self._source, self._channels, None)
        if not sample:
            return {}
        try:
            rows = self._cf.CFDictionaryGetValue(sample, self._list)
            found = {}
            for number in range(self._cf.CFArrayGetCount(rows) if rows else 0):
                row = self._cf.CFArrayGetValueAtIndex(rows, number)
                unit = _UNITS.get(self._text(
                    self._report.IOReportChannelGetUnitLabel(row)))
                name = self._text(self._report.IOReportChannelGetChannelName(row))
                if unit and name:
                    found[name] = (found.get(name, 0.0) + unit *
                                   self._report.IOReportSimpleGetIntegerValue(row, 0))
            return found
        finally:
            self._cf.CFRelease(sample)

    def _own_cpu(self) -> float | None:
        fields = (ctypes.c_uint64 * _RUSAGE_FIELDS)()
        failed = self._process.proc_pid_rusage(
            os.getpid(), _RUSAGE_V6, ctypes.byref(fields))
        return None if failed else fields[_ENERGY_FIELD] * 1e-9

    def read(self) -> dict[str, float]:
        gpu, cpu = self.channels().get("GPU Energy"), self._own_cpu()
        return {} if gpu is None or cpu is None else {"cpu": cpu, "gpu": gpu}


def available() -> bool:
    try:
        EnergyMeter().close()
    except OSError:
        return False
    return True
