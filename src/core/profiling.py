# Copyright (c) 2026 Hyunwoo Ryu. MIT License.

import contextlib
import time

import torch


def _resolve_annotation():
    # Builds without NVTX install a stub that raises on call; probe once at import so the hot path is branch-free.
    try:
        torch.cuda.nvtx.range_push("_annotation_probe")
        torch.cuda.nvtx.range_pop()
    except Exception:
        return (lambda name: None), (lambda: None)
    return torch.cuda.nvtx.range_push, torch.cuda.nvtx.range_pop


_range_push, _range_pop = _resolve_annotation()


class SegmentTimers:
    """Paired CUDA stream-event timers settled once at `flush()`.

    Host `perf_counter()` around async GPU work misattributes kernel latency to whichever later phase
    synchronizes, while synchronizing per phase stalls throughput. Sections may nest (parents include
    children); repeated sections of one name sum within a flush window. When `enabled=False`, every
    method is a zero-overhead no-op.
    """

    def __init__(self, *, enabled: bool, device: torch.device):
        self.enabled = enabled
        self._device = device
        self._has_events = device.type == "cuda"
        self._device_spans: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        self._host_milliseconds: dict[str, float] = {}

    @contextlib.contextmanager
    def section(self, name: str):
        if not self.enabled:
            yield
            return
        if not self._has_events:
            with self.cpu_section(name):
                yield
            return
        _range_push(name)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        start_event.record(torch.cuda.current_stream(self._device))
        try:
            yield
        finally:
            end_event.record(torch.cuda.current_stream(self._device))
            _range_pop()
            self._device_spans.append((name, start_event, end_event))

    @contextlib.contextmanager
    def cpu_section(self, name: str):
        if not self.enabled:
            yield
            return
        _range_push(name)
        host_start = time.perf_counter()
        try:
            yield
        finally:
            elapsed_milliseconds = (time.perf_counter() - host_start) * 1e3
            _range_pop()
            self._host_milliseconds[name] = self._host_milliseconds.get(name, 0.0) + elapsed_milliseconds

    def flush(self) -> dict[str, float]:
        """Settle recorded spans and return `{section_name: elapsed_ms}`, then reset for the next window."""
        if not self.enabled:
            return {}
        # Wait only on recorded end events: a device-wide synchronize would drain unrelated streams.
        for _, _, end_event in self._device_spans:
            end_event.synchronize()
        milliseconds = dict(self._host_milliseconds)
        for name, start_event, end_event in self._device_spans:
            milliseconds[name] = milliseconds.get(name, 0.0) + start_event.elapsed_time(end_event)
        self._device_spans.clear()
        self._host_milliseconds.clear()
        return milliseconds
