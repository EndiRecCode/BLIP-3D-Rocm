"""Opt-in per-stage wall time and process-local allocator measurements."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
import json
from pathlib import Path
import time

_active = ContextVar("blip3d_runtime_reporter", default=None)


class Reporter:
    def __init__(self, cuda, emit, clock=time.monotonic):
        self.cuda, self.emit, self.clock = cuda, emit, clock

    @contextmanager
    def stage(self, name, scope):
        gpu = scope in {"gpu", "mixed"}
        self.emit(dict(stage=name, scope=scope, event="start"))
        started = self.clock()
        try:
            if gpu:
                self.cuda.synchronize()
                baseline = self.cuda.memory_allocated()
                self.cuda.reset_peak_memory_stats()
                started = self.clock()
            yield
            if gpu:
                self.cuda.synchronize()
                peaks = dict(gpu_start_allocated_bytes=baseline,
                             gpu_peak_allocated_bytes=self.cuda.max_memory_allocated(),
                             gpu_peak_reserved_bytes=self.cuda.max_memory_reserved())
            else:
                peaks = {}
        except BaseException as e:
            self.emit(dict(stage=name, scope=scope, event="failed",
                           seconds=round(self.clock()-started, 3), error_type=type(e).__name__))
            raise
        self.emit(dict(stage=name, scope=scope, event="done",
                       seconds=round(self.clock()-started, 3), **peaks))


@contextmanager
def report_to(path, cuda):
    """The CLI opts in; all existing API, benchmark and CUDA paths default to no-op."""
    if path is None:
        yield
        return

    def emit(row):
        line = json.dumps(row, ensure_ascii=False)
        # A machine-readable line survives even if the secondary log cannot be written.
        print("[stage] " + line, flush=True)
        try:
            with Path(path).open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError as exc:
            print(f"[stage] could not write stage log: {exc}", flush=True)

    token = _active.set(Reporter(cuda, emit))
    try:
        yield
    finally:
        _active.reset(token)


def stage(name, scope="gpu"):
    reporter = _active.get()
    return reporter.stage(name, scope) if reporter is not None else nullcontext()
