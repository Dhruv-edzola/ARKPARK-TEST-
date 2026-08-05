"""
Latency and resource instrumentation (report §5).

Supplies every measure the report needs, at two levels:

  * **Per-utterance** — a `measure()` context manager wrapped around one inference
    call, recording wall time, peak process RSS, peak CUDA memory, and GPU
    utilisation sampled during the call.
  * **Per-run** — `summarise()` turns those per-utterance records into the report
    table: mean / median / P90 / P95 / min / max latency, real-time factor,
    throughput, and cold-versus-warm inference — plus **bottleneck attribution**,
    which is the number that actually tells an engineer what to fix.

Two measurement decisions worth stating, because they are easy to get wrong:

**Cold vs warm.** The first inference after a load is not representative — lazy
CUDA context creation, kernel autotuning and cache population all land on it.
Averaging it into the mean would inflate every latency figure. So the first call
per (model, decoder) is recorded separately as the cold measurement and excluded
from the warm statistics, and both are reported.

**GPU utilisation is sampled, not integrated.** pynvml reports instantaneous
utilisation, so a short inference can be missed entirely between samples. A
background thread polls at a fixed interval for the duration of the call and we
report the mean and peak of those samples, with the sample count, so a reader can
see when a figure rests on too few observations to trust.

pynvml is optional. When it is absent — as on this dev machine — GPU utilisation
is reported as unavailable rather than silently zero, because a zero would read as
"the GPU was idle" rather than "we did not measure it".
"""

import os
import statistics
import sys
import threading
import time
from contextlib import contextmanager

from . import config

_GPU_SAMPLE_INTERVAL_SEC = 0.02

# Process-wide: which (model, decoder) pairs have already run once. Used to label
# the first call as cold. Guarded because workers may run concurrently.
_seen_warm: set[tuple[str, str]] = set()
_warm_lock = threading.Lock()

# Model load timings, recorded by the engines via record_load().
_load_times: dict[str, float] = {}


def reset() -> None:
    """Clear cold/warm and load-time state. For tests and for a fresh run."""
    with _warm_lock:
        _seen_warm.clear()
    _load_times.clear()


def record_load(key: str, seconds: float) -> None:
    """Record how long a model took to load. Called by the ASR engines."""
    _load_times[key] = round(float(seconds), 3)


def load_times() -> dict:
    return dict(_load_times)


# ── optional GPU telemetry ───────────────────────────────────────────────────
def _nvml():
    """Return an initialised pynvml module, or None when unavailable."""
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
        return pynvml
    except Exception:  # noqa: BLE001 — no driver, no GPU, or a container without access
        return None


class _GpuSampler:
    """Polls GPU utilisation in a background thread for the life of a call."""

    def __init__(self):
        self.samples: list[float] = []
        self.mem_samples: list[float] = []
        self._stop = threading.Event()
        self._thread = None
        self._nvml = _nvml()
        self.available = self._nvml is not None

    def _poll(self):
        pynvml = self._nvml
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001
            return
        while not self._stop.is_set():
            try:
                self.samples.append(float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu))
                self.mem_samples.append(
                    float(pynvml.nvmlDeviceGetMemoryInfo(handle).used) / 1e6
                )
            except Exception:  # noqa: BLE001 — transient query failure, keep sampling
                pass
            self._stop.wait(_GPU_SAMPLE_INTERVAL_SEC)

    def __enter__(self):
        if self.available:
            self._thread = threading.Thread(target=self._poll, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=1.0)
        return False

    def result(self) -> dict:
        if not self.available:
            return {"gpu_util_mean": None, "gpu_util_peak": None,
                    "gpu_util_samples": 0, "gpu_mem_used_mb": None,
                    "gpu_available": False}
        return {
            "gpu_util_mean": round(statistics.fmean(self.samples), 1) if self.samples else None,
            "gpu_util_peak": round(max(self.samples), 1) if self.samples else None,
            "gpu_util_samples": len(self.samples),
            "gpu_mem_used_mb": round(max(self.mem_samples), 1) if self.mem_samples else None,
            "gpu_available": True,
        }


def _rss_mb() -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1)


def _cuda_peak_mb(reset_stats: bool = False) -> float | None:
    """Peak CUDA allocation for this process, in MB. None when CUDA is unused.

    Deliberately checks ``sys.modules`` instead of importing torch. CUDA memory
    attributable to this process can only exist if torch is already loaded, so if it
    is not, there is nothing to measure and importing it would be pure cost — a
    couple of seconds and several hundred MB, on every call, in a function whose
    whole job is to be cheap. It also keeps the offline test suite torch-free, which
    is an enforced property (see test_no_heavy_imports.py).
    """
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    if not torch.cuda.is_available():
        return None
    if reset_stats:
        torch.cuda.reset_peak_memory_stats()
        return None
    return round(torch.cuda.max_memory_allocated() / 1e6, 1)


def _cpu_percent(interval: float | None = None) -> float | None:
    try:
        import psutil
    except ImportError:
        return None
    return psutil.cpu_percent(interval=interval)


# ── per-call measurement ─────────────────────────────────────────────────────
@contextmanager
def measure(model_key: str, decoder: str = ""):
    """Instrument one inference call.

    Yields a dict that is populated on exit, so the caller can stash it straight
    into a result row:

        with sysmetrics.measure("sravaani", "tdt") as m:
            text, conf, secs = asr.transcribe(...)
        row["resources"] = m
    """
    pair = (model_key, decoder)
    with _warm_lock:
        cold = pair not in _seen_warm
        _seen_warm.add(pair)

    out: dict = {}
    _cuda_peak_mb(reset_stats=True)     # zero the CUDA high-water mark for this call
    _cpu_percent(interval=None)         # prime psutil's delta baseline
    rss_before = _rss_mb()

    sampler = _GpuSampler()
    t0 = time.perf_counter()
    try:
        with sampler:
            yield out
    finally:
        elapsed = time.perf_counter() - t0
        out.update({
            "model": model_key,
            "decoder": decoder,
            "cold": cold,
            "inference_sec": round(elapsed, 4),
            "cpu_percent": _cpu_percent(interval=None),
            "rss_before_mb": rss_before,
            "rss_after_mb": _rss_mb(),
            "cuda_peak_mb": _cuda_peak_mb(),
        })
        out.update(sampler.result())


# ── run-level summary ────────────────────────────────────────────────────────
def _pctl(values: list[float], p: float):
    """Nearest-rank percentile, so the figure names a real observation."""
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round(p * (len(vals) - 1)))))
    return round(vals[idx], 4)


def _stat_block(values: list[float]) -> dict:
    vals = [v for v in values if v is not None]
    if not vals:
        return {"n": 0, "mean": None, "median": None, "p90": None,
                "p95": None, "min": None, "max": None}
    return {
        "n": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "p90": _pctl(vals, 0.90),
        "p95": _pctl(vals, 0.95),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def summarise(rows: list[dict], model_key: str, decoder: str | None = None) -> dict:
    """Build the §5 table for one model (optionally one decoder).

    Reads ``row["models"][key]["resources"]`` written by ``measure`` plus
    ``row["audio_duration_sec"]`` for the real-time factor.
    """
    warm_lat, cold_lat, rtfs, audio_total = [], [], [], 0.0
    cpu, rss, cuda, gpu_util, gpu_mem = [], [], [], [], []
    gpu_seen = False
    # Resident-set size is a property of the PROCESS, not of one model. A run that holds
    # several models at once therefore reports the same total for each of them — measured:
    # 14,176 / 14,179 / 14,507 MB for a 900 MB, a 1.7 GB and a 2 B-parameter model. Count
    # how many models the rows carry so the figure can be labelled, and scored, for what
    # it actually is.
    resident = {
        (e.get("resources") or {}).get("model")
        for r in rows if "error" not in r
        for e in (r.get("models") or {}).values()
    } - {None}

    for r in rows:
        if "error" in r:
            continue
        entry = (r.get("models") or {}).get(model_key) or {}
        res = entry.get("resources") or {}
        if decoder and res.get("decoder") not in (None, "", decoder):
            continue
        secs = res.get("inference_sec")
        if secs is None:
            secs = entry.get("asr_sec")
        if secs is None:
            continue

        (cold_lat if res.get("cold") else warm_lat).append(secs)
        dur = r.get("audio_duration_sec") or 0
        if dur > 0:
            rtfs.append(secs / dur)
            audio_total += dur

        for src, dest in ((("cpu_percent",), cpu), (("rss_after_mb",), rss),
                          (("cuda_peak_mb",), cuda), (("gpu_util_mean",), gpu_util),
                          (("gpu_mem_used_mb",), gpu_mem)):
            v = res.get(src[0])
            if v is not None:
                dest.append(v)
        if res.get("gpu_available"):
            gpu_seen = True

    all_lat = warm_lat + cold_lat
    load_sec = _load_times.get(model_key)

    # Bottleneck attribution: amortise the one-off load across the utterances it
    # served. If loading dominates, the fix is process reuse or a warm pool — a
    # completely different engineering action from optimising inference.
    n = len(all_lat)
    load_per_utt = (load_sec / n) if (load_sec and n) else None
    inference_total = round(sum(all_lat), 3) if all_lat else 0.0
    bottleneck = None
    if load_sec is not None and inference_total:
        bottleneck = "model_loading" if load_sec > inference_total else "inference"

    warm = _stat_block(warm_lat)
    return {
        "model": model_key,
        "decoder": decoder,
        "latency": _stat_block(all_lat),
        "warm_latency": warm,
        "cold_latency_sec": round(cold_lat[0], 4) if cold_lat else None,
        "cold_penalty_sec": (round(cold_lat[0] - warm["median"], 4)
                             if cold_lat and warm["median"] is not None else None),
        "rtf": _stat_block(rtfs),
        "model_load_sec": load_sec,
        "load_amortised_per_utterance_sec": round(load_per_utt, 4) if load_per_utt else None,
        "inference_total_sec": inference_total,
        "bottleneck": bottleneck,
        # Throughput both ways: utterances served, and audio-seconds processed per
        # wall-clock second (the figure that sizes a deployment).
        "throughput_utt_per_min": (round(60 * n / inference_total, 2)
                                   if inference_total else None),
        "throughput_audio_x_realtime": (round(audio_total / inference_total, 2)
                                        if inference_total else None),
        "audio_seconds_processed": round(audio_total, 1),
        "cpu_percent": _stat_block(cpu),
        "rss_mb": _stat_block(rss),
        # False when the process held more than one model, in which case rss_mb is the
        # total for all of them and cannot be attributed to this one.
        "rss_attributable": len(resident) <= 1,
        "models_resident": len(resident),
        "cuda_peak_mb": _stat_block(cuda),
        "gpu_util_percent": _stat_block(gpu_util) if gpu_seen else None,
        "gpu_mem_used_mb": _stat_block(gpu_mem) if gpu_seen else None,
        "gpu_available": gpu_seen,
        "memory_budget_mb": config.MEMORY_BUDGET_MB,
        "vram_budget_mb": config.VRAM_BUDGET_MB,
    }


def environment(probe_torch: bool = True) -> dict:
    """Hardware and software versions for the appendix — captured, not assumed.

    ``probe_torch=False`` reports the torch/CUDA fields as None without importing
    torch. In a real run the models load first, so torch is already resident and the
    default costs nothing; the flag exists so the offline test suite can exercise
    this function without pulling in a multi-second import.
    """
    import platform

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor() or None,
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        import psutil
        env["cpu_count_physical"] = psutil.cpu_count(logical=False)
        env["ram_total_mb"] = round(psutil.virtual_memory().total / 1e6)
    except ImportError:
        env["cpu_count_physical"] = None
        env["ram_total_mb"] = None

    env["torch"] = None
    env["cuda_available"] = None
    if probe_torch:
        try:
            import torch
            env["torch"] = torch.__version__
            env["cuda_available"] = torch.cuda.is_available()
            env["cuda_version"] = torch.version.cuda
            if torch.cuda.is_available():
                env["gpu_name"] = torch.cuda.get_device_name(0)
                env["vram_total_mb"] = round(
                    torch.cuda.get_device_properties(0).total_memory / 1e6
                )
        except ImportError:
            pass

    for mod in ("transformers", "sacrebleu", "jiwer"):
        if not probe_torch and mod == "transformers":
            env[mod] = None         # importing transformers pulls torch in with it
            continue
        try:
            env[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 — absent or version-less
            env[mod] = None

    env["asr_device_setting"] = os.getenv("ASR_DEVICE") or "(auto)"
    return env
