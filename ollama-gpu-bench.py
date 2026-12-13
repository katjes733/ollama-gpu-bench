#!/usr/bin/env python3
"""
Benchmarks Ollama token generation speed alongside AMD GPU power/clock/thermal
telemetry on Linux, so you can compare BIOS power modes and GPU backends (ROCm,
Vulkan, CPU) on a tokens/sec-per-watt basis rather than raw speed alone.

The Linux/AMD counterpart of ollama-gpu-bench.ps1 (Windows/NVIDIA): same runs,
same output checks, same soak mode, same CSV logs. Telemetry comes from the
amdgpu driver's sysfs files instead of nvidia-smi. On an APU (Ryzen AI and
other chips with Radeon graphics) the power reading is the whole SoC, CPU and
GPU together, which is what tokens-per-watt should count there.

Short benchmark:
    python3 ollama-gpu-bench.py --model gemma4:26b-a4b --profile-label rocm --bios-profile balanced

Soak test:
    python3 ollama-gpu-bench.py --model gemma4:26b-a4b --profile-label rocm --soak-mode --soak-duration-minutes 120

Run with --help for every option. Needs Python 3.10+, no extra packages.
"""

import argparse
import csv
import glob
import json
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

FILLER = (
    "A small family runs a workshop at the edge of a quiet town. Every morning "
    "they sort the orders, check the tools, sweep the floor and plan the day. "
    "The oldest child keeps the ledger, the youngest feeds the cat, and the "
    "parents argue gently about which job comes first. "
)
FILLER_TOKENS = 50  # roughly, for --prompt-pad-tokens


# --- console ---------------------------------------------------------------

COLORS = {"cyan": "36", "yellow": "33", "red": "31", "green": "32", "gray": "90", "darkcyan": "36;2"}


def say(text="", color=None):
    if color and sys.stdout.isatty():
        text = f"\033[{COLORS[color]}m{text}\033[0m"
    print(text, flush=True)


def warn(text):
    say(f"WARNING: {text}", "yellow")


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


# --- telemetry -------------------------------------------------------------


def read_text(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def read_number(path, scale=1.0):
    text = read_text(path)
    try:
        return int(text) / scale if text is not None else None
    except ValueError:
        return None


def find_hwmon(name):
    for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        if read_text(f"{d}/name") == name:
            return d
    return None


def active_dpm_mhz(path):
    """The clock level marked active (*) in an amdgpu pp_dpm_* file, in MHz."""
    text = read_text(path)
    if not text:
        return None
    for line in text.splitlines():
        if line.rstrip().endswith("*"):
            m = re.search(r"(\d+)\s*Mhz", line, re.IGNORECASE)
            if m:
                return int(m.group(1))
    return None


class AmdGpu:
    """Reads the amdgpu (and k10temp) sysfs telemetry of the first AMD GPU."""

    def __init__(self):
        self.hwmon = find_hwmon("amdgpu")
        self.device = os.path.realpath(f"{self.hwmon}/device") if self.hwmon else None
        self.cpu_hwmon = find_hwmon("k10temp")

    @property
    def found(self):
        return self.hwmon is not None

    def sample(self):
        h, d = self.hwmon, self.device
        power = read_number(f"{h}/power1_input", 1e6)
        if power is None:
            power = read_number(f"{h}/power1_average", 1e6)
        return {
            "power_w": power,
            "gpu_clock_mhz": read_number(f"{h}/freq1_input", 1e6),
            "mem_clock_mhz": active_dpm_mhz(f"{d}/pp_dpm_mclk"),
            "fclk_mhz": active_dpm_mhz(f"{d}/pp_dpm_fclk"),
            "gpu_busy_pct": read_number(f"{d}/gpu_busy_percent"),
            "gpu_temp_c": read_number(f"{h}/temp1_input", 1000),
            "cpu_temp_c": read_number(f"{self.cpu_hwmon}/temp1_input", 1000) if self.cpu_hwmon else None,
        }


class Poller(threading.Thread):
    """Samples the GPU every 500 ms in the background, like Start-GpuPoll."""

    def __init__(self, gpu):
        super().__init__(daemon=True)
        self.gpu, self.samples, self._stop_event = gpu, [], threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            self.samples.append(self.gpu.sample())
            self._stop_event.wait(0.5)

    def stop(self):
        self._stop_event.set()
        self.join()
        return self.samples


def stats(samples, key):
    values = [s[key] for s in samples if s.get(key) is not None]
    if not values:
        return {"min": 0, "avg": 0, "max": 0}
    return {"min": min(values), "avg": statistics.mean(values), "max": max(values)}


def profile_state(gpu, cpu_only):
    """What can be read about the current setup (Get-GpuOcState's role)."""
    pages = read_number("/sys/module/ttm/parameters/pages_limit")
    return {
        "Backend": "CPU" if cpu_only else ollama_backend(),
        "GttGiB": round(pages * 4096 / 2**30, 1) if pages else 0,
        "PerfLevel": read_text(f"{gpu.device}/power_dpm_force_performance_level") or "",
        "CpuGovernor": read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") or "",
        "CpuEpp": read_text("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference") or "",
    }


def ollama_backend():
    """The GPU library Ollama picked at its last start (ROCm, Vulkan, ...),
    from its journal; needs the journal to be readable (group adm or sudo)."""
    try:
        out = subprocess.run(
            ["journalctl", "-u", "ollama.service", "-b", "--no-pager", "-o", "cat", "-g", "inference compute"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    # Each start logs the device it will use: the GPU's library, or "cpu" when
    # it found none. The last line is the running server's.
    backends = re.findall(r"inference compute.* library=(\S+)", out)
    return backends[-1] if backends else "unknown"


# --- ollama ----------------------------------------------------------------


def post(host, path, body, timeout):
    req = urllib.request.Request(
        host.rstrip("/") + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def get(host, path, timeout=30):
    with urllib.request.urlopen(host.rstrip("/") + path, timeout=timeout) as resp:
        return json.load(resp)


def test_output_corruption(text, expected_tokens, actual_tokens, done_reason):
    """The same checks as Test-OutputCorruption in the PowerShell script."""
    if not text or not text.strip():
        return ["EMPTY_OUTPUT"]
    issues = []
    # U+FFFD shows up when the GPU/driver returns bytes that are not valid UTF-8.
    if "�" in text:
        issues.append("REPLACEMENT_CHARS")
    # Long runs of one repeated non-space character, a corrupted compute result.
    if re.search(r"(\S)\1{24,}", text):
        issues.append("REPEATED_CHAR_RUN")
    # Long runs of a repeated short token: the model stuck on one fragment.
    if re.search(r"(\b\S{1,12}\b)(\s+\1){14,}", text):
        issues.append("REPEATED_TOKEN_LOOP")
    # Control characters other than tab, newline and carriage return.
    if re.search(r"[\x00-\x08\x0B\x0C\x0E-\x1F]", text):
        issues.append("CONTROL_CHARACTERS")
    # Far fewer tokens than asked for, without the model ending on its own.
    if expected_tokens > 0 and actual_tokens > 0 and done_reason != "stop":
        if 1 - actual_tokens / expected_tokens > 0.5:
            issues.append("POSSIBLE_TRUNCATION")
    return issues


def build_prompt(prompt, pad_tokens):
    """With --prompt-pad-tokens, a unique first line and filler text go before
    the prompt, so every run processes a fresh prompt instead of Ollama's cache."""
    if pad_tokens <= 0:
        return prompt
    filler = FILLER * max(1, round(pad_tokens / FILLER_TOKENS))
    return f"Request {time.time_ns()}.\n\n{filler}\n\n{prompt}"


def generate(a, options):
    body = {"model": a.model, "prompt": build_prompt(a.prompt, a.prompt_pad_tokens), "stream": False, "options": options}
    if a.think is not None:
        body["think"] = a.think == "true"
    started = time.perf_counter()
    try:
        r = post(a.ollama_host, "/api/generate", body, a.timeout_sec)
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        return {
            "WallClockSec": round(time.perf_counter() - started, 2), "EvalCount": 0, "TokensPerSec": 0,
            "PromptTokens": 0, "PromptTokensPerSec": 0, "ResponseText": "", "Crashed": True,
            "ErrorMessage": str(e), "Issues": ["REQUEST_FAILED_OR_TIMED_OUT"],
        }
    wall = round(time.perf_counter() - started, 2)
    eval_count, eval_ns = r.get("eval_count", 0), r.get("eval_duration", 0)
    prompt_count, prompt_ns = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 0)
    text = r.get("response", "")
    return {
        "WallClockSec": wall,
        "EvalCount": eval_count,
        "TokensPerSec": round(eval_count / (eval_ns / 1e9), 2) if eval_ns else 0,
        "PromptTokens": prompt_count,
        "PromptTokensPerSec": round(prompt_count / (prompt_ns / 1e9), 1) if prompt_ns else 0,
        "ResponseText": text,
        "Crashed": False,
        "ErrorMessage": "",
        "Issues": test_output_corruption(text, a.num_predict, eval_count, r.get("done_reason")),
    }


def gpu_offload_pct(a):
    """Share of the loaded model that sits in GPU memory (from /api/ps)."""
    try:
        for m in get(a.ollama_host, "/api/ps")["models"]:
            if m["name"] == a.model or m["model"] == a.model:
                return round(100 * m["size_vram"] / m["size"]) if m["size"] else 0
    except (urllib.error.URLError, OSError, KeyError):
        pass
    return 0


def warm_up(a, options):
    """Loads the model before the first run, so loading is not measured as a
    run (its telemetry would pull the run's average watts down)."""
    say(f"Loading {a.model}...", "gray")
    try:
        r = post(a.ollama_host, "/api/generate",
                 {"model": a.model, "prompt": "Hi", "stream": False, "options": {**options, "num_predict": 1}}, a.timeout_sec)
        say(f"  loaded in {r.get('load_duration', 0) / 1e9:.1f} s", "gray")
    except (urllib.error.URLError, OSError) as e:
        say(f"  *** LOAD FAILED: {e} ***", "red")


def bench_embeddings(a, options):
    """Texts per second for a batch, and one short query's time."""
    texts = [f"Item {n}: {FILLER}" for n in range(a.embed_batch)]
    post(a.ollama_host, "/api/embed", {"model": a.embed_model, "input": "warm up", "options": options}, a.timeout_sec)
    batch_s = []
    for _ in range(a.runs):
        t0 = time.perf_counter()
        post(a.ollama_host, "/api/embed", {"model": a.embed_model, "input": texts, "options": options}, a.timeout_sec)
        batch_s.append(time.perf_counter() - t0)
    single_ms = []
    for n in range(10):
        t0 = time.perf_counter()
        post(a.ollama_host, "/api/embed", {"model": a.embed_model, "input": f"a red apple {n}", "options": options}, a.timeout_sec)
        single_ms.append((time.perf_counter() - t0) * 1000)
    return {
        "EmbedModel": a.embed_model,
        "EmbedTextsPerSec": round(a.embed_batch / statistics.median(batch_s), 1),
        "EmbedSingleMs": round(statistics.median(single_ms)),
    }


# --- logs ------------------------------------------------------------------


def append_csv(path, rows):
    """Appends rows; writes the header when the file is new. Columns follow the
    first row, so keep one log per script version."""
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def dump_suspect_output(label, suffix, text):
    path = "ollama-bench-suspect-output_{}_{}.txt".format(re.sub(r"[^\w\-]", "_", label), suffix)
    Path(path).write_text(text or "", encoding="utf-8")
    return path


# --- modes -----------------------------------------------------------------


def print_header(title, a, state):
    say(f"=== {title} ===", "cyan")
    say(f"Model:        {a.model}")
    say(f"Profile tag:  {a.profile_label}")
    say(f"BIOS profile: {a.bios_profile or '(not set)'}")
    say(f"Backend:      {state['Backend']}")
    say(f"num_predict:  {a.num_predict}")
    say(f"GTT limit:    {state['GttGiB']} GiB   GPU perf level: {state['PerfLevel']}   "
        f"CPU: {state['CpuGovernor']}/{state['CpuEpp']}")


def common_columns(a, state, version):
    return {
        "Timestamp": now_iso(),
        "Profile": a.profile_label,
        "BiosProfile": a.bios_profile,
        **state,
        "OllamaVersion": version,
        "Model": a.model,
    }


def run_short(a, gpu, state, version, options):
    print_header("Ollama GPU Benchmark", a, state)
    say(f"Runs:         {a.runs}")
    say()
    warm_up(a, options)

    results = []
    for i in range(1, a.runs + 1):
        say(f"Run {i} of {a.runs}...", "yellow")
        poller = Poller(gpu)
        poller.start()
        time.sleep(0.3)  # the poller is definitely running before the request
        try:
            g = generate(a, options)
        finally:
            time.sleep(0.3)
            samples = poller.stop()

        if g["Crashed"]:
            say(f"  *** REQUEST FAILED / TIMED OUT: {g['ErrorMessage']} ***", "red")
            say("  Treat this as a potential crash/instability signal for the current profile.", "red")
        elif g["Issues"]:
            say(f"  *** OUTPUT ISSUES DETECTED: {', '.join(g['Issues'])} ***", "red")
            path = dump_suspect_output(a.profile_label, f"run{i}", g["ResponseText"])
            say(f"  Suspect output saved to: {path}", "red")

        if not samples:
            warn(f"No GPU telemetry captured for run {i}; skipping power stats for this run.")
        watts = stats(samples, "power_w")
        row = {
            **common_columns(a, state, version),
            "Run": i,
            "PromptTokens": g["PromptTokens"],
            "PromptTokensPerSec": g["PromptTokensPerSec"],
            "TokensPerSec": g["TokensPerSec"],
            "EvalTokens": g["EvalCount"],
            "WallClockSec": g["WallClockSec"],
            "GpuOffloadPct": gpu_offload_pct(a) if not g["Crashed"] else 0,
            "AvgWatts": round(watts["avg"], 1),
            "PeakWatts": round(watts["max"], 1),
            "AvgGpuClockMHz": round(stats(samples, "gpu_clock_mhz")["avg"]),
            "AvgMemClockMHz": round(stats(samples, "mem_clock_mhz")["avg"]),
            "AvgFclkMHz": round(stats(samples, "fclk_mhz")["avg"]),
            "AvgGpuBusyPct": round(stats(samples, "gpu_busy_pct")["avg"]),
            "AvgGpuTempC": round(stats(samples, "gpu_temp_c")["avg"], 1),
            "AvgCpuTempC": round(stats(samples, "cpu_temp_c")["avg"], 1),
            "MaxCpuTempC": round(stats(samples, "cpu_temp_c")["max"], 1),
            "TokensPerWatt": round(g["TokensPerSec"] / watts["avg"], 4) if watts["avg"] else 0,
            "EmbedModel": "",
            "EmbedTextsPerSec": "",
            "EmbedSingleMs": "",
            "Crashed": g["Crashed"],
            "Issues": "|".join(g["Issues"]),
        }
        results.append(row)
        say(f"  prompt tok/s: {row['PromptTokensPerSec']:>7}   tok/s: {row['TokensPerSec']:>6}   "
            f"avg W: {row['AvgWatts']:>5}   peak W: {row['PeakWatts']:>5}   gpu: {row['AvgGpuClockMHz']:>4} MHz   "
            f"busy: {row['AvgGpuBusyPct']:>3}%   on GPU: {row['GpuOffloadPct']:>3}%   "
            f"cpu: {row['MaxCpuTempC']:>4}C   tok/s/W: {row['TokensPerWatt']}")

        # A brief cool-down so one run's thermal state does not bleed into the next.
        if i < a.runs:
            time.sleep(5)

    def avg(key, digits):
        return round(statistics.mean(r[key] for r in results), digits)

    summary = {
        **common_columns(a, state, version),
        "Run": "AVG",
        "PromptTokens": round(statistics.mean(r["PromptTokens"] for r in results)),
        "PromptTokensPerSec": avg("PromptTokensPerSec", 1),
        "TokensPerSec": avg("TokensPerSec", 2),
        "EvalTokens": round(statistics.mean(r["EvalTokens"] for r in results)),
        "WallClockSec": avg("WallClockSec", 2),
        "GpuOffloadPct": max(r["GpuOffloadPct"] for r in results),
        "AvgWatts": avg("AvgWatts", 1),
        "PeakWatts": max(r["PeakWatts"] for r in results),
        "AvgGpuClockMHz": round(statistics.mean(r["AvgGpuClockMHz"] for r in results)),
        "AvgMemClockMHz": round(statistics.mean(r["AvgMemClockMHz"] for r in results)),
        "AvgFclkMHz": round(statistics.mean(r["AvgFclkMHz"] for r in results)),
        "AvgGpuBusyPct": round(statistics.mean(r["AvgGpuBusyPct"] for r in results)),
        "AvgGpuTempC": avg("AvgGpuTempC", 1),
        "AvgCpuTempC": avg("AvgCpuTempC", 1),
        "MaxCpuTempC": max(r["MaxCpuTempC"] for r in results),
        "TokensPerWatt": 0,
        "EmbedModel": "",
        "EmbedTextsPerSec": "",
        "EmbedSingleMs": "",
        "Crashed": False,
        "Issues": "",
    }
    summary["TokensPerWatt"] = round(summary["TokensPerSec"] / summary["AvgWatts"], 4) if summary["AvgWatts"] else 0

    if a.embed_model:
        say(f"Embeddings: {a.embed_model}, batches of {a.embed_batch}...", "yellow")
        try:
            summary.update(bench_embeddings(a, {"num_gpu": 0} if a.cpu_only else {}))
            say(f"  texts/s: {summary['EmbedTextsPerSec']}   one query: {summary['EmbedSingleMs']} ms")
        except (urllib.error.URLError, OSError) as e:
            say(f"  *** EMBEDDINGS FAILED: {e} ***", "red")

    crashes = sum(1 for r in results if r["Crashed"])
    with_issues = sum(1 for r in results if not r["Crashed"] and r["Issues"])
    summary["Issues"] = f"{crashes} crash(es), {with_issues} run(s) with output issues" if crashes or with_issues else "clean"

    say()
    say(f"=== Summary (avg of {a.runs} runs) ===", "cyan")
    say(f"Profile '{a.profile_label}': {summary['TokensPerSec']} tok/s @ {summary['AvgWatts']} W avg  ->  "
        f"{summary['TokensPerWatt']} tok/s per Watt   (prompt {summary['PromptTokensPerSec']} tok/s, "
        f"{summary['GpuOffloadPct']}% on GPU)", "green")
    if crashes or with_issues:
        say(f"STABILITY WARNING: {crashes} crash(es)/timeout(s) and {with_issues} run(s) with suspect output on this profile.", "red")
        say("Back off this profile before trusting it for unattended use.", "red")
    else:
        say("No crashes or output corruption detected across all runs.", "green")

    append_csv(a.log_path, results + [summary] if a.log_per_run else [summary])
    say()
    say(f"Results appended to: {a.log_path}", "gray")
    say("Re-run with another --profile-label after each BIOS or backend change to build a comparison table.")


def run_soak(a, gpu, state, version, options):
    print_header("Ollama GPU Soak Test", a, state)
    say(f"Duration:     {a.soak_duration_minutes} minute(s)")
    say(f"Heartbeat:    every {a.soak_check_interval_sec} sec")
    say()
    warm_up(a, options)

    poller = Poller(gpu)
    poller.start()
    time.sleep(0.3)
    started = time.perf_counter()
    deadline = started + a.soak_duration_minutes * 60
    last_heartbeat = started
    gens, failures = [], []

    def elapsed():
        s = int(time.perf_counter() - started)
        return f"{s // 60}m{s % 60}s"

    try:
        while time.perf_counter() < deadline:
            index = len(gens) + 1
            when = elapsed()
            g = generate(a, options)
            gens.append(g)
            # Checked after every generation, so a failure at minute 11 is caught
            # and timestamped instead of averaged away.
            if g["Crashed"] or g["Issues"]:
                kind = "CRASH" if g["Crashed"] else "CORRUPTION"
                detail = g["ErrorMessage"] if g["Crashed"] else "|".join(g["Issues"])
                say(f"  *** FAILURE at {when} into soak (gen #{index}): {kind} - {detail} ***", "red")
                path = dump_suspect_output(a.profile_label, f"soak_gen{index}", g["ResponseText"])
                say(f"  Suspect output saved to: {path}", "red")
                failures.append({"GenIndex": index, "ElapsedSoak": when, "Type": kind, "Detail": detail})
                # Not aborting: keep going to learn whether it recovers or gets worse.
            else:
                say(f"  gen #{index:<4} [{when}]  tok/s: {g['TokensPerSec']:>7}   tokens: {g['EvalCount']:>5}")

            if time.perf_counter() - last_heartbeat >= a.soak_check_interval_sec:
                last_heartbeat = time.perf_counter()
                ok = [x["TokensPerSec"] for x in gens if not x["Crashed"]]
                say(f"  --- heartbeat: {elapsed()} elapsed, {len(gens)} generation(s) done, {len(failures)} failure(s), "
                    f"avg tok/s so far: {round(statistics.mean(ok), 2) if ok else 0} ---", "darkcyan")
    finally:
        samples = poller.stop()

    minutes = round((time.perf_counter() - started) / 60, 2)
    if not samples:
        warn("No GPU telemetry captured during the soak; telemetry columns will be logged as 0.")
    tele = {k: stats(samples, k) for k in ("power_w", "gpu_clock_mhz", "mem_clock_mhz", "gpu_busy_pct", "gpu_temp_c", "cpu_temp_c")}
    ok = [x["TokensPerSec"] for x in gens if not x["Crashed"]]
    tok = {"min": min(ok), "avg": round(statistics.mean(ok), 2), "max": max(ok)} if ok else {"min": 0, "avg": 0, "max": 0}
    total_tokens = sum(x["EvalCount"] for x in gens)
    verdict = "FAIL" if failures else "PASS"

    def mam(key, digits=0):
        t = tele[key]
        return [round(t["min"], digits), round(t["avg"], digits), round(t["max"], digits)]

    say()
    say("=== Soak Test Summary ===", "cyan")
    say(f"Duration:         {a.soak_duration_minutes} min target / {minutes} min actual")
    say(f"Generations run:  {len(gens)}")
    say(f"Total tokens:     {total_tokens}")
    say(f"Tokens/sec:       min {tok['min']} / avg {tok['avg']} / max {tok['max']}")
    say("Watts:            min {} / avg {} / max {}".format(*mam("power_w", 1)))
    say("GPU clock (MHz):  min {} / avg {} / max {}".format(*mam("gpu_clock_mhz")))
    say("Mem clock (MHz):  min {} / avg {} / max {}".format(*mam("mem_clock_mhz")))
    say("GPU busy (%):     min {} / avg {} / max {}".format(*mam("gpu_busy_pct")))
    say("GPU temp (C):     min {} / avg {} / max {}".format(*mam("gpu_temp_c", 1)))
    say("CPU temp (C):     min {} / avg {} / max {}".format(*mam("cpu_temp_c", 1)))
    say(f"Failures:         {len(failures)}")
    for f in failures:
        say(f"  - gen #{f['GenIndex']} at {f['ElapsedSoak']} into soak ({f['Type']}): {f['Detail']}", "red")
    say()
    if verdict == "PASS":
        say("VERDICT: PASS - no crashes or output corruption during the soak.", "green")
    else:
        say("VERDICT: FAIL - at least one crash/corruption event occurred. Do not trust this profile unattended.", "red")

    w, c, m, b, gt, ct = (mam("power_w", 1), mam("gpu_clock_mhz"), mam("mem_clock_mhz"),
                          mam("gpu_busy_pct"), mam("gpu_temp_c", 1), mam("cpu_temp_c", 1))
    append_csv(a.soak_log_path, [{
        **common_columns(a, state, version),
        "NumPredictPerGen": a.num_predict,
        "SoakMinutesTarget": a.soak_duration_minutes,
        "SoakMinutesActual": minutes,
        "GenerationsRun": len(gens),
        "TotalTokens": total_tokens,
        "MinTokensPerSec": tok["min"], "AvgTokensPerSec": tok["avg"], "MaxTokensPerSec": tok["max"],
        "MinWatts": w[0], "AvgWatts": w[1], "MaxWatts": w[2],
        "MinGpuClockMHz": c[0], "AvgGpuClockMHz": c[1], "MaxGpuClockMHz": c[2],
        "MinMemClockMHz": m[0], "AvgMemClockMHz": m[1], "MaxMemClockMHz": m[2],
        "MinGpuBusyPct": b[0], "AvgGpuBusyPct": b[1], "MaxGpuBusyPct": b[2],
        "MinGpuTempC": gt[0], "AvgGpuTempC": gt[1], "MaxGpuTempC": gt[2],
        "MinCpuTempC": ct[0], "AvgCpuTempC": ct[1], "MaxCpuTempC": ct[2],
        "AvgTokensPerWatt": round(tok["avg"] / w[1], 4) if w[1] else 0,
        "FailureCount": len(failures),
        "FailureDetails": "|".join(f"gen#{f['GenIndex']}@{f['ElapsedSoak']}:{f['Type']}" for f in failures),
        "Verdict": verdict,
    }])
    say()
    say(f"Soak summary appended to: {a.soak_log_path}", "gray")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="llama3:8b", help="Ollama model to benchmark (must already be pulled). Default: llama3:8b")
    p.add_argument("--prompt", default="Explain how transformer attention works, including the role of queries, keys, and values, in about 400 words.",
                   help="Prompt text. Keep it fixed across all your comparison runs.")
    p.add_argument("--num-predict", type=int, default=300, help="Fixed number of tokens to generate. Default: 300")
    p.add_argument("--runs", type=int, default=3, help="Number of repetitions to average. Default: 3")
    p.add_argument("--profile-label", default="unlabeled", help='Label for what you are testing, e.g. "rocm", "vulkan". Recorded in the CSV.')
    p.add_argument("--bios-profile", default="", help='The BIOS power mode set right now, e.g. "balanced", "performance". '
                   "Not readable from Linux on most boards, so pass it by hand. Recorded in the CSV.")
    p.add_argument("--ollama-host", default="http://localhost:11434", help="Base URL of the Ollama API.")
    p.add_argument("--log-path", default="./ollama-gpu-bench-log.csv", help="CSV file to append results to.")
    p.add_argument("--log-per-run", action="store_true", help="Also append a row per run, not just the AVG row.")
    p.add_argument("--timeout-sec", type=int, default=180, help="Request timeout; a hung GPU fails the run instead of blocking. Default: 180")
    p.add_argument("--think", choices=["true", "false"], help="Send Ollama's think flag. Unset: the model's default. "
                   "Reasoning models spend num_predict on hidden thinking first; pass false or raise --num-predict.")
    p.add_argument("--num-ctx", type=int, help="Context length to load the model with (Ollama's default when unset).")
    p.add_argument("--cpu-only", action="store_true", help="Run on the CPU only (num_gpu 0), as a baseline.")
    p.add_argument("--prompt-pad-tokens", type=int, default=0,
                   help="Put about this many tokens of filler, with a unique first line, before the prompt, so every run "
                        "measures prompt processing instead of Ollama's prompt cache. Default: 0 (the plain prompt).")
    p.add_argument("--embed-model", default="", help="Also measure an embedding model (e.g. bge-m3): texts/s and one query's ms.")
    p.add_argument("--embed-batch", type=int, default=64, help="Texts per embedding batch. Default: 64")
    p.add_argument("--soak-mode", action="store_true", help="One continuous run of back-to-back generations instead of --runs bursts.")
    p.add_argument("--soak-duration-minutes", type=int, default=15, help="Soak length. Default: 15")
    p.add_argument("--soak-check-interval-sec", type=int, default=30, help="Heartbeat cadence during the soak. Default: 30")
    p.add_argument("--soak-log-path", default="./ollama-gpu-bench-soak-log.csv", help="CSV file for soak summaries.")
    return p.parse_args()


def main():
    a = parse_args()
    gpu = AmdGpu()
    if not gpu.found:
        say("No amdgpu device found under /sys/class/hwmon. This script reads AMD GPU telemetry; "
            "use ollama-gpu-bench.ps1 for NVIDIA on Windows.", "red")
        sys.exit(1)
    try:
        version = get(a.ollama_host, "/api/version")["version"]
    except (urllib.error.URLError, OSError) as e:
        say(f"Cannot reach Ollama at {a.ollama_host}: {e}", "red")
        sys.exit(1)

    state = profile_state(gpu, a.cpu_only)
    if state["Backend"] == "unknown":
        warn("Could not read Ollama's backend from its journal (needs group adm or sudo); logged as 'unknown'.")
    options = {"num_predict": a.num_predict, "temperature": 0.0}
    if a.num_ctx:
        options["num_ctx"] = a.num_ctx
    if a.cpu_only:
        options["num_gpu"] = 0

    if a.soak_mode:
        run_soak(a, gpu, state, version, options)
    else:
        run_short(a, gpu, state, version, options)


if __name__ == "__main__":
    main()
