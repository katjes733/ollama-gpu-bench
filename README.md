# ollama-gpu-bench

- [ollama-gpu-bench](#ollama-gpu-bench)
  - [Windows, NVIDIA (PowerShell)](#windows-nvidia-powershell)
    - [Requirements](#requirements)
    - [Usage](#usage)
    - [Reasoning models](#reasoning-models)
    - [What gets recorded](#what-gets-recorded)
  - [Linux, AMD (Python)](#linux-amd-python)
    - [Requirements](#requirements-1)
    - [Usage](#usage-1)
    - [What gets recorded](#what-gets-recorded-1)

Scripts for benchmarking [Ollama](https://ollama.com) token generation speed alongside GPU power/clock/thermal telemetry, so you can compare power and overclocking profiles on a **tokens/sec-per-watt** basis instead of raw speed alone. Both scripts run the same fixed-length bursts and the same soak test, check every response for crashes and garbled output, and append to the same CSV logs (`ollama-gpu-bench-log.csv`, `ollama-gpu-bench-soak-log.csv`).

## Windows, NVIDIA (PowerShell)

`ollama-gpu-bench.ps1` compares MSI Afterburner overclocking profiles.

### Requirements

- Windows PowerShell, with a local [Ollama](https://ollama.com) instance running and the model you want to test already pulled
- `nvidia-smi` on `PATH` (NVIDIA driver install)
- [MSI Afterburner](https://www.msi.com/Landing/afterburner/graphics-cards) running, if you want core/mem clock offsets read automatically (see below)

### Usage

Short benchmark — a handful of fixed-length bursts, averaged:

```powershell
.\ollama-gpu-bench.ps1 -Model "llama3:8b" -ProfileLabel "Ollama-Efficient" -Runs 3
```

Soak test — one continuous run for a set duration, to validate a profile is stable for hours of unattended use (a short burst can pass cleanly and still fail later under sustained load):

```powershell
.\ollama-gpu-bench.ps1 -Model "llama3:8b" -ProfileLabel "Gaming-OC" -SoakMode -SoakDurationMinutes 120
```

Run `Get-Help .\ollama-gpu-bench.ps1 -Full` for the complete parameter list.

### Reasoning models

Models with a "thinking" phase (e.g. Qwen3) can spend most or all of a low `-NumPredict` budget on hidden reasoning before writing anything to the actual response, which the script will (correctly) flag as `EMPTY_OUTPUT`. If you're benchmarking one of these, raise `-NumPredict` to a few thousand so there's room for both the reasoning and a real answer. (The Python script can also turn thinking off with `--think false`.)

### What gets recorded

Each run captures:

- **Speed**: tokens/sec, tokens/sec-per-watt
- **Power/OC**: power limit (read from `nvidia-smi`), core/mem clock offsets (read live from Afterburner's own profile file), temp limit and curve-edited status (passed manually via `-TempLimitC` / `-CurveEdited`, since neither is exposed by any API)
- **Telemetry**: average/peak watts, SM/mem clock, temperature
- **Stability**: crashes, timeouts, and output corruption (garbled/repeated/truncated text)

Results append to `ollama-gpu-bench-log.csv` (short-burst mode) or `ollama-gpu-bench-soak-log.csv` (soak mode) so you can build a comparison table across profiles over time. Any run with a corrupted response dumps the raw output to `ollama-bench-suspect-output_<profile>_*.txt` for inspection.

## Linux, AMD (Python)

`ollama-gpu-bench.py` compares BIOS power modes and GPU backends (ROCm, Vulkan, CPU) on an AMD GPU, including integrated Radeon graphics (Ryzen AI and similar APUs).

### Requirements

- Python 3.10 or newer (standard library only) and a running Ollama with the model already pulled
- The `amdgpu` kernel driver (its telemetry is read from `/sys`)
- Read access to Ollama's journal (group `adm`, or run with `sudo`) to record which backend Ollama picked; without it the backend is logged as `unknown`

### Usage

Short benchmark, with a long prompt so prompt processing is measured too, and an embedding model:

```bash
python3 ollama-gpu-bench.py --model gemma4:26b-a4b --profile-label rocm --bios-profile balanced \
  --think false --prompt-pad-tokens 1500 --embed-model bge-m3
```

CPU-only baseline on the same machine:

```bash
python3 ollama-gpu-bench.py --model gemma4:26b-a4b --profile-label cpu --bios-profile balanced --think false --cpu-only
```

Soak test:

```bash
python3 ollama-gpu-bench.py --model gemma4:26b-a4b --profile-label rocm --bios-profile balanced --soak-mode --soak-duration-minutes 120
```

Run `python3 ollama-gpu-bench.py --help` for every option. The parameters match the PowerShell script's (`--num-predict` for `-NumPredict` and so on); the Linux-only ones are `--bios-profile`, `--think`, `--num-ctx`, `--cpu-only`, `--prompt-pad-tokens`, `--embed-model` and `--embed-batch`.

### What gets recorded

The same runs, checks, suspect-output dumps and CSV files as the PowerShell script, with AMD telemetry in place of `nvidia-smi` and Afterburner:

- **Speed**: tokens/sec and tokens/sec-per-watt; also prompt processing tokens/sec and the share of the model in GPU memory (`/api/ps`)
- **Setup**: BIOS profile (passed with `--bios-profile`, since boards rarely expose it to Linux), Ollama's backend (from its journal), the GPU memory limit (GTT), the amdgpu performance level, the CPU governor and energy preference, Ollama's version
- **Telemetry**, every 500 ms: power (on an APU the whole SoC, CPU and GPU together), GPU clock, memory and fabric clock levels, GPU busy %, GPU and CPU temperature
- **Embeddings** (with `--embed-model`): texts/sec for a batch and the time for one short query, on the AVG row
- **Stability**: crashes, timeouts and output corruption, as above; a model that ends its answer on its own is not counted as truncated

The Linux CSV has its own columns, so keep its logs apart from the Windows ones (the default file names are the same; they live on different machines).
