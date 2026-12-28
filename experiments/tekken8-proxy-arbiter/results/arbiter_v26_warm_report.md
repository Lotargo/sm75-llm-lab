# Benchmark Report: arbiter_v26_warm

- **Date:** 2026-12-28 16:25:03
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `102.04`
- **Median FPS:** `60.54`
- **1% Low FPS:** `13.74`
- **0.1% Low FPS:** `5.59`
- **Mean Frametime:** `17.237 ms`
- **Frametime Standard Deviation (Jitter):** `14.491 ms`
- **Frames > 16.7 ms (Stutter):** `1903` (32.25%)
- **Frames > 20.0 ms (Heavy hitch):** `968` (16.4%)
- **Frames > 33.3 ms (Dropped frame):** `409` (6.93%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `22` events (Cumulative stall time: `17.95 s`)
- **Top Severe Freezes:**
  - At game time `44.8s`: stalled for **`10.02s`** (`10016.1 ms`)
  - At game time `82.1s`: stalled for **`0.98s`** (`975.7 ms`)
  - At game time `90.8s`: stalled for **`0.56s`** (`562.0 ms`)
  - At game time `134.2s`: stalled for **`0.52s`** (`520.3 ms`)
  - At game time `94.6s`: stalled for **`0.5s`** (`497.1 ms`)
  - At game time `76.6s`: stalled for **`0.45s`** (`445.3 ms`)
  - At game time `89.3s`: stalled for **`0.44s`** (`439.8 ms`)
  - At game time `53.1s`: stalled for **`0.4s`** (`402.6 ms`)
  - At game time `46.0s`: stalled for **`0.39s`** (`393.5 ms`)
  - At game time `124.8s`: stalled for **`0.39s`** (`394.1 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `13.33 ms`
- **Median GPU Render Time:** `12.026 ms`
- **95th percentile GPU Time:** `33.561 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `7455.0 MiB`
- **Mean VRAM Used:** `4849.6 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `YES - SPILL DETECTED`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `39.7%` (Peak: `100.0%`)
- **Average Temperature:** `62.5 °C` (Peak: `71.6 °C`)
- **Average Board Power Draw:** `75.4 W`
- **Average Graphics Clock:** `1561.5 MHz`
