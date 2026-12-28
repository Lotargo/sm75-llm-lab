# Benchmark Report: arbiter_v23_4k_perf

- **Date:** 2026-12-28 14:48:11
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `73.54`
- **Median FPS:** `60.12`
- **1% Low FPS:** `24.16`
- **0.1% Low FPS:** `7.16`
- **Mean Frametime:** `16.622 ms`
- **Frametime Standard Deviation (Jitter):** `8.281 ms`
- **Frames > 16.7 ms (Stutter):** `15040` (25.58%)
- **Frames > 20.0 ms (Heavy hitch):** `2314` (3.94%)
- **Frames > 33.3 ms (Dropped frame):** `921` (1.57%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `116` events (Cumulative stall time: `56.79 s`)
- **Top Severe Freezes:**
  - At game time `17.1s`: stalled for **`9.72s`** (`9717.0 ms`)
  - At game time `427.6s`: stalled for **`1.81s`** (`1807.4 ms`)
  - At game time `670.4s`: stalled for **`1.59s`** (`1585.0 ms`)
  - At game time `18.3s`: stalled for **`1.2s`** (`1200.4 ms`)
  - At game time `133.3s`: stalled for **`0.99s`** (`992.7 ms`)
  - At game time `456.1s`: stalled for **`0.94s`** (`944.9 ms`)
  - At game time `887.2s`: stalled for **`0.88s`** (`878.3 ms`)
  - At game time `496.1s`: stalled for **`0.87s`** (`874.1 ms`)
  - At game time `763.3s`: stalled for **`0.85s`** (`854.8 ms`)
  - At game time `97.2s`: stalled for **`0.83s`** (`834.2 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `14.992 ms`
- **Median GPU Render Time:** `15.859 ms`
- **95th percentile GPU Time:** `17.845 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `7358.0 MiB`
- **Mean VRAM Used:** `5608.6 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `YES - SPILL DETECTED`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `64.1%` (Peak: `100.0%`)
- **Average Temperature:** `67.9 °C` (Peak: `78.5 °C`)
- **Average Board Power Draw:** `77.6 W`
- **Average Graphics Clock:** `1272.1 MHz`
