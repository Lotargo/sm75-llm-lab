# Benchmark Report: arbiter_v25_d3d12prof

- **Date:** 2026-12-28 15:40:26
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `86.04`
- **Median FPS:** `60.54`
- **1% Low FPS:** `17.1`
- **0.1% Low FPS:** `6.61`
- **Mean Frametime:** `16.036 ms`
- **Frametime Standard Deviation (Jitter):** `10.391 ms`
- **Frames > 16.7 ms (Stutter):** `1798` (26.07%)
- **Frames > 20.0 ms (Heavy hitch):** `351` (5.09%)
- **Frames > 33.3 ms (Dropped frame):** `135` (1.96%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `22` events (Cumulative stall time: `7.7 s`)
- **Top Severe Freezes:**
  - At game time `62.7s`: stalled for **`0.97s`** (`966.3 ms`)
  - At game time `71.2s`: stalled for **`0.61s`** (`610.2 ms`)
  - At game time `104.1s`: stalled for **`0.51s`** (`509.5 ms`)
  - At game time `29.2s`: stalled for **`0.44s`** (`436.2 ms`)
  - At game time `53.6s`: stalled for **`0.44s`** (`436.2 ms`)
  - At game time `20.2s`: stalled for **`0.43s`** (`428.1 ms`)
  - At game time `21.6s`: stalled for **`0.37s`** (`367.1 ms`)
  - At game time `97.5s`: stalled for **`0.36s`** (`356.0 ms`)
  - At game time `67.4s`: stalled for **`0.34s`** (`336.0 ms`)
  - At game time `72.1s`: stalled for **`0.31s`** (`310.3 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `13.19 ms`
- **Median GPU Render Time:** `14.781 ms`
- **95th percentile GPU Time:** `17.123 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `7361.0 MiB`
- **Mean VRAM Used:** `5133.4 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `YES - SPILL DETECTED`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `45.6%` (Peak: `98.0%`)
- **Average Temperature:** `60.7 °C` (Peak: `69.5 °C`)
- **Average Board Power Draw:** `82.9 W`
- **Average Graphics Clock:** `1568.5 MHz`
