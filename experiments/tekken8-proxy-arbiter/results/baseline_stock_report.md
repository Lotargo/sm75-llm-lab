# Benchmark Report: baseline_stock

- **Date:** 2026-12-28 05:39:42
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `97.14`
- **Median FPS:** `60.48`
- **1% Low FPS:** `29.05`
- **0.1% Low FPS:** `9.78`
- **Mean Frametime:** `14.822 ms`
- **Frametime Standard Deviation (Jitter):** `7.559 ms`
- **Frames > 16.7 ms (Stutter):** `13367` (29.81%)
- **Frames > 20.0 ms (Heavy hitch):** `1431` (3.19%)
- **Frames > 33.3 ms (Dropped frame):** `471` (1.05%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `45` events (Cumulative stall time: `115.19 s`)
- **Top Severe Freezes:**
  - At game time `137.6s`: stalled for **`21.73s`** (`21728.5 ms`)
  - At game time `264.5s`: stalled for **`20.1s`** (`20097.1 ms`)
  - At game time `155.5s`: stalled for **`17.84s`** (`17840.1 ms`)
  - At game time `11.3s`: stalled for **`10.6s`** (`10603.7 ms`)
  - At game time `97.4s`: stalled for **`8.41s`** (`8413.2 ms`)
  - At game time `81.3s`: stalled for **`5.92s`** (`5918.8 ms`)
  - At game time `85.6s`: stalled for **`4.34s`** (`4337.3 ms`)
  - At game time `30.9s`: stalled for **`3.43s`** (`3429.0 ms`)
  - At game time `115.2s`: stalled for **`2.26s`** (`2257.6 ms`)
  - At game time `244.4s`: stalled for **`2.01s`** (`2010.5 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `11.725 ms`
- **Median GPU Render Time:** `11.406 ms`
- **95th percentile GPU Time:** `17.582 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `6542.0 MiB`
- **Mean VRAM Used:** `4571.7 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `NO - Stayed within VRAM`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `39.0%` (Peak: `73.0%`)
- **Average Temperature:** `53.7 °C` (Peak: `59.2 °C`)
- **Average Board Power Draw:** `29.9 W`
- **Average Graphics Clock:** `770.6 MHz`
