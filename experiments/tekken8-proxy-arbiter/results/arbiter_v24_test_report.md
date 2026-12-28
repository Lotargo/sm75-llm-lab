# Benchmark Report: arbiter_v24_test

- **Date:** 2026-12-28 15:29:30
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `72.27`
- **Median FPS:** `60.01`
- **1% Low FPS:** `16.59`
- **0.1% Low FPS:** `6.22`
- **Mean Frametime:** `17.313 ms`
- **Frametime Standard Deviation (Jitter):** `10.389 ms`
- **Frames > 16.7 ms (Stutter):** `6771` (34.88%)
- **Frames > 20.0 ms (Heavy hitch):** `1705` (8.78%)
- **Frames > 33.3 ms (Dropped frame):** `486` (2.5%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `95` events (Cumulative stall time: `49.12 s`)
- **Top Severe Freezes:**
  - At game time `20.0s`: stalled for **`11.25s`** (`11248.5 ms`)
  - At game time `103.4s`: stalled for **`1.7s`** (`1702.3 ms`)
  - At game time `321.9s`: stalled for **`1.36s`** (`1363.3 ms`)
  - At game time `26.4s`: stalled for **`0.95s`** (`945.0 ms`)
  - At game time `167.0s`: stalled for **`0.86s`** (`864.0 ms`)
  - At game time `149.3s`: stalled for **`0.78s`** (`776.3 ms`)
  - At game time `181.0s`: stalled for **`0.7s`** (`695.3 ms`)
  - At game time `197.2s`: stalled for **`0.67s`** (`672.0 ms`)
  - At game time `194.0s`: stalled for **`0.64s`** (`635.1 ms`)
  - At game time `200.8s`: stalled for **`0.55s`** (`553.1 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `15.099 ms`
- **Median GPU Render Time:** `15.883 ms`
- **95th percentile GPU Time:** `21.162 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `7391.0 MiB`
- **Mean VRAM Used:** `4750.1 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `YES - SPILL DETECTED`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `49.8%` (Peak: `100.0%`)
- **Average Temperature:** `67.1 °C` (Peak: `76.3 °C`)
- **Average Board Power Draw:** `87.0 W`
- **Average Graphics Clock:** `1588.2 MHz`
