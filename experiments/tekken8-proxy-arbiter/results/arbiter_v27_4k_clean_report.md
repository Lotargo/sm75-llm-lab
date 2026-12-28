# Benchmark Report: arbiter_v27_4k_clean

- **Date:** 2026-12-28 16:31:16
- **Hardware:** i7-10750H, RTX 2070 Super Mobile 8GB (SM75)
- **Target Binary:** Polaris-Win64-Shipping.exe

## Frametime & Frame-Pacing Metrics

- **Mean FPS:** `93.37`
- **Median FPS:** `59.85`
- **1% Low FPS:** `20.53`
- **0.1% Low FPS:** `8.08`
- **Mean Frametime:** `17.159 ms`
- **Frametime Standard Deviation (Jitter):** `10.502 ms`
- **Frames > 16.7 ms (Stutter):** `3007` (40.87%)
- **Frames > 20.0 ms (Heavy hitch):** `1811` (24.61%)
- **Frames > 33.3 ms (Dropped frame):** `268` (3.64%)

## Macro Freezes & Loading Stalls (>200 ms)
- **Total Major Stalls:** `11` events (Cumulative stall time: `12.44 s`)
- **Top Severe Freezes:**
  - At game time `35.0s`: stalled for **`7.42s`** (`7417.6 ms`)
  - At game time `43.2s`: stalled for **`1.45s`** (`1448.9 ms`)
  - At game time `85.5s`: stalled for **`0.9s`** (`904.3 ms`)
  - At game time `43.9s`: stalled for **`0.76s`** (`759.7 ms`)
  - At game time `122.0s`: stalled for **`0.38s`** (`376.0 ms`)
  - At game time `119.1s`: stalled for **`0.3s`** (`300.1 ms`)
  - At game time `51.4s`: stalled for **`0.29s`** (`294.2 ms`)
  - At game time `37.5s`: stalled for **`0.27s`** (`268.8 ms`)
  - At game time `36.0s`: stalled for **`0.24s`** (`238.9 ms`)
  - At game time `121.3s`: stalled for **`0.23s`** (`226.7 ms`)

## D3D12 Render vs CPU Timing
- **Mean GPU Render Time:** `14.226 ms`
- **Median GPU Render Time:** `12.856 ms`
- **95th percentile GPU Time:** `29.98 ms`

## VRAM Dynamics
- **Peak VRAM Used:** `7461.0 MiB`
- **Mean VRAM Used:** `5306.3 MiB`
- **PCIe Eviction / Spill Risk (>6.8 GiB):** `YES - SPILL DETECTED`

## GPU Telemetry (RTX 2070 Super Mobile)
- **Average GPU Utilization:** `50.8%` (Peak: `100.0%`)
- **Average Temperature:** `63.3 °C` (Peak: `73.4 °C`)
- **Average Board Power Draw:** `83.6 W`
- **Average Graphics Clock:** `1595.7 MHz`
