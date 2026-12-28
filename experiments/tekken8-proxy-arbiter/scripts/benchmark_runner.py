#!/usr/bin/env python3
"""
Tekken 8 SM75 Baseline & Performance Arbiter Benchmarking Harness
Captures:
- Full frame-pacing metrics via Intel PresentMon ETW (msBetweenPresents, msGPUTime, msCPUBusy, dropped frames)
- High-frequency VRAM and GPU telemetry via nvidia-smi (memory.used, clocks, power, thermals)
- Thread snapshot data of Polaris-Win64-Shipping.exe
- Generates statistical summaries and high-resolution frametime/VRAM charts
"""

import os
import sys
import time
import shutil
import subprocess
import argparse
import json
import csv
from pathlib import Path
import numpy as np

PRESENTMON_DEFAULT_PATH = os.environ.get("PRESENTMON_PATH") or shutil.which("presentmon.exe") or "presentmon.exe"
DEFAULT_GAME_DIR = Path(
    os.environ.get("TEKKEN8_DIR", r"C:\Program Files (x86)\Steam\steamapps\common\TEKKEN 8")
)
TARGET_PROCESS_NAME = "Polaris-Win64-Shipping.exe"

def find_running_pid(process_name=TARGET_PROCESS_NAME):
    try:
        output = subprocess.check_output(
            ["tasklist", "/FI", f"IMAGENAME eq {process_name}", "/FO", "CSV", "/NH"],
            text=True, stderr=subprocess.DEVNULL
        )
        for line in output.strip().splitlines():
            parts = [p.strip(' "') for p in line.split('","')]
            if len(parts) >= 2 and parts[0].lower() == process_name.lower():
                return int(parts[1])
    except Exception:
        pass
    return None

def start_gpu_logger(output_path, interval_ms=250):
    cmd = [
        "nvidia-smi",
        "--query-gpu",
        "timestamp,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw,clocks.current.graphics,clocks.current.memory",
        "--format=csv,nounits",
        "-lms",
        str(interval_ms)
    ]
    f = open(output_path, "w", buffering=1, encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    return proc, f

def start_presentmon(pm_path, output_path, target_process=TARGET_PROCESS_NAME):
    cmd = [
        pm_path,
        "--process_name", target_process,
        "--output_file", str(output_path),
        "--stop_existing_session",
        "--terminate_on_proc_exit",
        "--no_console_stats"
    ]
    proc = subprocess.Popen(cmd)
    time.sleep(0.5)
    if proc.poll() is not None and proc.returncode != 0:
        print(f"[!] PresentMon exited early (code {proc.returncode}). Run this script from an Administrator terminal or add your user to 'Performance Log Users' to capture ETW frametimes.")
    return proc

def capture_thread_snapshot(pid, output_path):
    ps_cmd = f"""
    Get-Process -Id {pid} | Select-Object -ExpandProperty Threads | 
    Select-Object Id, PriorityLevel, BasePriority, ThreadState, WaitReason, 
                  @{{Name='TotalMs'; Expression={{$_.TotalProcessorTime.TotalMilliseconds}}}},
                  @{{Name='UserMs'; Expression={{$_.UserProcessorTime.TotalMilliseconds}}}} |
    ConvertTo-Json -Depth 2
    """
    try:
        res = subprocess.check_output(["powershell", "-NoProfile", "-Command", ps_cmd], text=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(res)
    except Exception as e:
        print(f"[!] Warning: thread snapshot error: {e}")

def analyze_and_report(pm_csv_path, gpu_csv_path, report_prefix, out_dir):
    print(f"\n[*] Processing benchmark data...")
    summary = {
        "benchmark_id": report_prefix,
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hardware": "i7-10750H, RTX 2070 Super Mobile 8GB (SM75)",
        "target_process": TARGET_PROCESS_NAME
    }

    # 1. Parse PresentMon CSV
    frametimes = []
    gpu_times = []
    cpu_busy_times = []
    macro_freezes = [] # Freezes > 200 ms (loading screens, shader compiles, network timeouts)

    if os.path.exists(pm_csv_path) and os.path.getsize(pm_csv_path) > 0:
        # Wait up to 10s if file is temporarily locked by terminating process
        file_obj = None
        for _ in range(20):
            try:
                file_obj = open(pm_csv_path, "r", encoding="utf-8", errors="ignore")
                break
            except PermissionError:
                time.sleep(0.5)
        
        if file_obj:
            with file_obj as f:
                reader = csv.DictReader(f)
                for row in reader:
                    try:
                        # msBetweenPresents or MsBetweenPresents
                        dt = row.get("MsBetweenPresents") or row.get("msBetweenPresents")
                        if dt and dt != "NA":
                            v = float(dt)
                            if v > 200.0:
                                t_ms = float(row.get("TimeInMs", 0) or 0)
                                macro_freezes.append({
                                    "timestamp_sec": round(t_ms / 1000.0, 1),
                                    "duration_sec": round(v / 1000.0, 2),
                                    "duration_ms": round(v, 1)
                                })
                            elif v >= 1.0:
                                frametimes.append(v)
                        
                        gt = row.get("MsGPUTime") or row.get("msGPUTime")
                        if gt and gt != "NA":
                            v = float(gt)
                            if 0.1 <= v <= 100.0:
                                gpu_times.append(v)

                        ct = row.get("MsCPUBusy") or row.get("msCPUBusy")
                        if ct and ct != "NA":
                            v = float(ct)
                            if 0.1 <= v <= 100.0:
                                cpu_busy_times.append(v)
                    except Exception:
                        continue

    if frametimes:
        ft = np.array(frametimes)
        fps = 1000.0 / ft
        total_frames = len(ft)
        mean_fps = float(np.mean(fps))
        median_fps = float(np.median(fps))
        p99_low_fps = float(np.percentile(fps, 1.0)) # 1% low
        p999_low_fps = float(np.percentile(fps, 0.1)) # 0.1% low
        
        mean_ft = float(np.mean(ft))
        median_ft = float(np.median(ft))
        std_ft = float(np.std(ft))
        
        # Jitter metrics around 16.666 ms
        spikes_17ms = int(np.sum(ft > 17.0))
        spikes_20ms = int(np.sum(ft > 20.0))
        spikes_33ms = int(np.sum(ft > 33.3))
        
        summary["frametimes"] = {
            "total_frames": total_frames,
            "mean_fps": round(mean_fps, 2),
            "median_fps": round(median_fps, 2),
            "one_percent_low_fps": round(p99_low_fps, 2),
            "zero_point_one_percent_low_fps": round(p999_low_fps, 2),
            "mean_frametime_ms": round(mean_ft, 3),
            "median_frametime_ms": round(median_ft, 3),
            "frametime_std_ms": round(std_ft, 3),
            "spikes_over_17ms_count": spikes_17ms,
            "spikes_over_17ms_pct": round(spikes_17ms / total_frames * 100, 2),
            "spikes_over_20ms_count": spikes_20ms,
            "spikes_over_20ms_pct": round(spikes_20ms / total_frames * 100, 2),
            "spikes_over_33ms_count": spikes_33ms,
            "spikes_over_33ms_pct": round(spikes_33ms / total_frames * 100, 2)
        }
        if macro_freezes:
            total_freeze_time = sum(f["duration_sec"] for f in macro_freezes)
            summary["macro_freezes"] = {
                "count": len(macro_freezes),
                "total_freeze_sec": round(total_freeze_time, 2),
                "top_freezes": sorted(macro_freezes, key=lambda x: x["duration_sec"], reverse=True)[:10]
            }
        if gpu_times:
            summary["gpu_render_time"] = {
                "mean_ms": round(float(np.mean(gpu_times)), 3),
                "median_ms": round(float(np.median(gpu_times)), 3),
                "p95_ms": round(float(np.percentile(gpu_times, 95)), 3)
            }
        if cpu_busy_times:
            summary["cpu_busy_time"] = {
                "mean_ms": round(float(np.mean(cpu_busy_times)), 3),
                "median_ms": round(float(np.median(cpu_busy_times)), 3)
            }
    else:
        print("[!] No frametime samples recorded in PresentMon CSV.")

    # 2. Parse GPU CSV
    vram_samples = []
    gpu_util_samples = []
    gpu_temp_samples = []
    gpu_power_samples = []
    gpu_clock_samples = []
    
    if os.path.exists(gpu_csv_path) and os.path.getsize(gpu_csv_path) > 0:
        with open(gpu_csv_path, "r", encoding="utf-8", errors="ignore") as f:
            reader = csv.reader(f)
            header = None
            for row in reader:
                if not row or len(row) < 5:
                    continue
                if "timestamp" in row[0]:
                    header = [c.strip() for c in row]
                    continue
                try:
                    # [timestamp, memory.used, memory.free, memory.total, utilization.gpu, temp, power, clk_gr, clk_mem]
                    vram_used = float(row[1].strip().split()[0])
                    vram_free = float(row[2].strip().split()[0])
                    util = float(row[4].strip().split()[0])
                    temp = float(row[5].strip().split()[0])
                    pwr = float(row[6].strip().split()[0])
                    clk = float(row[7].strip().split()[0])
                    
                    vram_samples.append(vram_used)
                    gpu_util_samples.append(util)
                    gpu_temp_samples.append(temp)
                    gpu_power_samples.append(pwr)
                    gpu_clock_samples.append(clk)
                except Exception:
                    continue

    if vram_samples:
        summary["vram"] = {
            "peak_used_mib": round(float(np.max(vram_samples)), 1),
            "mean_used_mib": round(float(np.mean(vram_samples)), 1),
            "min_used_mib": round(float(np.min(vram_samples)), 1),
            "spill_risk_over_6800mib": bool(np.max(vram_samples) > 6800.0)
        }
        summary["gpu_telemetry"] = {
            "mean_util_pct": round(float(np.mean(gpu_util_samples)), 1),
            "max_util_pct": round(float(np.max(gpu_util_samples)), 1),
            "mean_temp_c": round(float(np.mean(gpu_temp_samples)), 1),
            "max_temp_c": round(float(np.max(gpu_temp_samples)), 1),
            "mean_power_w": round(float(np.mean(gpu_power_samples)), 1),
            "mean_clock_mhz": round(float(np.mean(gpu_clock_samples)), 1)
        }

    # Save summary JSON
    json_path = out_dir / f"{report_prefix}_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[+] Summary saved: {json_path}")

    # Save Markdown report
    md_path = out_dir / f"{report_prefix}_report.md"
    md_content = generate_markdown_report(summary)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[+] Markdown report saved: {md_path}")

    # Generate Chart if matplotlib is available
    chart_path = out_dir / f"{report_prefix}_charts.png"
    try:
        import matplotlib.pyplot as plt
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=False)
        fig.suptitle(f"Tekken 8 SM75 Performance Profile: {report_prefix}", fontsize=14, fontweight='bold')

        # 1. Frametime Plot
        if frametimes:
            ax1.plot(frametimes, color='#007acc', alpha=0.7, linewidth=0.8, label='Frametime (ms)')
            ax1.axhline(y=16.666, color='red', linestyle='--', linewidth=1.2, label='16.66 ms (60 FPS budget)')
            ax1.axhline(y=20.0, color='orange', linestyle=':', linewidth=1.0, label='20.0 ms threshold')
            ax1.set_ylabel('Frametime (ms)')
            ax1.set_ylim(bottom=10, top=max(35, min(60, np.percentile(frametimes, 99.8) * 1.2)))
            ax1.set_title(f"Frametime Flatline & Jitter (Mean: {summary['frametimes']['mean_fps']} FPS | 1% Low: {summary['frametimes']['one_percent_low_fps']} FPS)")
            ax1.legend(loc='upper right')
            ax1.grid(True, linestyle='--', alpha=0.4)

        # 2. VRAM Usage Plot
        if vram_samples:
            ax2.plot(vram_samples, color='#e056fd', linewidth=1.5, label='Allocated VRAM (MiB)')
            ax2.axhline(y=5324, color='green', linestyle='--', linewidth=1.2, label='Target 5.2 GiB Cap')
            ax2.axhline(y=6800, color='crimson', linestyle='--', linewidth=1.2, label='6.8 GiB Usable Limit')
            ax2.set_ylabel('VRAM (MiB)')
            ax2.set_xlabel('Sample Index (250 ms ticks)')
            ax2.set_ylim(bottom=min(1000, np.min(vram_samples) * 0.9), top=8192)
            ax2.set_title(f"VRAM Dynamics (Peak: {summary.get('vram', {}).get('peak_used_mib', 0)} MiB)")
            ax2.legend(loc='lower right')
            ax2.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout()
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"[+] Performance chart saved: {chart_path}")
    except Exception as e:
        print(f"[!] Warning: chart generation error: {e}")

    return summary

def generate_markdown_report(s):
    lines = [
        f"# Benchmark Report: {s.get('benchmark_id')}",
        "",
        f"- **Date:** {s.get('date')}",
        f"- **Hardware:** {s.get('hardware')}",
        f"- **Target Binary:** {s.get('target_process')}",
        "",
        "## Frametime & Frame-Pacing Metrics",
        ""
    ]
    ft = s.get("frametimes")
    if ft:
        lines.extend([
            f"- **Mean FPS:** `{ft['mean_fps']}`",
            f"- **Median FPS:** `{ft['median_fps']}`",
            f"- **1% Low FPS:** `{ft['one_percent_low_fps']}`",
            f"- **0.1% Low FPS:** `{ft['zero_point_one_percent_low_fps']}`",
            f"- **Mean Frametime:** `{ft['mean_frametime_ms']} ms`",
            f"- **Frametime Standard Deviation (Jitter):** `{ft['frametime_std_ms']} ms`",
            f"- **Frames > 16.7 ms (Stutter):** `{ft['spikes_over_17ms_count']}` ({ft['spikes_over_17ms_pct']}%)",
            f"- **Frames > 20.0 ms (Heavy hitch):** `{ft['spikes_over_20ms_count']}` ({ft['spikes_over_20ms_pct']}%)",
            f"- **Frames > 33.3 ms (Dropped frame):** `{ft['spikes_over_33ms_count']}` ({ft['spikes_over_33ms_pct']}%)",
            ""
        ])
    mf = s.get("macro_freezes")
    if mf:
        lines.extend([
            "## Macro Freezes & Loading Stalls (>200 ms)",
            f"- **Total Major Stalls:** `{mf['count']}` events (Cumulative stall time: `{mf['total_freeze_sec']} s`)",
            "- **Top Severe Freezes:**"
        ])
        for freeze in mf["top_freezes"]:
            lines.append(f"  - At game time `{freeze['timestamp_sec']}s`: stalled for **`{freeze['duration_sec']}s`** (`{freeze['duration_ms']} ms`)")
        lines.append("")
    gpu_rend = s.get("gpu_render_time")
    if gpu_rend:
        lines.extend([
            "## D3D12 Render vs CPU Timing",
            f"- **Mean GPU Render Time:** `{gpu_rend['mean_ms']} ms`",
            f"- **Median GPU Render Time:** `{gpu_rend['median_ms']} ms`",
            f"- **95th percentile GPU Time:** `{gpu_rend['p95_ms']} ms`",
            ""
        ])
    vr = s.get("vram")
    if vr:
        lines.extend([
            "## VRAM Dynamics",
            f"- **Peak VRAM Used:** `{vr['peak_used_mib']} MiB`",
            f"- **Mean VRAM Used:** `{vr['mean_used_mib']} MiB`",
            f"- **PCIe Eviction / Spill Risk (>6.8 GiB):** `{'YES - SPILL DETECTED' if vr['spill_risk_over_6800mib'] else 'NO - Stayed within VRAM'}`",
            ""
        ])
    gt = s.get("gpu_telemetry")
    if gt:
        lines.extend([
            "## GPU Telemetry (RTX 2070 Super Mobile)",
            f"- **Average GPU Utilization:** `{gt['mean_util_pct']}%` (Peak: `{gt['max_util_pct']}%`)",
            f"- **Average Temperature:** `{gt['mean_temp_c']} °C` (Peak: `{gt['max_temp_c']} °C`)",
            f"- **Average Board Power Draw:** `{gt['mean_power_w']} W`",
            f"- **Average Graphics Clock:** `{gt['mean_clock_mhz']} MHz`",
            ""
        ])
    return "\n".join(lines)

def main():
    parser = argparse.ArgumentParser(description="Tekken 8 Performance Benchmark Runner")
    parser.add_argument("--name", default="baseline_stock", help="Run prefix/identifier (e.g. baseline_stock)")
    parser.add_argument("--pm", default=PRESENTMON_DEFAULT_PATH, help="Path to presentmon.exe")
    parser.add_argument("--duration", type=int, default=0, help="Fixed capture duration in seconds (0 = wait for game exit or Enter)")
    parser.add_argument("--launch", action="store_true", help="Launch Tekken 8 automatically")
    parser.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR), help="Path to Tekken 8 root installation folder (or set TEKKEN8_DIR)")
    parser.add_argument("--outdir", default=str(Path(__file__).resolve().parent.parent / "results"))
    args = parser.parse_args()

    game_dir = Path(args.game_dir)
    game_root_exe = game_dir / "TEKKEN 8.exe"
    game_exe_path = game_dir / "Polaris" / "Binaries" / "Win64" / TARGET_PROCESS_NAME

    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pm_csv = out_dir / f"{args.name}_presentmon.csv"
    gpu_csv = out_dir / f"{args.name}_gpu.csv"
    thread_json = out_dir / f"{args.name}_threads.json"

    print("==================================================================")
    print(f" TEKKEN 8 SM75 BENCHMARK HARNESS: {args.name}")
    print("==================================================================")

    game_pid = find_running_pid(TARGET_PROCESS_NAME)
    if not game_pid:
        if args.launch:
            print(f"[*] Launching Tekken 8: {game_root_exe}...")
            try:
                subprocess.Popen([str(game_root_exe)], cwd=str(game_root_exe.parent))
            except Exception as e:
                print(f"[!] Warning launching root exe: {e}")
            
            print("[*] Waiting for Polaris-Win64-Shipping.exe to initialize...")
            for i in range(10):
                time.sleep(1)
                game_pid = find_running_pid(TARGET_PROCESS_NAME)
                if game_pid:
                    break
            
            if not game_pid and game_exe_path.exists():
                print(f"[*] Root launcher taking time, trying direct shipping binary: {game_exe_path}...")
                subprocess.Popen([str(game_exe_path)], cwd=str(game_exe_path.parent))
                for _ in range(30):
                    time.sleep(1)
                    game_pid = find_running_pid(TARGET_PROCESS_NAME)
                    if game_pid:
                        break
        else:
            print(f"[*] Waiting for {TARGET_PROCESS_NAME} to start...")
            print(f"    (Launch Tekken 8 now from desktop or start menu)")
            try:
                while not game_pid:
                    time.sleep(1)
                    game_pid = find_running_pid(TARGET_PROCESS_NAME)
            except KeyboardInterrupt:
                print("\n[!] Aborted by user.")
                sys.exit(0)

    print(f"[+] Found {TARGET_PROCESS_NAME} with PID: {game_pid}")

    # Start GPU logger
    print(f"[*] Starting high-frequency GPU telemetry (250ms interval)...")
    gpu_proc, gpu_file = start_gpu_logger(gpu_csv, interval_ms=250)

    # Start PresentMon
    print(f"[*] Starting PresentMon ETW capture on PID {game_pid}...")
    pm_proc = start_presentmon(args.pm, pm_csv, TARGET_PROCESS_NAME)

    print("\n" + "=" * 66)
    print(f" [RECORDING ACTIVE] Play Tekken 8 normally (Practice / Match / Combo)")
    if args.duration > 0:
        print(f" Recording will run for {args.duration} seconds...")
    else:
        print(f" Recording will continue until the game is closed or you press Ctrl+C")
    print("=" * 66 + "\n")

    start_time = time.time()
    thread_captured = False

    try:
        while True:
            time.sleep(2)
            elapsed = time.time() - start_time
            
            # Capture thread snapshot once the game is well into running (e.g. at 15s)
            if elapsed >= 15 and not thread_captured and game_pid:
                print(f"[*] Capturing engine thread affinity and priority map...")
                capture_thread_snapshot(game_pid, thread_json)
                thread_captured = True

            # Check if game exited
            current_pid = find_running_pid(TARGET_PROCESS_NAME)
            if not current_pid:
                print(f"[*] {TARGET_PROCESS_NAME} has exited.")
                break

            if args.duration > 0 and elapsed >= args.duration:
                print(f"[*] Duration limit ({args.duration}s) reached.")
                break

    except KeyboardInterrupt:
        print("\n[*] Stopping capture upon user request...")

    # Stop loggers
    print("[*] Stopping GPU telemetry...")
    try:
        gpu_proc.terminate()
        gpu_proc.wait(timeout=3)
    except Exception:
        pass
    gpu_file.close()

    print("[*] Ensuring PresentMon flushes data...")
    try:
        pm_proc.terminate()
        pm_proc.wait(timeout=3)
    except Exception:
        pass

    time.sleep(1)

    # Analyze and generate reports
    analyze_and_report(pm_csv, gpu_csv, args.name, out_dir)
    print("\n[+] Benchmark finished successfully!")

if __name__ == "__main__":
    main()
