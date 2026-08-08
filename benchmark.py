#!/usr/bin/env python3
"""
Benchmark script comparing FBP reconstruction speed between LEAP and FLEET
for both 3D Conebeam CT and 2D Fanbeam CT (center row slice).
Based on FLEET/demo.ipynb.
"""

import os
import sys
import time
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add script directory to sys.path to allow imports when run from other directories
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)

import leapctype

# 1. Import FLEET module
try:
    import fleet
except ImportError:
    from torch.utils.cpp_extension import load
    sources = [os.path.join(script_dir, "src", f) for f in [
        "fleet.cpp", "fleet_fbp.cpp", "fleet_filtering.cpp", "fleet_backproj.cpp",
        "filtered_backprojection.cpp", "projectors.cpp", "parameters.cpp", "cpu_utils.cpp",
        "backprojectors_VD.cu", "backprojectors_SF.cu", "ramp_filter.cu", "ray_weighting.cu", "cuda_utils.cu"
    ]]
    fleet = load(
        name="fleet",
        sources=sources,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3', '--use_fast_math'],
        extra_include_paths=[os.path.join(script_dir, "include")],
        verbose=False
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark FBP Reconstruction: FLEET vs LEAP (3D Conebeam & 2D Fanbeam)")
    parser.add_argument("--num-runs", "-n", type=int, default=10, help="Number of benchmark iterations (default: 20)")
    parser.add_argument("--warmup", "-w", type=int, default=2, help="Number of warmup iterations (default: 2)")
    parser.add_argument("--numX", type=int, default=512, help="Volume X dimension (default: 512)")
    parser.add_argument("--numY", type=int, default=512, help="Volume Y dimension (default: 512)")
    parser.add_argument("--numZ", type=int, default=512, help="Volume Z dimension (default: 512)")
    parser.add_argument("--numAngles", type=int, default=1024, help="Number of projection angles (default: 1024)")
    parser.add_argument("--numRows", type=int, default=1024, help="Detector rows (default: 1024)")
    parser.add_argument("--numCols", type=int, default=1024, help="Detector cols (default: 1024)")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 75)
    print("   FBP RECONSTRUCTION BENCHMARK: LEAP vs FLEET (3D Conebeam & 2D Fanbeam)")
    print("=" * 75)
    print(f"Volume Size: {args.numX} x {args.numY} x {args.numZ}")
    print(f"Projection Size: {args.numAngles} angles x {args.numRows} rows x {args.numCols} cols")
    print(f"Warmup Iterations: {args.warmup}")
    print(f"Benchmark Iterations: {args.num_runs}")
    print("=" * 75)

    # Device check
    if not torch.cuda.is_available():
        print("Error: CUDA is not available!")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    print(f"Using GPU: {device_name}")
    print("-" * 75)

    # 1. Setup Volume & Generate FORBILD Head Phantom via LEAP
    numX, numY, numZ = args.numX, args.numY, args.numZ
    voxelHeight, voxelWidth = 0.5, 0.5

    t_start = time.perf_counter()
    print(f"Generating 3D FORBILD Head Phantom at {numX}x{numY}x{numZ}...")
    
    leap_3d = leapctype.tomographicModels()
    leap_3d.set_volume(numX, numY, numZ, voxelWidth=voxelWidth, voxelHeight=voxelHeight)

    phantom_np = np.zeros((numZ, numY, numX), dtype=np.float32)
    leap_3d.set_FORBILD(phantom_np, includeEar=False)
    phantom_3d = torch.from_numpy(phantom_np).cuda().float()
    
    torch.cuda.synchronize()
    t_phantom = time.perf_counter() - t_start
    print(f"-> Phantom generated in {t_phantom:.3f} s")

    # 2. Setup 3D Conebeam Geometry & Forward Projection via LEAP
    numAngles, numRows, numCols = args.numAngles, args.numRows, args.numCols
    pixelHeight, pixelWidth = 0.5, 0.5
    centerRow = (numRows - 1) / 2.0
    centerCol = (numCols - 1) / 2.0
    phis = torch.from_numpy(np.linspace(0, 2 * np.pi, numAngles, endpoint=False, dtype="float32")).cuda()
    sod, sdd = 500.0, 1000.0

    t_start = time.perf_counter()
    print("Generating 3D Projection via LEAP forward projection...")
    leap_3d.set_conebeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, centerRow, centerCol, phis.cpu().numpy() * 180 / np.pi, sod, sdd)
    leap_3d.set_projector("SF")

    projection_3d = torch.zeros((numAngles, numRows, numCols), dtype=torch.float32).cuda()
    projection_3d = leap_3d.project(projection_3d, phantom_3d)
    torch.cuda.synchronize()
    t_sino = time.perf_counter() - t_start
    print(f"-> 3D Projection generated in {t_sino:.3f} s. Shape: {projection_3d.shape}")
    print("-" * 75)

    # 3. Extract Center Row Slice for 2D Fanbeam
    center_row_idx = numRows // 2
    projection_2d = projection_3d[:, center_row_idx:center_row_idx + 1, :].clone().tile(1, numRows, 1)
    print(f"Extracted 2D Fanbeam projection (center row {center_row_idx}). Shape: {projection_2d.shape}")
    print("-" * 75)

    # 4. Setup FLEET Projectors
    # 3D FLEET Projector
    fleet_3d = fleet.Projector()
    fleet_3d.set_conebeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, centerRow, centerCol, sod, sdd, "flat")
    fleet_3d.set_volume(numZ, numY, numX, voxelHeight, voxelWidth, 0.0, 0.0, 0.0)
    fleet_3d.set_angles(phis - np.pi / 2)
    fleet_3d.set_projector("SF")
    fleet_3d.set_accuracy(1)

    # 2D FLEET Projector (Center row slice)
    fleet_2d = fleet.Projector()
    fleet_2d.set_fanbeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, 0.0, centerCol, sod, sdd, "flat")
    fleet_2d.set_volume(numRows, numY, numX, voxelHeight, voxelWidth, 0.0, 0.0, 0.0)
    fleet_2d.set_angles(phis - np.pi / 2)
    fleet_2d.set_projector("SF")
    fleet_2d.set_accuracy(1)

    # 2D LEAP Projector
    leap_2d = leapctype.tomographicModels()
    leap_2d.set_volume(numX, numY, numRows, voxelWidth=voxelWidth, voxelHeight=voxelHeight)
    leap_2d.set_fanbeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, 0.0, centerCol, phis.cpu().numpy() * 180 / np.pi, sod, sdd)
    leap_2d.set_projector("SF")

    # 5. Warmup
    if args.warmup > 0:
        t_start = time.perf_counter()
        print(f"Running {args.warmup} warmup iterations...")
        for _ in range(args.warmup):
            _ = fleet_3d.fbp(projection_3d.clone())
            _ = leap_3d.fbp(projection_3d.clone())
            _ = fleet_2d.fbp(projection_2d.clone())
            _ = leap_2d.fbp(projection_2d.clone())
        torch.cuda.synchronize()
        t_warmup = time.perf_counter() - t_start
        print(f"-> Warmup complete in {t_warmup:.3f} s.")
        print("-" * 75)

    # 6. Benchmark 3D Conebeam FBP
    print(f"Benchmarking 3D Conebeam FBP ({args.num_runs} iterations)...")
    fleet_3d_times = []
    for _ in tqdm(range(args.num_runs), desc="3D FLEET"):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = fleet_3d.fbp(projection_3d.clone())
        torch.cuda.synchronize()
        end = time.perf_counter()
        fleet_3d_times.append((end - start) * 1000.0)

    leap_3d_times = []
    for _ in tqdm(range(args.num_runs), desc="3D LEAP "):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = leap_3d.fbp(projection_3d.clone())
        torch.cuda.synchronize()
        end = time.perf_counter()
        leap_3d_times.append((end - start) * 1000.0)

    print("-" * 75)

    # 7. Benchmark 2D Fanbeam FBP (Center Row Slice)
    print(f"Benchmarking 2D Fanbeam FBP ({args.num_runs} iterations)...")
    fleet_2d_times = []
    for _ in tqdm(range(args.num_runs), desc="2D FLEET"):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = fleet_2d.fbp(projection_2d.clone())
        torch.cuda.synchronize()
        end = time.perf_counter()
        fleet_2d_times.append((end - start) * 1000.0)

    leap_2d_times = []
    for _ in tqdm(range(args.num_runs), desc="2D LEAP "):
        torch.cuda.synchronize()
        start = time.perf_counter()
        _ = leap_2d.fbp(projection_2d.clone())
        torch.cuda.synchronize()
        end = time.perf_counter()
        leap_2d_times.append((end - start) * 1000.0)

    # 8. Calculate Statistics & FPS
    fleet_3d_avg = np.mean(fleet_3d_times)
    leap_3d_avg = np.mean(leap_3d_times)
    fleet_3d_fps = 1000.0 / fleet_3d_avg if fleet_3d_avg > 0 else 0
    leap_3d_fps = 1000.0 / leap_3d_avg if leap_3d_avg > 0 else 0

    fleet_2d_avg = np.mean(fleet_2d_times)
    leap_2d_avg = np.mean(leap_2d_times)
    fleet_2d_fps = 1000.0 / fleet_2d_avg if fleet_2d_avg > 0 else 0
    leap_2d_fps = 1000.0 / leap_2d_avg if leap_2d_avg > 0 else 0

    speedup_3d = leap_3d_avg / fleet_3d_avg if fleet_3d_avg > 0 else 0
    speedup_2d = leap_2d_avg / fleet_2d_avg if fleet_2d_avg > 0 else 0

    print("\n" + "=" * 75)
    print(f"3D Conebeam FBP  -> FLEET: {fleet_3d_avg:.2f} ms ({fleet_3d_fps:.2f} FPS) | LEAP: {leap_3d_avg:.2f} ms ({leap_3d_fps:.2f} FPS) | Speedup: {speedup_3d:.2f}x")
    print(f"2D Fanbeam FBP   -> FLEET: {fleet_2d_avg:.2f} ms ({fleet_2d_fps:.2f} FPS) | LEAP: {leap_2d_avg:.2f} ms ({leap_2d_fps:.2f} FPS) | Speedup: {speedup_2d:.2f}x")
    print("=" * 75)

    # 9. Separate Subplots using Matplotlib
    labels = ['LEAP', 'FLEET']
    colors = ['#4C72B0', '#2CA02C']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 5.0))

    fig.suptitle(r"LEAP vs $\mathbf{FLEET}$ Benchmark", fontsize=13, fontweight='bold')

    # --- Subplot 1: 3D CBCT ---
    fps_3d = [leap_3d_fps, fleet_3d_fps]
    bars1 = ax1.bar(labels, fps_3d, color=colors, width=0.45, edgecolor='black', linewidth=1.2)
    ax1.set_ylabel('Throughput (FPS)', fontsize=11, fontweight='bold')
    geom_3d = f"Vol: {args.numX}×{args.numY}×{args.numZ} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}"
    ax1.set_title(f'3D CBCT (FLEET: {speedup_3d:.2f}x Faster)\n({geom_3d})', fontsize=10, fontweight='bold')
    ax1.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Set x-ticks and bold FLEET
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=11)
    ax1.get_xticklabels()[1].set_fontweight('bold')
    ax1.get_xticklabels()[1].set_fontsize(12)

    ax1.set_ylim(0, max(fps_3d) * 1.18)
    for i, bar in enumerate(bars1):
        height = bar.get_height()
        font_wt = 'extra bold' if i == 1 else 'bold'
        font_sz = 12 if i == 1 else 10
        ax1.annotate(f'{height:.2f} FPS',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 5),
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=font_sz, fontweight=font_wt)

    # --- Subplot 2: 2D FBCT (Center Row Slice) ---
    fps_2d = [leap_2d_fps, fleet_2d_fps]
    bars2 = ax2.bar(labels, fps_2d, color=colors, width=0.45, edgecolor='black', linewidth=1.2)
    ax2.set_ylabel('Throughput (FPS)', fontsize=11, fontweight='bold')
    geom_2d = f"Vol: {args.numX}×{args.numY}×{args.numRows} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}"
    ax2.set_title(f'2D FBCT (FLEET: {speedup_2d:.2f}x Faster)\n({geom_2d})', fontsize=10, fontweight='bold')
    ax2.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Set x-ticks and bold FLEET
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, fontsize=11)
    ax2.get_xticklabels()[1].set_fontweight('bold')
    ax2.get_xticklabels()[1].set_fontsize(12)

    ax2.set_ylim(0, max(fps_2d) * 1.18)
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        font_wt = 'extra bold' if i == 1 else 'bold'
        font_sz = 12 if i == 1 else 10
        ax2.annotate(f'{height:.2f} FPS',
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 5),
                     textcoords="offset points",
                     ha='center', va='bottom', fontsize=font_sz, fontweight=font_wt)

    plt.tight_layout(rect=[0, 0.03, 1, 0.93])
    
    plot_filename = "benchmark_results.png"
    plot_path = os.path.join(script_dir, plot_filename)
    plt.savefig(plot_path, dpi=300)
    plt.close(fig)
    print(f"\nBenchmark plot saved to: {plot_path}")


if __name__ == "__main__":
    main()
