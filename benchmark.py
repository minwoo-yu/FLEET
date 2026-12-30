#!/usr/bin/env python3
"""
Benchmark script comparing FBP reconstruction speed between LEAP and FLEET
for both 3D Conebeam CT and 2D Fanbeam CT (center row slice).
Based on FLEET/demo.ipynb.
"""

import os
import sys
import csv
import time
import argparse
import numpy as np
import torch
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
        "fleet.cpp", "fleet_fbp.cpp", "fleet_filtering.cpp", "fleet_backproj.cpp", "fleet_project.cpp",
        "filtered_backprojection.cpp", "parameters.cpp", "cpu_utils.cpp",
        "operators.cu", "backprojectors_VD.cu", "backprojectors_SF.cu", "projectors_SF.cu",
        "ramp_filter.cu", "ray_weighting.cu", "cuda_utils.cu"
    ]]
    fleet = load(
        name="fleet_backend",
        sources=sources,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3', '--use_fast_math'],
        extra_include_paths=[os.path.join(script_dir, "include")],
        verbose=False
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark FBP Reconstruction: FLEET vs LEAP (3D Conebeam & 2D Fanbeam)")
    parser.add_argument("--num-runs", "-n", type=int, default=5, help="Number of benchmark iterations (default: 5)")
    parser.add_argument("--warmup", "-w", type=int, default=2, help="Number of warmup iterations (default: 2)")
    parser.add_argument("--numX", type=int, default=512, help="Volume X dimension (default: 512)")
    parser.add_argument("--numY", type=int, default=512, help="Volume Y dimension (default: 512)")
    parser.add_argument("--numZ", type=int, default=512, help="Volume Z dimension (default: 512)")
    parser.add_argument("--numAngles", type=int, default=1024, help="Number of projection angles (default: 1024)")
    parser.add_argument("--numRows", type=int, default=1024, help="Detector rows (default: 1024)")
    parser.add_argument("--numCols", type=int, default=1024, help="Detector cols (default: 1024)")
    parser.add_argument("--output", "-o", type=str, default=os.path.join(script_dir, "benchmark_results.csv"), help="Output CSV path")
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
    phantom_2d = phantom_3d[numZ // 2 : numZ // 2 + 1].clone().tile(numRows, 1, 1)
    print(f"Extracted 2D Fanbeam projection (center row {center_row_idx}). Shape: {projection_2d.shape}")
    print("-" * 75)

    # 4. Setup FLEET Projectors
    # 3D FLEET Projector
    fleet_3d = fleet.Projector()
    fleet_3d.set_conebeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, centerRow, centerCol, sod, sdd, "flat")
    fleet_3d.set_volume(numZ, numY, numX, voxelHeight, voxelWidth, 0.0, 0.0, 0.0)
    fleet_3d.set_angles(phis - np.pi / 2)
    fleet_3d.set_projector("SF")
    fleet_3d.set_accuracy(0.0)

    # 2D FLEET Projector (Center row slice)
    fleet_2d = fleet.Projector()
    fleet_2d.set_fanbeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, 0.0, centerCol, sod, sdd, "flat")
    fleet_2d.set_volume(numRows, numY, numX, voxelHeight, voxelWidth, 0.0, 0.0, 0.0)
    fleet_2d.set_angles(phis - np.pi / 2)
    fleet_2d.set_projector("SF")
    fleet_2d.set_accuracy(0.0)

    # 2D LEAP Projector
    leap_2d = leapctype.tomographicModels()
    leap_2d.set_volume(numX, numY, numRows, voxelWidth=voxelWidth, voxelHeight=voxelHeight)
    leap_2d.set_fanbeam(numAngles, numRows, numCols, pixelHeight, pixelWidth, 0.0, centerCol, phis.cpu().numpy() * 180 / np.pi, sod, sdd)
    leap_2d.set_projector("SF")

    def bench(desc, fn, runs, data=None):
        times = []
        with torch.no_grad():
            for _ in tqdm(range(runs), desc=desc):
                x = data.clone() if data is not None else None
                torch.cuda.synchronize()
                start = time.perf_counter()
                fn(x) if x is not None else fn()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000.0)
        return float(np.mean(times))

    # 5. Warmup
    if args.warmup > 0:
        t_start = time.perf_counter()
        print(f"Running {args.warmup} warmup iterations...")
        with torch.no_grad():
            for _ in range(args.warmup):
                _ = fleet_3d.fbp(projection_3d.clone())
                _ = leap_3d.fbp(projection_3d.clone())
                _ = fleet_2d.fbp(projection_2d.clone())
                _ = leap_2d.fbp(projection_2d.clone())
                _ = fleet_3d.project(phantom_3d)
                _ = leap_3d.project(projection_3d, phantom_3d)
                _ = fleet_2d.project(phantom_2d)
                _ = leap_2d.project(projection_2d, phantom_2d)
        torch.cuda.synchronize()
        print(f"-> Warmup complete in {time.perf_counter() - t_start:.3f} s.")
        print("-" * 75)

    # 6. Benchmark FBP & Forward Projection (3D Conebeam & 2D Fanbeam)
    results = [
        ("3D Conebeam FBP", "3D CBCT FBP",
         f"Vol: {args.numX}×{args.numY}×{args.numZ} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}",
         bench("3D FBP FLEET", fleet_3d.fbp, args.num_runs, projection_3d),
         bench("3D FBP LEAP ", leap_3d.fbp, args.num_runs, projection_3d)),
        ("2D Fanbeam FBP", "2D FBCT FBP",
         f"Vol: {args.numX}×{args.numY}×{args.numRows} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}",
         bench("2D FBP FLEET", fleet_2d.fbp, args.num_runs, projection_2d),
         bench("2D FBP LEAP ", leap_2d.fbp, args.num_runs, projection_2d)),
        ("3D Conebeam FP", "3D CBCT FP",
         f"Vol: {args.numX}×{args.numY}×{args.numZ} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}",
         bench("3D FP  FLEET", lambda: fleet_3d.project(phantom_3d), args.num_runs),
         bench("3D FP  LEAP ", lambda: leap_3d.project(projection_3d, phantom_3d), args.num_runs)),
        ("2D Fanbeam FP", "2D FBCT FP",
         f"Vol: {args.numX}×{args.numY}×{args.numRows} | Proj: {args.numAngles}×{args.numRows}×{args.numCols}",
         bench("2D FP  FLEET", lambda: fleet_2d.project(phantom_2d), args.num_runs),
         bench("2D FP  LEAP ", lambda: leap_2d.project(projection_2d, phantom_2d), args.num_runs)),
    ]

    print("\n" + "=" * 75)
    rows = [["name", "short_title", "geometry", "fleet_ms", "leap_ms", "fleet_fps", "leap_fps", "speedup"]]
    for name, short_title, geom_txt, fleet_avg, leap_avg in results:
        fleet_fps = 1000.0 / fleet_avg if fleet_avg > 0 else 0
        leap_fps = 1000.0 / leap_avg if leap_avg > 0 else 0
        speedup = leap_avg / fleet_avg if fleet_avg > 0 else 0
        rows.append([name, short_title, geom_txt, f"{fleet_avg:.4f}", f"{leap_avg:.4f}", f"{fleet_fps:.4f}", f"{leap_fps:.4f}", f"{speedup:.4f}"])
        print(f"{name:16s} -> FLEET: {fleet_avg:.2f} ms ({fleet_fps:.2f} FPS) | LEAP: {leap_avg:.2f} ms ({leap_fps:.2f} FPS) | Speedup: {speedup:.2f}x")
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(zip(*rows))
    print("=" * 75)
    print(f"Benchmark results saved to: {args.output}")


if __name__ == "__main__":
    main()
