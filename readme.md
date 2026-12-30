# FLEET: Faster LivermorE Engine for computed Tomography

FLEET is a high-performance PyTorch extension for fast 3D CT (Computed Tomography) reconstruction and processing on NVIDIA GPUs. It provides modular components for Forward Projection, Filtered Backprojection (FBP), standalone filtering, and backprojection.
This was modified based on the [LivermorE AI Projector for Computed Tomography (LEAP)](https://github.com/llnl/LEAP)

## Key Features
- **GPU Acceleration**: Core kernels written in CUDA for massive parallelism.
- **Modular Components**:
  - `fleet.project`: Forward projection.
  - `fleet.fbp`: Complete Filtered Backprojection pipeline.
  - `fleet.filtering`: Projections filtering only (e.g., Ramp filter).
  - `fleet.backproj`: Backprojection.
- **Geometric Flexibility**: Supports various CT geometries including Parallel, Fan, and Cone beam.

## Prerequisites

- **Python**: tested with 3.11.12 version
- **PyTorch**: tested with 2.7.0 version
- **CUDA Toolkit**: tested with 12.8 version
- **Compiler**: tested with GCC 11.4.0 version
- **OS**: currently supports **Linux** only

## Installation & Usage

Access into folder FLEET -> pip install . --no-build-isolation

### Usage

FLEET provides two ways to use its functions. The **Projector class** is the recommended way for high-performance stateful processing.

#### 1. Recommended: Projector Class (similar to LEAP)
```python
import fleet

# Initialize Projector
projector = fleet.Projector()

# 1. Set Geometry (e.g., Cone-beam)
# set_conebeam(numAngles, numRows, numCols, detectorHeight, detectorWidth, centerRow, centerCol, sod, sdd, detectorType)
projector.set_conebeam(numAngles, numRows, numCols, detectorH, detectorW, centerR, centerC, 500.0, 1000.0, "flat") # or "curved"

# 2. Set Reconstruction Volume
# set_volume(numZ, numY, numX, voxelHeight, voxelWidth, offsetZ, offsetY, offsetX)
projector.set_volume(numZ, numY, numX, voxelH, voxelW)

# 3. Set Angles (in radians)
projector.set_angles(phis)

# 4. ETC settings
projector.set_projector("SF") 
# SF (separable footprint-based accurate, but slow) or VD (voxel-driven-based fast, but less accurate, support backprojection only (will be further expanded))
projector.set_accuracy(0)
# CBCT SF backproj only; default is 0 (exact 3-tap for all voxels, recommended for training / matched adjoint gradient).
# e.g., math.pi/2 -> fast 2-tap vertical approx for all voxels; math.pi/6 -> switches to 3-tap only where half-cone angle > 30 deg.
projector.do_offsetScan() 
# (e.g., half detector offset scan; default is False)
projector.do_extrapolation()
# (Optional: replicate-pad detector edges during backproj/FBP for lateral truncation; default is False)
print(projector.summary())
# Summarize geometric parameters

# 5. Execute
projection = projector.project(volume)    # Forward Projection
volume = projector.fbp(projection)         # Filtered BackProjection
# volume = projector.backproj(projection)  # Backprojection only
# projector.filtering(projection)          # Filtering only (in-place)
```


#### 2. Standalone Functions

```python
# Forward Projection
projection = fleet.project(
    volume, phis,                    # Tensors
    (numAngles, numRows, numCols),   # proj_shape
    (pixelHeight, pixelWidth),       # detector_size
    (numZ, numY, numX),              # vol_shape
    (voxelHeight, voxelWidth),       # voxel_size 
    (centerRow, centerCol),          # center
    (sod, sdd),                      # geometry_dist
    (offsetZ, offsetY, offsetX),     # offset
    2, 0                             # geometry (0=CONE, 1=FAN, 2=PARALLEL), detectorType (0=FLAT, 1=CURVED)
)

# Filtered Backprojection
volume = fleet.fbp(
    projection, phis,                # Tensors
    (numAngles, numRows, numCols),   # proj_shape
    (pixelHeight, pixelWidth),       # detector_size
    (numZ, numY, numX),              # vol_shape
    (voxelHeight, voxelWidth),       # voxel_size 
    (centerRow, centerCol),          # center
    (sod, sdd),                      # geometry_dist
    (offsetZ, offsetY, offsetX),     # offset
    2, 0                             # geometry (0=CONE, 1=FAN, 2=PARALLEL), detectorType (0=FLAT, 1=CURVED)
)
```

### 3. Notes

- **Autograd Support:** All four operations (`project`, `backproj`, `filtering`, `fbp`) in both `Projector` and standalone `fleet.*` APIs support PyTorch autograd (exact adjoint gradients) when `requires_grad=True`, enabling iterative reconstruction (e.g., FISTA-TV) and end-to-end deep learning pipelines. When autograd is active, `fbp` and `filtering` run out-of-place without mutating the input tensor (under `torch.no_grad()` or `requires_grad=False`, they modify contiguous `projection` in-place).

- **`do_weight` (`project` / `backproj`):** `backproj` defaults to `do_weight=True` (FBP-weighted backprojection), so `projector.backproj(projector.filtering(g))` matches `projector.fbp(g)`. 
`project` defaults to `do_weight=False`. For iterative reconstruction (IR) that requires the exact adjoint pair (`A`, `A^T`), call `backproj(..., do_weight=False)`. Both `do_weight=False` and `do_weight=True` form exact autograd adjoint pairs between `project` and `backproj`.

- **`reuse_buffer` (`Projector.fbp` / `Projector.backproj`):** Defaults to `False`, returning a fresh output volume on each call so consecutive calls do not overwrite earlier results. Pass `reuse_buffer=True` if reuse the buffer is required to reduce peak VRAM (subsequent calls will overwrite the previously returned tensor; ignored when autograd is active).

- **Batch Support:** All four operations (`project`, `backproj`, `filtering`, `fbp`) accept both 3D tensors (`[numAngles, numRows, numCols]` / `[numZ, numY, numX]`) and 4D batched tensors (`[B, numAngles, numRows, numCols]` / `[B, numZ, numY, numX]`) (for 2D FAN/PARALLEL, stacking samples along numRows/numZ in 3D is faster than 4D batching).

- In FLEET, “SF” is based on [3D Forward and Back-Projection for X-Ray CT Using Separable Footprints](https://ieeexplore.ieee.org/abstract/document/5482021), just like the original LEAP implementation, but with some modifications.
If there is a significant difference between the voxel size and the detector size, I do not recommend using this.
Also, "SF" mode may not be identical to LEAP. 
It includes additional features and differs slightly from LEAP's logic. (In particular, for a strict forward-backward gradient pair in CBCT, keeping the default projector.set_accuracy(0) is recommended.)

## Benchmark Performance

FLEET provides substantial throughput improvements over LEAP on NVIDIA GPUs (tested on the RTX A6000).

![Benchmark Results](benchmark_results.png)

## Citation

If you use FLEET in your research, please cite this paper (A technical paper will be released soon.):

```bibtex
@article{yu2026efficient,
  title={Efficient Noise Context-Aware Representation for Low-Dose CT Denoising},
  author={Yu, Minwoo and Bennett, N Robert and Baek, Jongduk and Wang, Adam S},
  journal={arXiv preprint arXiv:2608.10343},
  year={2026}
}
```
As FLEET is built upon [LEAP](https://github.com/llnl/LEAP), please also consider citing the original LEAP repository.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

