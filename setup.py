from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="fleet",
    version="1.0.0",
    packages=["fleet"],
    package_dir={"fleet": "."},
    ext_modules=[
        CUDAExtension(
            "fleet_backend",
            [
                "src/fleet.cpp",
                "src/fleet_fbp.cpp",
                "src/fleet_filtering.cpp",
                "src/fleet_backproj.cpp",
                "src/fleet_project.cpp",
                "src/filtered_backprojection.cpp",
                "src/projectors.cpp",
                "src/parameters.cpp",
                "src/cpu_utils.cpp",
                "src/operators.cu",
                "src/backprojectors_VD.cu",
                "src/backprojectors_SF.cu",
                "src/projectors_SF.cu",
                "src/ramp_filter.cu",
                "src/ray_weighting.cu",
                "src/cuda_utils.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "--use_fast_math"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

# pip install . --no-build-isolation
