from setuptools import find_packages, setup

name = "hologradpy"
author = "Paul Schroff"
author_email = "paul.schroff@strath.ac.uk"
description = (
    "Accurate SLM holography from a calibrated, differentiable model of the "
    "optical setup."
)
license = "LGPL-3.0-only"
url = "https://github.com/paul-schroff/hologradpy"
requirements = [
    "numpy >= 1.26",
    "scipy",
    "matplotlib",
    "torch",
    "opencv-python",
    "checkerboard",
    "pillow",
    "tqdm",
    "asdf",
    "einops",
    "array_api_compat",
    "jaxtyping",
]

extras = {
    "nufft": [
        "pytorch-finufft==0.1.0",
        "finufft==2.5.1",
    ],
    # Adds the GPU transform. pytorch-finufft uses it automatically when
    # present.
    "nufft-cuda": [
        "pytorch-finufft==0.1.0",
        "finufft==2.5.1",
        "cufinufft==2.5.1",
    ],
    # The live beam profiler
    "gui": [
        "pyqtgraph >= 0.14",
        "PyQt5",
    ],
    # slmsuite's drivers, through the adapters in hologradpy.hardware.slmsuite.
    # 0.5 removed Camera.default_shape and made the shape and woi of a camera
    # read-only, which is set by the slmsuite adapter.
    "slmsuite": [
        "slmsuite<0.5",
    ],
}

setup(
    name=name,
    author=author,
    author_email=author_email,
    description=description,
    license=license,
    url=url,
    packages=find_packages(include=["hologradpy", "hologradpy.*"]),
    # The type marker, and the beam profiler's style sheet and icons.
    package_data={
        "hologradpy": ["py.typed"],
        "hologradpy.beam_profiler": ["style/*"],
    },
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require=extras,
)
