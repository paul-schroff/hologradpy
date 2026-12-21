Installation
============

HoloGradPy runs on PyTorch, so install PyTorch first, with the command the
`PyTorch install selector <https://pytorch.org/get-started/locally/>`_ gives for your
platform and CUDA version. Without it, the command below installs the default PyTorch
wheel from PyPI, which runs on the CPU only on Windows. The PyTorch wheels include the
CUDA libraries, so only the NVIDIA driver is needed to run on a GPU.

Then download this package and ``cd`` into the folder containing the ``setup.py``
file. In your virtual conda environment, run the command ::

   pip install -e .

pip keeps the installed PyTorch, and the other required packages install
automatically.

The NUFFT lens (``FourierLensNUFFT`` and ``SLMNUFFT``) and
``AngularSpectrumMethod.propagate_to`` need pytorch-finufft, an optional dependency.
The ``nufft`` extra installs it ::

   pip install -e .[nufft]

The ``nufft-cuda`` extra also adds the GPU transform.

The live beam profiler, ``hologradpy.beam_profiler``, needs pyqtgraph 0.14 or later and a
Qt binding. Reading its capture and timed series files needs them too. The ``gui`` extra
installs pyqtgraph and PyQt5 ::

   pip install -e .[gui]

Opening slmsuite's camera and SLM drivers through the adapters in
``hologradpy.hardware.slmsuite`` needs slmsuite, an optional dependency. slmsuite
releases before 0.5 are supported by the adapters and installed by the ``slmsuite``
extra ::

   pip install -e .[slmsuite]

The example scripts are in the
`hologradpy-examples <https://github.com/paul-schroff/hologradpy-examples>`_ repository.
Its ``requirements.txt`` installs the HoloGradPy commit the gallery was rendered with.
