Installation
============

Download this package and ``cd`` into the folder containing the ``setup.py`` file.
Then, in your virtual conda environment, run the command ::

   pip install -e .

All required python packages should install automatically.

The NUFFT lens (``FourierLensNUFFT`` and ``SLMNUFFT``) and
``AngularSpectrumMethod.propagate_to`` need pytorch-finufft, an optional dependency.
The ``nufft`` extra installs it ::

   pip install -e .[nufft]

The ``nufft-cuda`` extra also adds the GPU transform.

The live beam profiler, ``hologradpy.beam_profiler``, needs pyqtgraph and a Qt binding.
Reading its capture and timed series files needs them too. The ``gui`` extra installs
pyqtgraph and PyQt5 ::

   pip install -e .[gui]

pylablib, which drives Thorlabs cameras, installs both already.

To run PyTorch on a GPU, you'll need to install CUDA first and the appropriate PyTorch
distribution.
The `PyTorch install selector <https://pytorch.org/get-started/locally/>`_ gives the
right command for your platform and CUDA version.

The example scripts are in the
`hologradpy-examples <https://github.com/paul-schroff/hologradpy-examples>`_ repository.
Its ``requirements.txt`` installs the HoloGradPy commit the gallery was rendered against.
