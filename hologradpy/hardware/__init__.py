from __future__ import annotations

from .camera import (
    Camera,
    CameraOrientation,
    GenTLCamera,
    SimulatedCameraTorch,
    ThorlabsCamera,
)
from .slm import SLM, SimulatedSLMTorch
from ..roi import ROI
from .as_native import as_camera, as_slm
from .phase_and_frame import PhaseAndFrame, PhaseAndFrameVisualizer
from .factory import (
    open_camera,
    open_slm,
    register_camera_backend,
    register_slm_backend,
    available_camera_backends,
    available_slm_backends,
)

from .slmsuite import (
    SLMSuiteCameraAdapter,
    SLMSuiteSLMAdapter,
    register_slmsuite_backends,
)

__all__ = [
    "SimulatedSLMTorch",
    "SimulatedCameraTorch",
    "GenTLCamera",
    "ThorlabsCamera",
    "Camera",
    "CameraOrientation",
    "SLM",
    "ROI",
    "SLMSuiteCameraAdapter",
    "SLMSuiteSLMAdapter",
    "as_camera",
    "as_slm",
    "PhaseAndFrame",
    "PhaseAndFrameVisualizer",
    "open_camera",
    "open_slm",
    "register_camera_backend",
    "register_slm_backend",
    "register_slmsuite_backends",
    "available_camera_backends",
    "available_slm_backends",
]
