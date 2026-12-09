"""Modules that model the behaviour and the imperfections of real apparatus.

They add the realism of an actual setup to the idealized optical elements. Stray
laser-speckle background (:class:`BackgroundScatter`) and frame-to-frame beam pointing
and power fluctuations (:class:`PointingInstability`, :class:`PowerInstability`) are
OpticsModules. The detector response (:class:`CameraSensor`) converts the field at the
end of a model into counts. They are used to build the simulated camera in
:mod:`hologradpy.hardware`.
"""

from .background_scatter import BackgroundScatter
from .pointing_instability import PointingInstability
from .power_instability import PowerInstability
from .camera_sensor import CameraSensor

__all__ = [
    "BackgroundScatter",
    "PointingInstability",
    "PowerInstability",
    "CameraSensor",
]
