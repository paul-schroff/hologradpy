from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
import torch
from numpy.typing import NDArray

from ....hardware import Camera, SLM
from ....roi import ROI

from .superpixel_slicer import SuperpixelSlicer
from .visualizer import RasterVisualizationData

from ..abstract import WavefrontCalibratorBase, WavefrontCalibrationData
from ..utils import inpaint
from ....analysis.unwrapping import unwrap_nonuniform

from ...spot_detection import (
    get_diffraction_spot_position,
    background_noise,
)
from ...camera_mapping.coarse_mapping.coarse_mapper import CoarseMapper
from ...camera_mapping.mapping import CameraMapping
from ....optics import SLMFourierLensModel
from ....optics.systems import SLMFFT
from ....optics.complex_amplitude import ComplexAmplitude
from ....fourier_optics import (
    addressable_half_extent,
    central_lobe_width,
    get_focal_spot_radius,
)
from ....grids import (
    get_spatial_grid,
    pixel_frame_vector,
    pixel_to_metres,
    plane_center,
)
from ....profiles.gaussian import Gaussian
from ....profiles.phase import binary_phase_grating

from ....utils import gpu_to_numpy, progress, Timer

from ....analysis.fitting import (
    interferometric_fringes,
    fit_interferometric_fringes,
    optical_lattice_fringes,
    fit_optical_lattice_fringes,
)

_LATTICE_FRAME_AVERAGES = 5
_CORNER_MIN_SNR = 5.0
_AUTOEXPOSURE_SET_FRACTION = 0.9
# The phase unwrapping triangulates the superpixel centres, so it needs at
# least three.
_MIN_VALID_FRINGE_FITS = 3


@dataclass
class _Lattice:
    """The optical lattice that tracks the pointing of the beam over a phase
    scan.

    Attributes:
        roi_size: The ``(height, width)`` of the camera region around the
            lattice.
        center: The ``(column, row)`` camera pixel of the lattice spot.
        separation: The ``(x, y)`` separation of the corner superpixels in
            metres.
        wavenumbers: The ``(x, y)`` wavenumbers of the lattice fringes in
            rad/m, which turn a lattice phase into a displacement on the
            camera.
    """

    roi_size: tuple[int, int]
    center: tuple[float, float]
    separation: tuple[float, float]
    wavenumbers: tuple[float, float]


@dataclass
class _LatticeScan:
    """The optical lattice over a phase scan, and what the scan records of it.

    Attributes:
        lattice: The lattice.
        main_box: The region of the main spot in the frames of the scan.
        lattice_box: The region of the lattice in the frames of the scan.
        grid: The focal-plane ``(x, y)`` grid of the lattice region, for the
            fringe fits.
        images: The captured lattice region for each superpixel.
        fitted_images: The fitted lattice fringes for each superpixel.
    """

    lattice: _Lattice
    main_box: ROI
    lattice_box: ROI
    grid: tuple[NDArray, NDArray]
    images: NDArray
    fitted_images: NDArray


class RasterCalibrator(WavefrontCalibratorBase):
    """Class to calibrate the SLM wavefront using a raster scan."""

    def __init__(
        self,
        slm: SLM,
        camera: Camera,
        focal_length: float,
        device: torch.device | None = None,
        autoexposure_max_iterations: int = 5,
    ) -> None:
        super().__init__(slm, camera, device)
        self.focal_length = focal_length
        self.autoexposure_max_iterations = autoexposure_max_iterations
        self._camera_mapping: CameraMapping | None = None
        self._slm_camera_model: SLMFourierLensModel | None = None
        self.power_reference: NDArray[np.float64] | None = None

    @property
    def _model(self) -> SLMFourierLensModel:
        """The model of the setup. Without a supplied one, an ideal model of
        :attr:`focal_length`
        (:meth:`~hologradpy.optics.systems.SLMFFT.from_slm`) samples the focal
        plane near the camera pitch.
        """
        if self._slm_camera_model is None:
            self._slm_camera_model = SLMFFT.from_slm(
                self.slm,
                self.focal_length,
                self.camera.pixel_size,
                self.device,
            )
        return self._slm_camera_model

    @property
    def camera_mapping(self) -> CameraMapping:
        """The mapping between the camera pixels and the model's output pixels.
        A scan measures a coarse mapping when none was supplied.

        Raises:
            RuntimeError: No mapping was supplied and no scan has run.
        """
        if self._camera_mapping is None:
            raise RuntimeError(
                "The calibrator has no camera mapping. Pass one to a scan, or "
                "run a scan to measure a coarse mapping."
            )
        return self._camera_mapping

    @camera_mapping.setter
    def camera_mapping(self, mapping: CameraMapping) -> None:
        self._camera_mapping = mapping

    def _ensure_camera_mapping(
        self,
        camera_mapping: CameraMapping | None,
        slm_camera_model: SLMFourierLensModel | None,
    ) -> None:
        """Populate ``self.camera_mapping``, running a :class:`CoarseMapper` on
        :attr:`_model` when no mapping is supplied.

        A supplied model is kept in ``self._slm_camera_model``. It runs once if
        it has not run yet, since its output geometry is built on the first
        pass.
        """
        if slm_camera_model is not None:
            model_focal_length = slm_camera_model.focal_length
            if not np.isclose(model_focal_length, self.focal_length):
                raise ValueError(
                    f"slm_camera_model has focal_length {model_focal_length}, "
                    f"but this calibrator was built with {self.focal_length}. "
                    "They describe the same lens, so a difference means one "
                    "of them is wrong."
                )
            self._slm_camera_model = slm_camera_model.build()
        if camera_mapping is not None:
            camera_mapping.check_camera(self.camera)
            self._camera_mapping = camera_mapping
            return
        self._camera_mapping = CoarseMapper(
            self.slm, self.camera, self._model
        ).map_camera()

    def _addressable_half_extent(self) -> tuple[float, float]:
        """The focal-plane addressable half-extent ``(x, y)`` in metres,
        computed from the SLM pitch and the focal length directly.
        """
        return addressable_half_extent(
            float(self.slm.wavelength), self.focal_length, self.slm.pixel_size
        )

    def _orientation_matrix(self) -> NDArray[np.float64]:
        """The ``(2, 2)`` map from camera-plane metres to focal-plane metres
        along the model axes.

        It is the inverse of the linear part of :attr:`camera_mapping`
        (:attr:`~hologradpy.calibration.camera_mapping.CameraMapping.sensor_pixels_per_metre`),
        taken in camera-plane metres. A step of one sensor column moves the
        camera-plane x by the camera pitch, and a step of one row moves the
        camera-plane y by minus the pitch
        (:func:`~hologradpy.grids.pixel_frame_vector`). It carries the
        rotation, the mirror and the magnification between the focal plane and
        the sensor. The tilts, the corner steering and the fringe and lattice
        fit grids all use it.

        Raises:
            ValueError: The camera mapping records no output plane.
        """
        # Sensor (column, row) pixels per focal-plane metre along the
        # focal-plane x and y.
        pixels_per_metre = np.asarray(
            self.camera_mapping.sensor_pixels_per_metre
        )
        # Camera-plane metres (x, y) per sensor (column, row) step.
        camera_metres_per_pixel = np.diag(
            pixel_frame_vector(
                (self.camera.pixel_size[1], self.camera.pixel_size[0])
            )
        )
        return np.linalg.inv(camera_metres_per_pixel @ pixels_per_metre)

    def _orient_grid(self, grid: Sequence[NDArray]) -> tuple[NDArray, NDArray]:
        """Carry a camera-plane ``(x, y)`` grid in metres into focal-plane
        metres along the model axes, through :meth:`_orientation_matrix`.

        The fringe and lattice models take focal-plane coordinates, since the
        focal length and the superpixel separation set their fringe frequency.
        """
        matrix = self._orientation_matrix()
        grid_x, grid_y = grid
        return (
            matrix[0, 0] * grid_x + matrix[0, 1] * grid_y,
            matrix[1, 0] * grid_x + matrix[1, 1] * grid_y,
        )

    def _diagonal_direction(self) -> NDArray[np.float64]:
        """Unit 45/135/225/315 deg diagonal pointing from the zeroth order
        toward the sensor center (away from the DC). Shared by the main and
        lattice placements so both sit at the same angle.
        """
        zeroth = np.asarray(self.camera_mapping.zeroth_order_position)
        height, width = self.camera.sensor_resolution
        center = np.array(plane_center((height, width)), dtype=float)
        signs = np.sign(center - zeroth)
        # tie (DC on a center line) -> positive diagonal
        signs[signs == 0] = 1.0
        return signs / np.sqrt(2.0)

    def _auto_phase_tilt(
        self,
        camera_roi_size: tuple[int, int],
        clearance: float,
        direction: NDArray[np.float64],
        or_farthest: bool = False,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The linear-phase tilt in focal-plane metres that places the pattern
        on the sensor along ``direction`` from the zeroth order.

        The pattern sits as close to the sensor centre as ``clearance`` allows.
        ``clearance`` is the minimum distance of the pattern from the zeroth
        order, in camera pixels. The tilt is the image-plane position of the
        target, measured from the zeroth order
        (:meth:`~hologradpy.calibration.camera_mapping.CameraMapping.sensor_to_image_plane`).

        If no place along ``direction`` clears the zeroth order and fits on the
        sensor:

        - If ``or_farthest`` is True, the pattern sits at the place that fits
          farthest from the zeroth order, with a warning.
        - Otherwise, the method raises a ValueError.

        Returns ``(tilt, target_camera_pixel)``, the pixel as
        ``(column, row)``.
        """
        mapping = self.camera_mapping
        zeroth = np.asarray(mapping.zeroth_order_position)
        height, width = self.camera.sensor_resolution
        center = np.array(plane_center((height, width)), dtype=float)
        camera_pitch = np.asarray(
            [self.camera.pixel_size[1], self.camera.pixel_size[0]]
        )  # (x, y)

        # Keep the pattern ROI, plus three focal-spot radii, inside the sensor.
        focal_spot_radius = float(abs(mapping.spot_fit.waist))
        roi_height, roi_width = camera_roi_size
        margin = (
            np.array([roi_width, roi_height]) / 2
            + 3.0 * focal_spot_radius / camera_pitch.min()
        )
        low = margin
        high = np.array([width - 1, height - 1]) - margin
        if np.any(high < low):
            raise ValueError(
                "The interference-pattern ROI does not fit on the sensor. Use "
                "larger superpixels or a smaller camera_roi_size."
            )

        # The stretch of the diagonal inside that box. direction has
        # +-1/sqrt(2) components, so there is no zero-division.
        crossings = np.stack(
            [(low - zeroth) / direction, (high - zeroth) / direction]
        )
        t_enter = max(float(crossings.min(axis=0).max()), clearance)
        t_exit = float(crossings.max(axis=0).min())
        if t_enter <= t_exit:
            # As close to the sensor center as the clearance and sensor allow.
            t_center = float(direction @ (center - zeroth))
            target = (
                zeroth + float(np.clip(t_center, t_enter, t_exit)) * direction
            )
        elif or_farthest:
            # Along each axis, the farther bound.
            target = np.where(high - zeroth > zeroth - low, high, low)
            warnings.warn(
                "No place on the diagonal clears the zeroth order by "
                f"{clearance:.0f} px and fits on the sensor. The pattern sits "
                f"{np.linalg.norm(target - zeroth):.0f} px from it, as far as "
                "fits.",
                stacklevel=3,
            )
        else:
            raise ValueError(
                "No diagonal location clears the zeroth order by "
                f"{clearance:.0f} px and still fits on the sensor. Use a "
                "larger sensor or a smaller ROI."
            )

        tilt = mapping.sensor_to_image_plane([target])[0]

        # Clamp into the SLM's Nyquist-addressable reach (direction preserved).
        # TODO: Remove hardcoded 0.9
        limit = 0.9 * np.asarray(self._addressable_half_extent())
        scale = min(
            1.0, float(np.min(limit / np.maximum(np.abs(tilt), 1e-12)))
        )
        tilt = tilt * scale
        return (float(tilt[0]), float(tilt[1])), (
            float(target[0]),
            float(target[1]),
        )

    def _ensure_and_place_main(
        self,
        camera_roi_size: tuple[int, int],
        camera_mapping: CameraMapping | None,
        slm_camera_model: SLMFourierLensModel | None,
    ) -> tuple[tuple[float, float], tuple[float, float], NDArray[np.float64]]:
        """Ensure a coarse mapping and place the main interference pattern
        centrally along the shared diagonal, clearing the zeroth order by two
        interference- pattern ROI widths (``camera_roi_size``, not the combined
        lattice+pattern window). If no place on the diagonal does, the pattern
        sits as far from the zeroth order as fits. Returns
        ``(tilt, target, direction)`` so the lattice can reuse the direction
        and the main target.
        """
        if self._camera_mapping is None:
            self._ensure_camera_mapping(camera_mapping, slm_camera_model)
        direction = self._diagonal_direction()
        clearance = 2.0 * max(camera_roi_size)
        tilt, target = self._auto_phase_tilt(
            camera_roi_size, clearance, direction, or_farthest=True
        )
        return tilt, target, direction

    def _auto_lattice_tilt(
        self,
        main_target: tuple[float, float] | None,
        camera_roi_size: tuple[int, int],
        lattice_roi_size: tuple[int, int],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """Place a spot on the same diagonal from the zeroth order as the main
        pattern but beyond it, so its detection window clears the DC. Used for
        the optical lattice (measure_phase) and the power-reference spot
        (measure_intensity). Returns ``(tilt, target)``.

        ``main_target`` is the main spot's camera pixel, used to sit beyond it;
        ``None`` falls back to one ROI width from the DC.
        """
        if self._camera_mapping is None:
            self._ensure_camera_mapping(None, None)
        direction = self._diagonal_direction()
        zeroth = np.asarray(self.camera_mapping.zeroth_order_position)
        main_distance = (
            float(np.linalg.norm(np.asarray(main_target) - zeroth))
            if main_target is not None
            else 1.0 * max(camera_roi_size)
        )
        # Beyond the main ROI, and far enough that the corner-steering
        # detection window (~4 * the lattice ROI, so ~2 * its half-width)
        # clears the DC.
        lattice_clearance = (
            main_distance + max(camera_roi_size) + 2.0 * max(lattice_roi_size)
        )
        return self._auto_phase_tilt(
            lattice_roi_size, lattice_clearance, direction
        )

    def get_blazed_grating(
        self,
        linear_phase_tilt: tuple[float, float],
    ) -> NDArray[np.float64]:
        """The linear phase that steers the spot by ``linear_phase_tilt``,
        ``(x, y)`` in focal-plane metres
        (:meth:`~hologradpy.optics.systems.SLMFourierLensModel.steering_phase`).
        """
        return gpu_to_numpy(self._model.steering_phase(linear_phase_tilt))

    def calibrate_lattice_corner_tilts(
        self,
        corner_slices: list[tuple[slice, slice]],
        lattice_phase_tilt: tuple[float, float],
        roi_size: tuple[int, int],
        spot_center_pixels: tuple[float, float],
        exposure_time: float | None = None,
        frame_averages: int = _LATTICE_FRAME_AVERAGES,
    ) -> list[tuple[float, float]]:
        """Per-corner linear phase tilts that steer all four corner superpixels
        onto the same camera spot.

        Local SLM wavefront aberration gives each corner a slightly different
        effective tilt, so with a single shared grating the four corner beams
        land at slightly different camera positions and do not interfere
        cleanly. Each corner is displayed on its own and its diffraction spot
        is located, then the tilt that brings it onto the common spot is
        returned.

        Each spot offset is measured in camera-plane metres and converted into
        focal-plane metres through the camera mapping, since the tilts are in
        focal-plane metres. A coarse mapping is measured when the calibrator
        holds none. The camera's exposure, gain and region of interest are put
        back afterwards.

        The detection window is centered on ``spot_center_pixels`` (the camera
        spot the full SLM produces for ``lattice_phase_tilt``, i.e. the real,
        aberrated lattice position) and is four times the lattice ROI, so a
        single corner's dim, offset spot is captured. A single corner against
        the otherwise flat SLM throws a bright zeroth-order spot at the sensor
        center; the exposure for each corner is set with
        ``autoexposure(window=...)`` restricted to the detection window so it
        exposes the (much dimmer) corner spot rather than that zeroth-order
        spot.

        Steering stays robust to camera noise: each corner frame is averaged
        over ``frame_averages`` exposures, its noise pedestal (the window
        median) is subtracted before the Gaussian fit, and a fit whose centroid
        leaves the window or whose peak fails to clear the residual noise is
        discarded in favour of the shared lattice tilt (no per-corner steering)
        for that corner.
        """
        if self._camera_mapping is None:
            self._ensure_camera_mapping(None, None)
        camera_to_focal_plane = self._orientation_matrix()

        base_grating = self.get_blazed_grating(lattice_phase_tilt)

        center_x, center_y = (
            int(spot_center_pixels[0]),
            int(spot_center_pixels[1]),
        )
        sensor_height, sensor_width = self.camera.sensor_resolution
        # TODO: Remove hardcoded 4x window size
        window_width = min(4 * roi_size[1], sensor_width)
        window_height = min(4 * roi_size[0], sensor_height)
        window = ROI.centered(
            (center_x, center_y), (window_height, window_width)
        ).moved_inside(self.camera.sensor_resolution)
        with self.camera.preserve_settings(full_sensor=True):
            self.camera.set_roi(window)

            autoexposure_roi = window

            # The fit runs on the window of the sensor's physical grid, as the
            # orientation matrix takes it. The fitted center minus the spot
            # center is the spot's offset, also when the window was clamped.
            gaussian = Gaussian(
                self.camera.sensor_resolution,
                torch.tensor(self.camera.pixel_size, dtype=torch.float64),
                window,
            )
            spot_center_x, spot_center_y = pixel_to_metres(
                (center_x, center_y),
                self.camera.pixel_size,
                self.camera.sensor_resolution,
            )
            x_min, x_max = float(gaussian.x.min()), float(gaussian.x.max())
            y_min, y_max = float(gaussian.y.min()), float(gaussian.y.max())

            corner_size = corner_slices[0][0].stop - corner_slices[0][0].start
            aperture_radius = corner_size * self.slm.pixel_size[1] / 2
            spot_radius_guess = get_focal_spot_radius(
                beam_radius=aperture_radius,
                wavelength=self.slm.wavelength,
                focal_length=self.focal_length,
            )

            corner_tilts = []
            for corner_slice in corner_slices:
                corner_phase = np.zeros(self.slm.resolution)
                corner_phase[corner_slice] = base_grating[corner_slice]
                self.slm.set_phase(corner_phase)

                corner_exposure = exposure_time
                if corner_exposure is None:
                    # A corner spot too bright at the shortest exposure, or too
                    # dim at the longest, settles the exposure at that bound.
                    corner_exposure = self.camera.autoexpose(
                        set_fraction=_AUTOEXPOSURE_SET_FRACTION,
                        roi=autoexposure_roi,
                        max_iterations=self.autoexposure_max_iterations,
                        raise_on_rail=False,
                    )
                camera_image = self.camera.get_averaged_image(
                    corner_exposure, frame_averages
                )

                noise_floor = float(np.median(camera_image))
                noise_sigma = background_noise(camera_image)
                denoised = np.clip(camera_image - noise_floor, 0.0, None)
                try:
                    spot = gaussian.fit(
                        denoised, beam_radius_guess=spot_radius_guess
                    ).beam
                    # Spot offset from the lattice spot. Steer it back by that
                    # much.
                    offset_x = spot.shift_x - spot_center_x
                    offset_y = spot.shift_y - spot_center_y
                    peak = spot.intensity
                    inside_window = (
                        x_min <= spot.shift_x <= x_max
                        and y_min <= spot.shift_y <= y_max
                    )
                    if (
                        not inside_window
                        or peak < _CORNER_MIN_SNR * noise_sigma
                    ):
                        # Safeguard against bad fit
                        offset_x, offset_y = 0.0, 0.0
                except (RuntimeError, ValueError):
                    # Use nominal tilt if fit fails rather than aborting the
                    # whole calibration.
                    offset_x, offset_y = 0.0, 0.0
                # The offset was measured in camera-plane metres, and the tilts
                # are in focal-plane metres.
                focal_plane_offset = camera_to_focal_plane @ np.array(
                    [offset_x, offset_y]
                )
                corner_tilts.append(
                    (
                        lattice_phase_tilt[0] - float(focal_plane_offset[0]),
                        lattice_phase_tilt[1] - float(focal_plane_offset[1]),
                    )
                )
            return corner_tilts

    def get_roi_size(self, aperture_size: tuple[int, int]) -> tuple[int, int]:
        """Return the ``(height, width)`` in camera pixels of the central lobe
        of the sinc^2 that a rectangular aperture forms on the camera.

        ``aperture_size`` is the ``(height, width)`` of the aperture in SLM
        pixels, and the lobe is measured from zero to zero
        (:func:`~hologradpy.fourier_optics.central_lobe_width`).
        """
        aperture_height, aperture_width = aperture_size
        wavelength = self.slm.wavelength
        pitch_y, pitch_x = self.slm.pixel_size
        camera_pitch_y, camera_pitch_x = self.camera.pixel_size
        roi_width = int(
            central_lobe_width(
                wavelength, self.focal_length, aperture_width * pitch_x
            )
            / camera_pitch_x
        )
        roi_height = int(
            central_lobe_width(
                wavelength, self.focal_length, aperture_height * pitch_y
            )
            / camera_pitch_y
        )
        return roi_height, roi_width

    def _set_scan_window(
        self, main: ROI, second: ROI | None, refusal: str
    ) -> tuple[ROI, ROI] | None:
        """Read out the region of the main spot, or the smallest region that
        holds the regions of both spots.

        Args:
            main: The region of the main spot on the sensor.
            second: The region of the second spot, or None for a scan of the
                main spot alone.
            refusal: The message of the ValueError.

        Returns:
            tuple[ROI, ROI] | None: The regions of the two spots in the frames
            of the scan, or None when the frames hold the main region alone.

        Raises:
            ValueError: The two regions do not fit on the sensor together.
        """
        if second is None:
            self.camera.set_roi(main)
            return None
        window = main.enclosing(second)
        if not window.lies_inside(self.camera.sensor_resolution):
            raise ValueError(refusal)
        self.camera.set_roi(window)
        return main.relative_to(window), second.relative_to(window)

    def measure_intensity(
        self,
        number_of_superpixels: tuple[int, int],
        superpixel_size: tuple[int, int],
        linear_phase_tilt: tuple[float, float] | None = None,
        camera_roi_size: tuple[int, int] | None = None,
        camera_mapping: CameraMapping | None = None,
        slm_camera_model: SLMFourierLensModel | None = None,
        normalize_power: bool = False,
        verbose: bool = True,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Measure the intensity profile of the laser beam incident on the SLM
        by displaying a sequence of rectangular phase masks.

        Each mask holds a linear phase, which forms a diffraction spot on the
        camera. The mask is moved across the whole SLM, and the intensity of
        each spot is measured on the camera. The supplementary information of
        https://doi.org/10.1038/s41598-023-30296-6 gives the details.

        The camera's exposure, gain and region of interest are put back when
        the scan ends, whether it finishes or raises
        (:meth:`~hologradpy.hardware.camera.Camera.preserve_settings`).

        Args:
            number_of_superpixels: The ``(rows, columns)`` of the superpixel
                grid.
            superpixel_size: The ``(height, width)`` of a superpixel in SLM
                pixels.
            linear_phase_tilt: The gradient of the linear phase, given as the
                ``(x, y)`` displacement of the spot in the Fourier plane in
                metres. If None, the spot is placed automatically from the
                camera mapping.
            camera_roi_size: Height and width of the region of interest on the
                camera around each diffraction spot. If None, it is the central
                lobe of the superpixel's sinc^2 (:meth:`get_roi_size`).
            camera_mapping: Coordinate mapping between the camera pixels and
                the simulated image, used to place the diffraction spot and the
                power reference on the sensor. If None, a :class:`CoarseMapper`
                run provides one where it is needed.
            slm_camera_model: Model of the SLM and the Fourier lens. It seeds
                the coarse mapping when none is supplied.
            normalize_power: If True, correct laser-power drift over the scan.
            verbose: If True, prints the progress of the measurement.

        Returns:
            tuple[NDArray, NDArray]: The intensity profile of the beam across
            the SLM, and the camera image recorded for each superpixel.
        """
        timer = Timer(verbose=verbose)
        timer.start()

        if camera_roi_size is None:
            camera_roi_size = self.get_roi_size(superpixel_size)
            if verbose:
                print(
                    "Auto camera ROI size (height, width): "
                    f"{camera_roi_size} px."
                )

        # Auto-place the diffraction spot from a coarse mapping when no tilt is
        # given.
        if linear_phase_tilt is None:
            linear_phase_tilt, _, _ = self._ensure_and_place_main(
                camera_roi_size, camera_mapping, slm_camera_model
            )
            if verbose:
                print(f"Auto linear_phase_tilt (m): {linear_phase_tilt}")

        with self.camera.preserve_settings(full_sensor=True):
            spot_center, _, _, _ = get_diffraction_spot_position(
                self.slm,
                self.camera,
                linear_phase_tilt,
                slm_camera_model=self._model,
                units="pixels",
                verbose=verbose,
            )
            main_region = ROI.centered(spot_center, camera_roi_size)
            # Optional laser-power reference: hold the central superpixel on a
            # second linear phase so a fixed reference spot sits elsewhere on
            # the sensor.
            reference_grating = None
            reference_region = None
            if normalize_power:
                if self._camera_mapping is None:
                    self._ensure_camera_mapping(
                        camera_mapping, slm_camera_model
                    )
                # A second linear phase places a bright fixed reference spot on
                # the opposite diagonal from the main pattern (across the
                # zeroth order), one ROI clear of the DC. The main sits two ROI
                # out on its diagonal, so the reference stays well clear of it
                # while fitting closer to the center on the opposite side.
                reference_tilt, _ = self._auto_phase_tilt(
                    camera_roi_size,
                    1.0 * max(camera_roi_size),
                    -self._diagonal_direction(),
                )
                reference_grating = self.get_blazed_grating(reference_tilt)
                reference_center, _, _, _ = get_diffraction_spot_position(
                    self.slm,
                    self.camera,
                    reference_tilt,
                    slm_camera_model=self._model,
                    units="pixels",
                    verbose=verbose,
                )
                reference_region = ROI.centered(
                    reference_center, camera_roi_size
                )
            boxes = self._set_scan_window(
                main_region,
                reference_region,
                "The main and reference spots do not both fit on the sensor. "
                "Reduce camera_roi_size.",
            )

            slicer = SuperpixelSlicer(
                self.slm.resolution,
                number_of_superpixels,
                superpixel_size,
                start_row=0,
                start_column=0,
                end_row=self.slm.resolution[0],
                end_column=self.slm.resolution[1],
            )

            linear_slm_phase = self.get_blazed_grating(linear_phase_tilt)

            # Background: a vertical binary 0/pi grating (every other pixel
            # column) instead of a flat zero phase, so the unmodulated SLM area
            # diffracts into higher diffraction orders instead of the bright
            # central zeroth-order.
            base_phase = binary_phase_grating(self.slm.resolution)
            if reference_grating is not None:
                # Central superpixel holds the reference grating on every
                # frame.
                base_phase[slicer.central_slice] = reference_grating[
                    slicer.central_slice
                ]

            # Display central sub-aperture on SLM and check if camera is
            # over-exposed.
            slm_phase_central_superpixel = np.copy(base_phase)
            slm_phase_central_superpixel[slicer.central_slice] = (
                linear_slm_phase[slicer.central_slice]
            )

            self.slm.set_phase(slm_phase_central_superpixel)

            # Find camera exposure time.
            if normalize_power:
                autoexposure_roi = None
                autoexposure_fraction = 0.5
            else:
                autoexposure_roi = main_region
                autoexposure_fraction = _AUTOEXPOSURE_SET_FRACTION
            exposure_time = self.camera.autoexpose(
                set_fraction=autoexposure_fraction,
                roi=autoexposure_roi,
                max_iterations=self.autoexposure_max_iterations,
            )
            # The counts are divided by the equivalent exposure, so the profile
            # keeps its scale when the autoexposure raises the gain.
            equivalent_exposure = self.camera.get_equivalent_exposure()

            camera_images = np.zeros(
                (
                    slicer.number_of_superpixels,
                    *camera_roi_size,
                )
            )
            superpixel_powers = []
            power_reference: list[float] = []

            # Take camera images
            for i, superpixel_slice in enumerate(
                progress(
                    slicer.slices,
                    description="Measuring intensity",
                    verbose=verbose,
                )
            ):
                superpixel_slice = slicer.get_slice(i)
                is_reference = (
                    normalize_power
                    and superpixel_slice == slicer.central_slice
                )

                masked_phase = np.copy(base_phase)
                if not is_reference:
                    masked_phase[superpixel_slice] = linear_slm_phase[
                        superpixel_slice
                    ]
                if reference_grating is not None:
                    # Keep the reference spot intact even if this superpixel
                    # overlaps it.
                    masked_phase[slicer.central_slice] = reference_grating[
                        slicer.central_slice
                    ]

                self.slm.set_phase(masked_phase)
                image = self.camera.get_image(exposure_time)

                if boxes is not None:
                    main_box, reference_box = boxes
                    camera_images[i, ...] = main_box.crop(image)
                    reference_power = float(np.sum(reference_box.crop(image)))
                    power_reference.append(reference_power)
                    if is_reference:
                        # The center is its own reference: relative intensity
                        # is 1.
                        superpixel_powers.append(1.0)
                    else:
                        main_power = float(np.sum(main_box.crop(image)))
                        superpixel_powers.append(
                            main_power
                            / max(reference_power, np.finfo(float).eps)
                        )
                else:
                    camera_images[i, ...] = image
                    superpixel_powers.append(
                        np.sum(image) / (np.size(image) * equivalent_exposure)
                    )

        # Per-frame reference powers, kept for laser-drift diagnostics.
        self.power_reference = (
            np.asarray(power_reference) if normalize_power else None
        )

        # Find SLM intensity profile
        superpixel_intensity, _ = slicer.average(
            superpixel_powers,
            [slicer.get_slice(i) for i in range(len(superpixel_powers))],
        )
        superpixel_intensity = slicer.blur(superpixel_intensity)

        timer.stop()
        return superpixel_intensity, camera_images

    def _set_up_lattice(
        self,
        slicer: SuperpixelSlicer,
        base_phase: NDArray[np.float64],
        main_target: tuple[float, float] | None,
        camera_roi_size: tuple[int, int],
        lattice_phase_tilt: tuple[float, float] | None,
        lattice_superpixel_size: int | None,
        lattice_roi_size: tuple[int, int] | None,
        verbose: bool,
    ) -> _Lattice:
        """Set up the optical lattice that tracks the pointing of the beam.

        Four constant corner superpixels share a steeper grating and form the
        lattice. They are sized so the lattice is about as bright as the
        interference fringes. Each corner shows the tilt that steers it onto
        the common lattice spot (:meth:`calibrate_lattice_corner_tilts`). The
        tilts are written into ``base_phase``. The scanned superpixels that
        overlap a corner are removed from ``slicer``.

        Args:
            slicer: The superpixels of the phase scan.
            base_phase: The phase the SLM shows around the scanned superpixels.
            main_target: The ``(column, row)`` camera pixel the main pattern
                was placed at, or None when its tilt was given.
            camera_roi_size: The ``(height, width)`` of the region of the main
                spot.
            lattice_phase_tilt: The tilt of the lattice in focal-plane metres,
                or None to place it on the diagonal of the main pattern, beyond
                it.
            lattice_superpixel_size: The side of the corner superpixels in
                pixels, or None to size them from the measured intensity.
            lattice_roi_size: The ``(height, width)`` of the region of the
                lattice, or None for the central lobe of a corner superpixel.
            verbose: Print the automatic choices.
        """
        corner_size = (
            lattice_superpixel_size or slicer.get_lattice_corner_size()
        )

        if lattice_roi_size is None:
            lattice_roi_size = self.get_roi_size((corner_size, corner_size))

        if lattice_phase_tilt is None:
            lattice_phase_tilt, _ = self._auto_lattice_tilt(
                main_target, camera_roi_size, lattice_roi_size
            )
            if verbose:
                print(f"Auto lattice_phase_tilt (m): {lattice_phase_tilt}")

        height, width = self.slm.resolution
        corner_slices = slicer.lattice_corner_slices(corner_size)
        # The camera spot the full SLM produces for the lattice tilt, at the
        # real, aberrated lattice position. The corner-steering detection
        # window and the lattice ROI are both centred on it. The dim corner
        # beams then fall inside the window, and the steered lattice sits at
        # the centre of the ROI.
        lattice_center, _, _, _ = get_diffraction_spot_position(
            self.slm,
            self.camera,
            lattice_phase_tilt,
            slm_camera_model=self._model,
            units="pixels",
            verbose=verbose,
        )

        corner_tilts = self.calibrate_lattice_corner_tilts(
            corner_slices, lattice_phase_tilt, lattice_roi_size, lattice_center
        )
        for corner_slice, corner_tilt in zip(corner_slices, corner_tilts):
            grating = self.get_blazed_grating(corner_tilt)
            base_phase[corner_slice] = grating[corner_slice]

        wavenumber = 2 * np.pi / (self.slm.wavelength)
        separation = (
            (width - corner_size) * self.slm.pixel_size[1],
            (height - corner_size) * self.slm.pixel_size[0],
        )
        wavenumbers = tuple(
            wavenumber * np.sin(np.arctan(length / self.focal_length))
            for length in separation
        )

        slicer.remove_overlapping_slices(corner_slices)
        if slicer.reference_slice not in slicer.slices:
            raise ValueError(
                "The lattice corner superpixels overlap the reference "
                "(brightest) superpixel. Reduce lattice_superpixel_size."
            )
        return _Lattice(
            lattice_roi_size, lattice_center, separation, wavenumbers
        )

    def _lattice_shift(
        self,
        lattice: _Lattice,
        grid: tuple[NDArray, NDArray],
        image: NDArray,
        phase_guess: tuple[float, float],
    ) -> tuple[NDArray, tuple[float, float]]:
        """Fit the lattice fringes of ``image`` from ``phase_guess``.

        Returns:
            tuple[NDArray, tuple[float, float]]: The fitted
            ``(phase_x, phase_y, amplitude)``, and the uncertainty in metres of
            the ``(x, y)`` displacement that the phases give. A failed fit
            keeps ``phase_guess`` and gives an uncertainty of NaN.
        """
        try:
            popt, pcov = fit_optical_lattice_fringes(
                *grid,
                image,
                *lattice.separation,
                2 * np.pi / (self.slm.wavelength),
                self.focal_length,
                phase_x_guess=phase_guess[0],
                phase_y_guess=phase_guess[1],
                amplitude_guess=np.max(image) / 2,
                bound_phase=False,
            )
        except (RuntimeError, ValueError):
            return (
                np.array([phase_guess[0], phase_guess[1], np.max(image) / 2]),
                (np.nan, np.nan),
            )
        phase_error = np.sqrt(np.diag(pcov))
        return popt, (
            phase_error[0] / lattice.wavenumbers[0],
            phase_error[1] / lattice.wavenumbers[1],
        )

    def _assemble_phase_map(
        self,
        slicer: SuperpixelSlicer,
        superpixel_coordinates: NDArray[np.float64],
        superpixel_phase: NDArray[np.float64],
        valid_fit_mask: NDArray[np.bool_],
    ) -> NDArray[np.float64]:
        """The SLM-plane phase from the fitted phase of every superpixel.

        The superpixels with a valid fit are unwrapped together
        (:func:`~hologradpy.analysis.unwrapping.unwrap_nonuniform`) and
        averaged where they overlap. The SLM pixels that no valid fit covers
        are inpainted from the measured pixels around them, and the map is
        blurred over half the superpixel separation.

        Raises:
            RuntimeError: Fewer than ``_MIN_VALID_FRINGE_FITS`` fits are valid.
        """
        number_of_fits = slicer.number_of_superpixels
        valid_fits = int(np.count_nonzero(valid_fit_mask))
        if valid_fits < _MIN_VALID_FRINGE_FITS:
            raise RuntimeError(
                f"Only {valid_fits} of {number_of_fits} fringe fits are "
                "valid, and the phase unwrapping needs at least "
                f"{_MIN_VALID_FRINGE_FITS}. Check the exposure and the "
                "interference-pattern window."
            )
        if valid_fits < number_of_fits:
            warnings.warn(
                f"{number_of_fits - valid_fits} of {number_of_fits} fringe "
                "fits failed and were left out of the phase unwrapping.",
                stacklevel=3,
            )

        valid_indices = np.flatnonzero(valid_fit_mask)
        phase_unwrapped = unwrap_nonuniform(
            superpixel_coordinates[0, valid_indices],
            superpixel_coordinates[1, valid_indices],
            superpixel_phase[valid_indices],
        )
        phase_slm, measured_mask = slicer.average(
            phase_unwrapped, [slicer.slices[index] for index in valid_indices]
        )
        return slicer.blur(inpaint(phase_slm, measured_mask))

    def measure_phase(
        self,
        number_of_superpixels: tuple[int, int],
        superpixel_size: tuple[int, int],
        linear_phase_tilt: tuple[float, float] | None = None,
        camera_roi_size: tuple[int, int] | None = None,
        measured_intensity: NDArray[np.float64] | None = None,
        compensate_pointing: bool = False,
        lattice_phase_tilt: tuple[float, float] | None = None,
        lattice_superpixel_size: int | None = None,
        lattice_roi_size: tuple[int, int] | None = None,
        camera_mapping: CameraMapping | None = None,
        slm_camera_model: SLMFourierLensModel | None = None,
        verbose: bool = True,
        record_displayed_phases: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Measure the constant phase at the SLM by displaying a sequence of
        rectangular phase masks.

        The scheme is adapted from Phillip Zupancic's work
        (https://doi.org/10.1364/OE.24.013881). The supplementary information
        of https://doi.org/10.1038/s41598-023-30296-6 describes this
        implementation.

        A fringe fit that fails or returns non-finite parameters is left out of
        the phase unwrapping, with a warning. The SLM pixels that no valid fit
        covers are inpainted from the measured pixels around them.

        The camera's exposure, gain and region of interest are put back when
        the scan ends, whether it finishes or raises
        (:meth:`~hologradpy.hardware.camera.Camera.preserve_settings`).

        Args:
            number_of_superpixels: The ``(rows, columns)`` of the superpixel
                grid.
            superpixel_size: The ``(height, width)`` of a superpixel in SLM
                pixels.
            linear_phase_tilt: The gradient of the linear phase, given as the
                ``(x, y)`` displacement of the spot in the Fourier plane in
                metres. If None, the interference pattern is placed
                automatically from the camera mapping.
            camera_roi_size: Height and width of the region of interest on the
                camera around the main interference spot. If None, it is the
                central lobe of the superpixel's sinc^2 (:meth:`get_roi_size`).
            measured_intensity: Intensity profile of the beam incident onto the
                SLM, as returned by :meth:`measure_intensity`. A Gaussian beam
                is fitted to it, enlarging the superpixels in dim regions of
                the SLM and setting the size of the lattice corner superpixels.
                If None, a uniform intensity is assumed.
            compensate_pointing: If True, also display four corner superpixels
                forming a 2D optical lattice and use its phase to correct for
                beam pointing drift.
            lattice_phase_tilt: The ``(x, y)`` gradient that steers the optical
                lattice to a separate camera region, in metres in the Fourier
                plane. Required if ``compensate_pointing`` is True.
            lattice_superpixel_size: Side length in pixels of the square corner
                superpixels. If None, sized automatically from the measured
                intensity to match the fringe brightness.
            lattice_roi_size: Height and width of the camera region of interest
                around the optical lattice. If None, it is the central lobe of
                a corner superpixel's sinc^2 (:meth:`get_roi_size`).
            camera_mapping: Coordinate mapping between the camera pixels and
                the simulated image, used to orient the fringe fits and to
                place the interference pattern and the optical lattice on the
                sensor. If None, the calibrator's mapping is used, or a
                :class:`CoarseMapper` run measures one.
            slm_camera_model: Model of the SLM and the Fourier lens. It seeds
                the coarse mapping when none is supplied.
            verbose: If True, prints the progress of the measurement.
            record_displayed_phases: If True, keep the displayed SLM levels
                (``slm.display``) of every scanned superpixel and a full-sensor
                snapshot in ``self.visualization_data``. The animation and
                :meth:`RasterCalibratorVisualizer.plot_full_frame` need them.
                Off by default, since it keeps a full-resolution frame per
                superpixel.

        Returns:
            tuple[NDArray, NDArray, NDArray]: The measured SLM-plane phase in
            radians, the camera images, and the fitted fringe images. The phase
            is that of the incident field relative to the reference superpixel.
            Pass it to
            :meth:`~hologradpy.hardware.slm.SLM.load_measured_wavefront` to
            correct it.

        Raises:
            RuntimeError: Fewer than three fringe fits are valid.
        """
        if (
            compensate_pointing
            and measured_intensity is None
            and lattice_superpixel_size is None
        ):
            raise ValueError(
                "compensate_pointing requires measured_intensity (to size the "
                "corner superpixels) or an explicit lattice_superpixel_size."
            )

        # The fringe fits are oriented by the camera mapping, so a coarse
        # mapping is measured when none is supplied.
        if camera_mapping is not None or slm_camera_model is not None:
            self._ensure_camera_mapping(camera_mapping, slm_camera_model)
        elif self._camera_mapping is None:
            self._ensure_camera_mapping(None, None)

        timer = Timer(verbose=verbose)
        timer.start()

        wavenumber = 2 * np.pi / (self.slm.wavelength)

        if measured_intensity is None:
            intensity = np.ones(self.slm.resolution)
        else:
            # The fitted beam's shape, with a unit peak and no offset.
            beam = replace(
                self.fit_gaussian_beam(measured_intensity),
                intensity=1.0,
                offset=0.0,
            )
            slm_pitch = torch.tensor(self.slm.pixel_size, dtype=torch.float64)
            intensity = gpu_to_numpy(
                Gaussian(self.slm.resolution, slm_pitch).get_intensity(beam)
            )

        base_phase = binary_phase_grating(self.slm.resolution)

        slicer = SuperpixelSlicer(
            self.slm.resolution,
            number_of_superpixels,
            superpixel_size,
            start_row=0,
            start_column=0,
            end_row=self.slm.resolution[0],
            end_column=self.slm.resolution[1],
            intensity=intensity,
            max_correction_factor=4,
        )

        # Size the camera ROI (before the lattice setup so the main tilt can be
        # placed and its diagonal shared with the lattice).
        if camera_roi_size is None:
            largest_width = max(
                slice_[1].stop - slice_[1].start for slice_ in slicer.slices
            )
            largest_height = max(
                slice_[0].stop - slice_[0].start for slice_ in slicer.slices
            )
            camera_roi_size = self.get_roi_size(
                (largest_height, largest_width)
            )
            if verbose:
                print(
                    "Auto camera ROI size (height, width): "
                    f"{camera_roi_size} px."
                )

        # Auto-place the interference pattern from a coarse mapping when no
        # tilt is given, along a diagonal from the zeroth order that the
        # lattice reuses.
        main_target = None
        if linear_phase_tilt is None:
            linear_phase_tilt, main_target, _ = self._ensure_and_place_main(
                camera_roi_size, camera_mapping, slm_camera_model
            )
            if verbose:
                print(f"Auto linear_phase_tilt (m): {linear_phase_tilt}")

        lattice = None
        if compensate_pointing:
            lattice = self._set_up_lattice(
                slicer,
                base_phase,
                main_target,
                camera_roi_size,
                lattice_phase_tilt,
                lattice_superpixel_size,
                lattice_roi_size,
                verbose,
            )

        with self.camera.preserve_settings(full_sensor=True):
            main_center, _, _, _ = get_diffraction_spot_position(
                self.slm,
                self.camera,
                linear_phase_tilt,
                slm_camera_model=self._model,
                units="pixels",
                verbose=verbose,
            )
            main_region = ROI.centered(main_center, camera_roi_size)
            boxes = self._set_scan_window(
                main_region,
                None
                if lattice is None
                else ROI.centered(lattice.center, lattice.roi_size),
                "The main and lattice spots do not both fit on the sensor. "
                "Reduce lattice_phase_tilt or the ROI sizes.",
            )

            linear_slm_phase = self.get_blazed_grating(linear_phase_tilt)

            reference_superpixel_phase = np.copy(base_phase)
            reference_superpixel_phase[slicer.reference_slice] = (
                linear_slm_phase[slicer.reference_slice]
            )
            reference_center_x, reference_center_y = SuperpixelSlicer.center(
                slicer.reference_slice
            )

            # Pick a second superpixel (neighbour of the reference within the
            # kept slices) so the exposure test sees two-beam interference.
            reference_position = slicer.slices.index(slicer.reference_slice)
            test_position = (reference_position + 1) % len(slicer.slices)
            test_slice = slicer.slices[test_position]
            exposure_test_phase = np.copy(reference_superpixel_phase)
            exposure_test_phase[test_slice] = linear_slm_phase[test_slice]

            self.slm.set_phase(exposure_test_phase)

            # Find camera exposure time.
            exposure_time = self.camera.autoexpose(
                set_fraction=0.9,
                roi=main_region,
                max_iterations=self.autoexposure_max_iterations,
            )

            camera_images = np.zeros((len(slicer.slices), *camera_roi_size))
            fitted_images = np.zeros((len(slicer.slices), *camera_roi_size))
            camera_pitch = torch.tensor(
                self.camera.pixel_size, dtype=torch.float64
            )
            # Grid centered on the main-spot crop.
            main_grid = self._orient_grid(
                [
                    gpu_to_numpy(grid)
                    for grid in get_spatial_grid(camera_roi_size, camera_pitch)
                ]
            )

            # Per-superpixel lattice-drift series (filled only when
            # compensating) and the captured/fitted lattice image buffers,
            # pre-allocated in scan order.
            lattice_shift_x = np.zeros(slicer.number_of_superpixels)
            lattice_shift_y = np.zeros(slicer.number_of_superpixels)
            lattice_shift_x_err = np.zeros(slicer.number_of_superpixels)
            lattice_shift_y_err = np.zeros(slicer.number_of_superpixels)
            lattice_scan: _LatticeScan | None = None

            if lattice is not None and boxes is not None:
                main_box, lattice_box = boxes
                lattice_grid = self._orient_grid(
                    [
                        gpu_to_numpy(grid)
                        for grid in get_spatial_grid(
                            lattice.roi_size, camera_pitch
                        )
                    ]
                )
                # Captured and fitted lattice ROI images, kept for
                # troubleshooting and plotting (mirrors camera_images /
                # fitted_images).
                lattice_scan = _LatticeScan(
                    lattice,
                    main_box,
                    lattice_box,
                    lattice_grid,
                    images=np.zeros(
                        (slicer.number_of_superpixels, *lattice.roi_size)
                    ),
                    fitted_images=np.zeros(
                        (slicer.number_of_superpixels, *lattice.roi_size)
                    ),
                )
                # Baseline lattice phase from the displayed reference/exposure
                # pattern (which already shows the constant lattice). This
                # anchors the measured drift to zero at the un-drifted
                # reference state, so it is averaged over several frames to
                # keep the anchor phase robust to camera noise.
                baseline_image = lattice_box.crop(
                    self.camera.get_averaged_image(
                        exposure_time, _LATTICE_FRAME_AVERAGES
                    )
                )
                popt_lattice, _ = fit_optical_lattice_fringes(
                    *lattice_grid,
                    baseline_image,
                    *lattice.separation,
                    wavenumber,
                    self.focal_length,
                    amplitude_guess=np.max(baseline_image) / 2,
                )
                phase_x0, phase_y0 = popt_lattice[0], popt_lattice[1]
                phase_x_prev, phase_y_prev = phase_x0, phase_y0

            superpixel_coordinates = np.zeros(
                (2, slicer.number_of_superpixels)
            )
            superpixel_phase = np.zeros(slicer.number_of_superpixels)
            valid_fit_mask = np.zeros(slicer.number_of_superpixels, dtype=bool)

            # Optionally keep the displayed SLM phase for each superpixel (the
            # actual grayscale shown, so any drift / quantization is captured)
            # for plotting.
            displayed_slm_phases = [] if record_displayed_phases else None
            full_frame_image = None  # Saved later for diagnostocs/visualizer

            # Take camera images
            for i, superpixel_slice in enumerate(
                progress(
                    slicer.slices,
                    description="Measuring phase",
                    verbose=verbose,
                )
            ):
                masked_phase = np.copy(reference_superpixel_phase)

                masked_phase[superpixel_slice] = linear_slm_phase[
                    superpixel_slice
                ]

                self.slm.set_phase(masked_phase)

                if displayed_slm_phases is not None:
                    displayed_slm_phases.append(
                        np.asarray(self.slm.display).copy()
                    )

                if record_displayed_phases and full_frame_image is None:
                    with self.camera.preserve_roi(full_sensor=True):
                        full_frame_image = np.asarray(
                            self.camera.get_image(exposure_time)
                        )

                full_image = self.camera.get_image(exposure_time)

                superpixel_center_x, superpixel_center_y = (
                    SuperpixelSlicer.center(superpixel_slice)
                )
                # The separation is physical, like the fit grid.
                superpixel_separation_x, superpixel_separation_y = (
                    pixel_frame_vector(
                        (
                            (superpixel_center_x - reference_center_x)
                            * self.slm.pixel_size[1],
                            (superpixel_center_y - reference_center_y)
                            * self.slm.pixel_size[0],
                        )
                    )
                )

                # Measure the camera-plane displacement from beam pointing
                # drift via the optical lattice, then fit the main fringes on
                # shifted coordinates to remove it (shift stays 0 when not
                # compensating).
                shift_x = 0.0
                shift_y = 0.0
                if lattice_scan is not None:
                    lattice_image = lattice_scan.lattice_box.crop(full_image)
                    (
                        popt_lattice,
                        (
                            lattice_shift_x_err[i],
                            lattice_shift_y_err[i],
                        ),
                    ) = self._lattice_shift(
                        lattice_scan.lattice,
                        lattice_scan.grid,
                        lattice_image,
                        (phase_x_prev, phase_y_prev),
                    )
                    phase_x_prev, phase_y_prev = (
                        popt_lattice[0],
                        popt_lattice[1],
                    )

                    wavenumbers = lattice_scan.lattice.wavenumbers
                    shift_x = (phase_x0 - phase_x_prev) / wavenumbers[0]
                    shift_y = (phase_y0 - phase_y_prev) / wavenumbers[1]
                    lattice_shift_x[i] = shift_x
                    lattice_shift_y[i] = shift_y
                    lattice_scan.images[i, ...] = lattice_image
                    lattice_scan.fitted_images[i, ...] = (
                        optical_lattice_fringes(
                            *lattice_scan.grid,
                            *lattice_scan.lattice.separation,
                            wavenumber,
                            self.focal_length,
                            *popt_lattice,
                        )
                    )
                    main_image = lattice_scan.main_box.crop(full_image)
                else:
                    main_image = full_image

                camera_images[i, ...] = main_image

                amplitude_guess = np.max(main_image) / np.sqrt(2)

                try:
                    popt, _ = fit_interferometric_fringes(
                        main_grid[0] - shift_x,
                        main_grid[1] - shift_y,
                        main_image,
                        superpixel_separation_x,
                        superpixel_separation_y,
                        wavenumber,
                        self.focal_length,
                        phase_guess=0,
                        amplitude_guess=amplitude_guess,
                    )
                except (RuntimeError, ValueError):
                    popt = None
                fit_succeeded = popt is not None and bool(
                    np.all(np.isfinite(popt))
                )

                if superpixel_slice == slicer.reference_slice:
                    # The reference interferes with itself, so its phase is
                    # zero.
                    valid_fit_mask[i] = True
                    fitted_phase = 0
                else:
                    valid_fit_mask[i] = fit_succeeded
                    # The fitted phase is that of the displayed pattern
                    # relative to the reference, the negative of the phase of
                    # the incident field.
                    fitted_phase = -popt[0] if fit_succeeded else 0.0

                if fit_succeeded:
                    fitted_images[i, ...] = interferometric_fringes(
                        main_grid[0] - shift_x,
                        main_grid[1] - shift_y,
                        superpixel_separation_x,
                        superpixel_separation_y,
                        wavenumber,
                        self.focal_length,
                        *popt,
                    )

                superpixel_coordinates[0, i] = superpixel_center_x
                superpixel_coordinates[1, i] = superpixel_center_y
                superpixel_phase[i] = fitted_phase

        phase = self._assemble_phase_map(
            slicer, superpixel_coordinates, superpixel_phase, valid_fit_mask
        )

        self.visualization_data = RasterVisualizationData(
            camera_images=camera_images,
            fitted_images=fitted_images,
            measured_phase=phase,
            superpixel_coordinates=superpixel_coordinates,
            lattice_images=None
            if lattice_scan is None
            else lattice_scan.images,
            fitted_lattice_images=(
                None if lattice_scan is None else lattice_scan.fitted_images
            ),
            lattice_shift_x=lattice_shift_x,
            lattice_shift_y=lattice_shift_y,
            lattice_shift_x_err=lattice_shift_x_err,
            lattice_shift_y_err=lattice_shift_y_err,
            displayed_slm_phases=(
                np.array(displayed_slm_phases)
                if displayed_slm_phases is not None
                else None
            ),
            full_frame_image=full_frame_image,
            full_frame_marker_positions=(
                {
                    "interference pattern": (
                        float(main_center[0]),
                        float(main_center[1]),
                    ),
                    "optical lattice": (
                        (float(lattice.center[0]), float(lattice.center[1]))
                        if lattice is not None
                        else None
                    ),
                    "zeroth order": self.camera_mapping.zeroth_order_position,
                }
                if full_frame_image is not None
                else None
            ),
        )

        timer.stop()
        return phase, camera_images, fitted_images

    def calibrate(
        self,
        number_of_superpixels: tuple[int, int] | None = None,
        superpixel_size: tuple[int, int] | None = None,
        linear_phase_tilt: tuple[float, float] | None = None,
        camera_roi_size: tuple[int, int] | None = None,
        compensate_pointing: bool = False,
        lattice_phase_tilt: tuple[float, float] | None = None,
        lattice_superpixel_size: int | None = None,
        lattice_roi_size: tuple[int, int] | None = None,
        camera_mapping: CameraMapping | None = None,
        slm_camera_model: SLMFourierLensModel | None = None,
        normalize_power: bool = False,
        save_metadata: bool = False,
        verbose: bool = True,
        record_displayed_phases: bool = False,
        intensity_only: bool = False,
    ) -> WavefrontCalibrationData:
        """Measure the SLM-plane intensity, then the phase, by raster scans.

        ``number_of_superpixels`` is the ``(rows, columns)`` of the superpixel
        grid. ``superpixel_size`` is the ``(height, width)`` of a superpixel in
        SLM pixels.

        - If only one of them is given, the superpixel size is rounded to
          divisors of the SLM's height and width
          (:meth:`SuperpixelSlicer.size_for_counts`,
          :meth:`SuperpixelSlicer.counts_for_size`). The grid then tiles the
          SLM, and the given pair can change.
        - If neither is given, the grid has about ``(16, 16)`` superpixels.
        - If both are given, the scans use them as they are.

        The phase scan uses the same grid with superpixels of half the height
        and width.

        If ``intensity_only`` is True, only the intensity scan runs:

        - The field has the measured amplitude and a flat phase, so the Zernike
          terms of the fitted beam are 0.
        - The calibration is named "Intensity Raster", and has no
          ``visualization_data``.
        - The arguments of the phase scan do nothing.

        The arguments not described here are those of :meth:`measure_intensity`
        and :meth:`measure_phase`.

        Returns:
            WavefrontCalibrationData: The measured SLM-plane field, with the
            beam :meth:`fit_beam` fits to it, and the phase scan as
            ``visualization_data``.
        """
        slm_shape = tuple(self.slm.resolution)
        height, width = self.slm.resolution
        if number_of_superpixels is not None and superpixel_size is not None:
            rows, columns = number_of_superpixels
            superpixel_height, superpixel_width = superpixel_size
        elif superpixel_size is not None:
            rows, columns = SuperpixelSlicer.counts_for_size(
                slm_shape, superpixel_size
            )
            superpixel_height, superpixel_width = (
                height // rows,
                width // columns,
            )
        elif number_of_superpixels is not None:
            superpixel_height, superpixel_width = (
                SuperpixelSlicer.size_for_counts(
                    slm_shape, number_of_superpixels
                )
            )
            rows, columns = (
                height // superpixel_height,
                width // superpixel_width,
            )
        else:
            superpixel_height, superpixel_width = (
                SuperpixelSlicer.size_for_counts(slm_shape, (16, 16))
            )
            rows, columns = (
                height // superpixel_height,
                width // superpixel_width,
            )

        if camera_roi_size is None:
            camera_roi_size = self.get_roi_size(
                (superpixel_height, superpixel_width)
            )

        # The camera mapping is used to orient the fringe fits and to place the
        # automatic tilts. A coarse mapping is measured once up front when none
        # is supplied, so both scans reuse it.
        if camera_mapping is not None or slm_camera_model is not None:
            self._ensure_camera_mapping(camera_mapping, slm_camera_model)
        elif self._camera_mapping is None:
            self._ensure_camera_mapping(None, None)

        intensity, camera_images_intensity = self.measure_intensity(
            (rows, columns),
            (superpixel_height, superpixel_width),
            linear_phase_tilt=linear_phase_tilt,
            camera_roi_size=camera_roi_size,
            normalize_power=normalize_power,
            verbose=verbose,
        )

        phase = np.zeros_like(intensity)
        visualization_data = None
        if not intensity_only:
            phase, _, _ = self.measure_phase(
                (rows, columns),
                (superpixel_height // 2, superpixel_width // 2),
                linear_phase_tilt=linear_phase_tilt,
                camera_roi_size=camera_roi_size,
                measured_intensity=intensity,
                compensate_pointing=compensate_pointing,
                lattice_phase_tilt=lattice_phase_tilt,
                lattice_superpixel_size=lattice_superpixel_size,
                lattice_roi_size=lattice_roi_size,
                verbose=verbose,
                record_displayed_phases=record_displayed_phases,
            )
            visualization_data = self.visualization_data

        field = np.sqrt(intensity) * np.exp(1j * phase)
        complex_amplitude = ComplexAmplitude(
            torch.as_tensor(field, dtype=torch.complex64),
            wavelength=torch.as_tensor(self.slm.wavelength),
            pixel_size=torch.tensor(self.slm.pixel_size, dtype=torch.float64),
        )

        kind = "Intensity Raster" if intensity_only else "Raster Calibration"
        calibration_name = f"{kind} - {rows}x{columns}"

        if save_metadata:
            # Scan parameters, the measured intensity map, and the
            # intensity-scan images.
            metadata = {
                "camera_images_intensity": camera_images_intensity,
                "intensity": intensity,
                "number_of_superpixels_x": columns,
                "number_of_superpixels_y": rows,
                "superpixel_width": superpixel_width,
                "superpixel_height": superpixel_height,
                "focal_length": self.focal_length,
                "linear_phase_tilt": linear_phase_tilt,
                "camera_roi_size": camera_roi_size,
                "compensate_pointing": compensate_pointing,
                "lattice_superpixel_size": lattice_superpixel_size,
                "lattice_phase_tilt": lattice_phase_tilt,
                "normalize_power": normalize_power,
                "power_reference": self.power_reference,
            }
        else:
            metadata = {}

        return WavefrontCalibrationData(
            timestamp=datetime.now(),
            name=calibration_name,
            complex_amplitude=complex_amplitude,
            beam=self.fit_beam(field),
            metadata=metadata,
            visualization_data=visualization_data,
        )
