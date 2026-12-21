from __future__ import annotations
from typing import Literal

import os
from datetime import datetime
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

import torch

from .records import SpeckleCaptureData

from ...hardware import Camera, SLM, as_camera, as_slm
from ...hardware.camera import CameraData
from ...hardware.slm import SLMData

from ..wavefront.abstract import WavefrontCalibrationData

from ..camera_mapping import CameraMapping

from ...datasets import CaptureStore
from ...profiles.masks import elliptical_mask
from ...optics import SLMFourierLensModel
from ...profiles.phase import band_limited_random_phase
from ...roi import ROI
from ...fourier_optics import fourier_lens_pixel_size
from ...grids import get_pixel_grid
from ...utils import as_image, gpu_to_numpy, progress

# The largest number of exposure steps when autoexposing on the first pattern.
_AUTOEXPOSURE_MAX_ITERATIONS = 10


class DatasetGenerator:
    """Generate random SLM phase patterns and capture their camera speckle
    images.

    The patterns and the region of interest are defined on the whole sensor,
    independent of the camera's region of interest. Every frame is captured
    from the whole sensor. A linear phase, the tilt, can move the speckle away
    from the zeroth order, and the camera mapping carries the speckle region
    onto the sensor.
    """

    def __init__(
        self,
        slm: SLM,
        camera: Camera,
        camera_mapping: CameraMapping,
        slm_camera_model: SLMFourierLensModel,
        dataset_path: str | os.PathLike,
        number_of_random_patterns: int = 1,
        zeroth_order_mask_waists: float = 4.0,
    ) -> None:
        """
        Args:
            slm: The SLM displaying the patterns, or a driver that
                :func:`~hologradpy.hardware.as_native.as_slm` wraps.
            camera: The camera capturing the speckle, or a driver that
                :func:`~hologradpy.hardware.as_native.as_camera` wraps.
            camera_mapping: The map from camera pixels to the model's output
                pixels. It places the zeroth order on the sensor, and is
                checked against ``camera``
                (:meth:`~hologradpy.calibration.camera_mapping.CameraMapping.check_camera`).
            slm_camera_model: The model of the setup, which gives the focal
                length and the steering phase.
            dataset_path: The dataset file holding the frames.
            number_of_random_patterns: How many patterns to generate and
                capture.
            zeroth_order_mask_waists: Radius of the disc around the zeroth
                order that is kept out of the region of interest, in fitted
                focal-spot waists (``camera_mapping.spot_fit.waist``). The
                model does not predict the undiffracted light, so the disc has
                to cover its wings as well as its core.

        Raises:
            ValueError: ``zeroth_order_mask_waists`` is negative.
        """
        if zeroth_order_mask_waists < 0:
            raise ValueError(
                "zeroth_order_mask_waists is a radius, so it cannot be "
                f"negative, got {zeroth_order_mask_waists}."
            )
        self.slm: SLM = as_slm(slm)
        self.camera: Camera = as_camera(camera)
        camera_mapping.check_camera(self.camera)
        self.camera_mapping: CameraMapping = camera_mapping
        self.slm_camera_model: SLMFourierLensModel = slm_camera_model
        self.dataset_path: Path = Path(dataset_path)
        self.number_of_random_patterns: int = number_of_random_patterns
        self.zeroth_order_mask_waists: float = float(zeroth_order_mask_waists)
        self.benchmark_calibration: WavefrontCalibrationData | None = None

        self.phase_patterns: list[NDArray[np.float64]] = []

        self.phase_pattern_type: str = "band_limited_random"
        self.metadata: dict[str, tuple[float, float] | float | int | None] = {
            "speckle_extent": None,
            "speckle_tilt": None,
            "seed": None,
            "exposure_time": None,
        }
        self.roi_mask: NDArray[np.bool_] | None = None

    def generate_dataset(
        self,
        extent: tuple[float, float] | None = None,
        tilt: tuple[float, float] | None = None,
        benchmark_calibration: WavefrontCalibrationData | None = None,
        seed: int | None = None,
        pattern: Literal["band_limited", "uniform"] = "band_limited",
        set_fraction: float = 0.75,
    ) -> SpeckleCaptureData:
        """Generate the patterns and capture their frames into one dataset
        file.

        The whole capture in one call. :meth:`generate_phase_patterns` and
        :meth:`capture_camera_images` remain separately callable, so a step can
        run between the two. For example, the patterns can be inspected before
        they reach the SLM.

        Args:
            extent: Full width ``(y, x)`` of the speckle in the image plane, in
                metres. It sets both the pattern band limit and the region of
                interest. Defaults to the largest speckle whose image fits on
                the sensor.
            tilt: Image-plane position ``(x, y)`` of the speckle centre in
                metres, measured from the zeroth order, passed to
                :meth:`generate_phase_patterns`. None, the default, steers the
                speckle to the sensor centre, and ``(0.0, 0.0)`` keeps it on
                the zeroth order.
            benchmark_calibration: An existing calibration whose correction,
                the negative of its phase, is added to every pattern, for
                measuring the residual of a previous fit.
            seed: Seed for the pattern noise. Leave as None to seed from the
                system entropy, which makes the dataset irreproducible.
            pattern: How each pattern is drawn, passed to
                :meth:`generate_phase_patterns`.
            set_fraction: The brightest speckle of the first pattern is exposed
                to this fraction of full scale. Passed to
                :meth:`capture_camera_images`.

        Returns:
            SpeckleCaptureData: The record of the capture. A copy is written
            inside the dataset file, so the file can be reopened on its own.
        """
        self.generate_phase_patterns(
            extent,
            tilt=tilt,
            benchmark_calibration=benchmark_calibration,
            seed=seed,
            pattern=pattern,
        )
        return self.capture_camera_images(set_fraction=set_fraction)

    def largest_extent_on_sensor(
        self, tilt: tuple[float, float] | None = None
    ) -> tuple[float, float]:
        """The widest speckle ``(y, x)`` around ``tilt``, in image-plane
        metres, whose image fits on the sensor.

        Args:
            tilt: Image-plane position ``(x, y)`` of the speckle centre in
                metres, measured from the zeroth order. None, the default, is
                the position of the sensor centre.

        Returns:
            tuple[float, float]: Full width per axis.

        Raises:
            ValueError: The speckle centre lies off the sensor, where no
                speckle centred on it fits, or the tilt leaves no room inside
                the addressable field.
        """
        if tilt is None:
            tilt = self.camera_mapping.tilt_to_sensor_center(self.camera)
        height, width = (int(size) for size in self.camera.sensor_resolution)
        sensor_size = np.array([width, height], dtype=np.float64)
        # The sensor (column, row) of the speckle centre.
        center = self.camera_mapping.image_plane_to_sensor(tilt)[0]

        margins = np.minimum(center, sensor_size - center)
        if np.any(margins <= 0):
            raise ValueError(
                "The speckle centre sits at (column, row) "
                f"{tuple(float(c) for c in center)} on a sensor of {width} "
                f"columns and {height} rows, so no speckle centred on it "
                "fits. Pass an extent explicitly, or a tilt that lands on the "
                "sensor."
            )

        # Sensor (column, row) pixels per image-plane metre, along x and along
        # y.
        pixels_per_metre_x, pixels_per_metre_y = (
            self.camera_mapping.sensor_pixels_per_metre.T
        )
        semi_axes = np.array(
            [
                margins[0] / np.linalg.norm(pixels_per_metre_x),
                margins[1] / np.linalg.norm(pixels_per_metre_y),
            ]
        )
        # How far the image of the ellipse reaches along the sensor columns and
        # rows.
        reach = np.hypot(
            pixels_per_metre_x * semi_axes[0],
            pixels_per_metre_y * semi_axes[1],
        )
        semi_x, semi_y = semi_axes * np.min(margins / reach)

        addressable_x, addressable_y = (
            self.slm_camera_model.addressable_half_extent()
        )
        semi_x = min(semi_x, addressable_x - abs(tilt[0]))
        semi_y = min(semi_y, addressable_y - abs(tilt[1]))
        if semi_x <= 0 or semi_y <= 0:
            raise ValueError(
                f"The tilt {tuple(float(t) for t in tilt)} m leaves no room "
                f"inside the field the SLM addresses, {addressable_x:.3g} m "
                f"and {addressable_y:.3g} m from the zeroth order along x and "
                "y."
            )
        return (2 * float(semi_y), 2 * float(semi_x))

    def generate_phase_patterns(
        self,
        extent: tuple[float, float] | None = None,
        tilt: tuple[float, float] | None = None,
        benchmark_calibration: WavefrontCalibrationData | None = None,
        seed: int | None = None,
        verbose: bool = True,
        pattern: Literal["band_limited", "uniform"] = "band_limited",
    ) -> None:
        """Generate a set of random phase patterns.

        Each pattern is the phase of complex white noise, band limited to the
        requested image-plane extent
        (:func:`~hologradpy.profiles.phase.band_limited_random_phase`). Its
        light fills the extent without an undiffracted focal spot. The Fourier
        lens transforms the SLM plane into the image plane, so the FFT plane of
        the SLM is the image plane up to a scale. The band limit is therefore
        sized directly in image-plane metres.

        Args:
            extent: Full width ``(y, x)`` of the speckle in the image plane, in
                metres. It sets both the band limit and the region of interest.
                At unit magnification between the image plane and the camera,
                it compares directly against the sensor size. Defaults to the
                largest speckle that fits on the sensor
                (:meth:`largest_extent_on_sensor`).
            tilt: Image-plane position ``(x, y)`` of the speckle centre in
                metres, measured from the zeroth order, as
                :func:`~hologradpy.profiles.phase.linear_phase` takes it. None
                steers the speckle to the sensor centre, and ``(0.0, 0.0)``
                keeps it on the zeroth order.
            benchmark_calibration: An existing calibration. Its correction, the
                negative of its phase, is added to every pattern, for measuring
                the residual of a previous fit.
            seed: Seed for the pattern noise. One generator produces every
                pattern, so they differ from one another and the whole set is
                reproducible. Leave as None to seed from the system entropy,
                which makes the dataset irreproducible.
            verbose: Show a progress bar while the patterns are generated.
            pattern: ``"band_limited"`` draws speckle that fills the extent.
                ``"uniform"`` draws every SLM pixel independently, so
                neighbouring pixels differ as much as they can and excite pixel
                crosstalk. A uniform pattern fills the whole addressable area,
                so it takes neither ``extent`` nor ``tilt``. Its region of
                interest is the sensor minus the zeroth order.

        Raises:
            ValueError: The requested speckle region reaches past the field the
                SLM addresses, ``wavelength * focal_length / (2 * pixel_size)``
                from the zeroth order, where the band of the patterns aliases.
        """
        uniform = pattern == "uniform"
        if uniform:
            extent = None
            tilt = (0.0, 0.0)
        elif tilt is None:
            tilt = self.camera_mapping.tilt_to_sensor_center(self.camera)
        tilt = (float(tilt[0]), float(tilt[1]))

        if extent is None and not uniform:
            extent = self.largest_extent_on_sensor(tilt)
        elif extent is not None:
            addressable_x, addressable_y = (
                self.slm_camera_model.addressable_half_extent()
            )
            if (
                abs(tilt[0]) + extent[1] / 2 > addressable_x
                or abs(tilt[1]) + extent[0] / 2 > addressable_y
            ):
                raise ValueError(
                    f"A speckle {tuple(extent)} m wide around {tilt} m "
                    "reaches past the field the SLM addresses, "
                    f"{addressable_x:.3g} m and {addressable_y:.3g} m from "
                    "the zeroth order along x and y, where the band of the "
                    "patterns aliases. Pass a smaller extent or tilt."
                )

        self.metadata["speckle_extent"] = extent
        self.metadata["speckle_tilt"] = None if uniform else tilt
        self.metadata["seed"] = seed
        self.phase_pattern_type = pattern

        half_extent = (
            None if extent is None else (extent[0] / 2, extent[1] / 2)
        )
        self.benchmark_calibration = benchmark_calibration
        self.phase_patterns = self._draw_patterns(
            half_extent, tilt, seed, verbose
        )
        self.roi_mask = self._region_of_interest(half_extent, tilt)

    def _draw_patterns(
        self,
        half_extent: tuple[float, float] | None,
        tilt: tuple[float, float],
        seed: int | None,
        verbose: bool,
    ) -> list[NDArray[np.float64]]:
        """Draw the random phase patterns.

        The tilt and the correction of :attr:`benchmark_calibration` are added
        to each pattern, and the sum is wrapped into one cycle.

        Args:
            half_extent: Half the speckle width ``(y, x)`` in the image plane,
                in metres, which sets the band limit. None draws every SLM
                pixel independently.
            tilt: Image-plane position ``(x, y)`` of the speckle centre in
                metres.
            seed: Seed for the pattern noise, or None to seed from the system
                entropy.
            verbose: Show a progress bar.
        """
        if self.benchmark_calibration is None:
            benchmark_phase = np.zeros(self.slm.resolution)
        else:
            # The record holds the incident field, so its correction is the
            # negative of its phase.
            benchmark_phase = -np.angle(
                as_image(self.benchmark_calibration.complex_amplitude)
                .detach()
                .cpu()
                .numpy()
            )

        if half_extent is None:
            # A uniform pattern is not band limited, so there is no band to
            # size.
            radius_fft_pixels = None
            band_mask = torch.ones(
                tuple(self.slm.resolution), dtype=torch.bool
            )
        else:
            radius_y, radius_x = (
                float(
                    half_extent[i]
                    / fourier_lens_pixel_size(
                        self.slm.wavelength,
                        self.slm_camera_model.focal_length,
                        self.slm.pixel_size[i],
                        self.slm.resolution[i],
                    )
                )
                for i in range(2)
            )
            radius_fft_pixels = (radius_y, radius_x)
            pixel_grid = get_pixel_grid(tuple(self.slm.resolution))
            band_mask = elliptical_mask(
                *pixel_grid, radius_x=radius_x, radius_y=radius_y
            )
        self.metadata["band_radius_fft_pixels"] = radius_fft_pixels

        tilt_phase = gpu_to_numpy(self.slm_camera_model.steering_phase(tilt))

        generator = torch.Generator(device=band_mask.device)
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)

        patterns = []
        for _ in progress(
            range(self.number_of_random_patterns),
            description="Generating phase patterns",
            verbose=verbose,
        ):
            if half_extent is None:
                phase = (
                    torch.rand(
                        tuple(self.slm.resolution),
                        generator=generator,
                        device=band_mask.device,
                    )
                    * 2
                    * torch.pi
                )
            else:
                phase = band_limited_random_phase(
                    band_mask, generator=generator
                )
            patterns.append(
                np.remainder(
                    phase.cpu().numpy() + tilt_phase + benchmark_phase,
                    2 * np.pi,
                )
            )
        return patterns

    def _region_of_interest(
        self,
        half_extent: tuple[float, float] | None,
        tilt: tuple[float, float],
    ) -> NDArray[np.bool_]:
        """The sensor pixels the fit compares, laid out on the whole sensor.

        Each sensor pixel is placed in the image plane through the camera
        mapping, so the region follows the camera's rotation, magnification and
        offset. A disc of :attr:`zeroth_order_mask_waists` fitted waists is
        left out around the zeroth order.

        Args:
            half_extent: Half the speckle width ``(y, x)`` in the image plane,
                in metres. None keeps every pixel the SLM can reach, the whole
                sensor.
            tilt: Image-plane position ``(x, y)`` of the speckle centre in
                metres.

        Raises:
            ValueError: The region is empty.
        """
        sensor_resolution = tuple(self.camera.sensor_resolution)
        if half_extent is None:
            # The light fills everything the SLM can reach, so the only thing
            # to keep out of the region is the undiffracted spot.
            speckle_mask = np.ones(sensor_resolution, dtype=bool)
        else:
            rows, columns = np.indices(sensor_resolution)
            positions = self.camera_mapping.sensor_to_image_plane(
                np.stack([columns.ravel(), rows.ravel()], axis=1)
            )
            speckle_mask = elliptical_mask(
                positions[:, 0].reshape(sensor_resolution),
                positions[:, 1].reshape(sensor_resolution),
                radius_x=half_extent[1],
                radius_y=half_extent[0],
                shift_x=tilt[0],
                shift_y=tilt[1],
            )

        zeroth_order_mask_radius = (
            self.zeroth_order_mask_waists * self.camera_mapping.spot_fit.waist
        )
        self.metadata["zeroth_order_mask_radius"] = zeroth_order_mask_radius
        radius_pixels = zeroth_order_mask_radius / float(
            np.min(self.camera.pixel_size)
        )
        excluded = self.camera_mapping.zeroth_order_mask(
            sensor_resolution, radius_pixels
        )

        roi_mask = speckle_mask & ~excluded
        if not roi_mask.any():
            raise ValueError(
                "The region of interest is empty, since the speckle region "
                "lies inside the disc kept out around the zeroth order. Pass "
                "a larger extent or a smaller zeroth_order_mask_waists."
            )
        return roi_mask

    def capture_camera_images(
        self,
        verbose: bool = True,
        set_fraction: float = 0.75,
    ) -> SpeckleCaptureData:
        """Display every generated phase pattern and capture the camera
        speckle.

        Call :meth:`generate_phase_patterns` first. It generates the patterns
        and the region of interest for the autoexposure.

        The exposure and the gain are set by an autoexposure on the first
        pattern (:meth:`_expose_for_patterns`) and held for the whole capture.
        The frames stream into the dataset file as they are captured, so an
        interrupted run keeps its captured frames. The exposure is set before
        the file is opened, because everything but the streamed frames goes
        into the tree first.

        The whole sensor is read out for the capture, and the camera's
        exposure, gain and region of interest are put back afterwards
        (:meth:`~hologradpy.hardware.camera.Camera.preserve_settings`). Frames
        are stored raw. The metadata records the exposure and the set fraction
        of the autoexposure, and the camera record holds the gain, so a fit can
        subtract a background measured at that exposure.

        Args:
            verbose: Show a progress bar while the frames are captured.
            set_fraction: The brightest speckle of the first pattern is exposed
                to this fraction of full scale, leaving headroom for brighter
                speckle in later patterns.

        Returns:
            SpeckleCaptureData: The record of the capture. A copy is also
            written inside the file.

        Raises:
            RuntimeError: The patterns have not been generated.
        """
        roi_mask = self.roi_mask
        if roi_mask is None:
            raise RuntimeError(
                "No region-of-interest mask yet. Call "
                "generate_phase_patterns() before capture_camera_images()."
            )

        bitdepth = self.slm.bitdepth
        patterns = [
            self.slm.phase_to_levels(pattern)
            for pattern in self.phase_patterns
        ]

        with self.camera.preserve_settings(full_sensor=True):
            # The camera is autoexposed before the capture, since the exposure
            # goes into the record. The record is written before the first
            # frame.
            self.metadata["exposure_time"] = self._expose_for_patterns(
                set_fraction, roi_mask
            )
            self.metadata["exposure_set_fraction"] = float(set_fraction)

            capture_data = self._capture_data(roi_mask)
            with CaptureStore.capture(
                self.dataset_path,
                capture_data,
                frame_shape=tuple(self.camera.sensor_resolution),
                slm_levels=patterns,
                phase_bitdepth=bitdepth,
            ) as store:
                for pattern in progress(
                    self.phase_patterns,
                    description="Capturing camera images",
                    verbose=verbose,
                ):
                    self.slm.set_phase(pattern)
                    store.append(self.camera.get_image())

        return capture_data

    def _expose_for_patterns(
        self, set_fraction: float, roi_mask: NDArray[np.bool_]
    ) -> float:
        """Autoexpose the camera on the first pattern.

        The camera autoexposes on the region of interest of the first pattern,
        in up to ``_AUTOEXPOSURE_MAX_ITERATIONS`` steps, and stays at the final
        exposure and gain.

        Args:
            set_fraction: The peak of the first pattern is exposed to this
                fraction of full scale.
            roi_mask: The region of interest on the whole sensor.

        Returns:
            float: The exposure in seconds, as read back from the camera.
        """
        roi = ROI.detect(roi_mask, pad=0)
        mask = roi.crop(roi_mask)

        self.slm.set_phase(self.phase_patterns[0])
        return self.camera.autoexpose(
            set_fraction=set_fraction,
            roi=roi,
            mask=mask,
            max_iterations=_AUTOEXPOSURE_MAX_ITERATIONS,
        )

    def _capture_data(self, roi_mask: NDArray[np.bool_]) -> SpeckleCaptureData:
        return SpeckleCaptureData(
            timestamp=datetime.now(),
            phase_pattern_type=self.phase_pattern_type,
            slm_data=SLMData.from_slm(self.slm),
            camera_data=CameraData.from_camera(self.camera),
            # Lean: the mapping's diagnostic frames are its own business, not
            # something every dataset that references it should carry.
            camera_mapping=self.camera_mapping.lean(),
            roi_mask=roi_mask,
            benchmark_calibration=self.benchmark_calibration,
            metadata=dict(self.metadata),
        )
