"""Saving and loading of measurement records.

Three kinds of thing get written to disk in this library, and they are kept
deliberately separate:

* **Records** are measurement results and metadata: camera mappings, device
  snapshots, wavefront calibrations, retrieval results. They carry no learnable
  state and they are handled by :class:`SaveableRecord` below. A record may
  hold arrays, and some hold one per iteration of a run, but a full sensor
  frame per sample belongs in a dataset.
* **Checkpoints** are anything carrying learnable state, saved through torch by
  :meth:`hologradpy.optics.systems.OpticalSystem.save` and
  :meth:`hologradpy.optics.modules.OpticsModule.save`.
* **Datasets** are bulk per-sample arrays, written by
  :class:`hologradpy.datasets.CaptureStore` and
  :class:`hologradpy.datasets.RetrievalStepStore` into one self-describing
  file.

Only the record format is safe to open from someone else. A checkpoint is a
pickle, read back with ``weights_only=False`` because it stores the constructor
arguments needed to rebuild the object, so opening one runs whatever it
contains.

A record is written as ASDF: a YAML tree naming its contents, followed by the
arrays as binary blocks. What identifies a type on disk is a versioned tag URI,
``asdf://hologradpy.org/tags/camera_mapping-1.0.0``.

A class joins the format by being a dataclass with decorator
:func:`record_type`. Types that are not dataclasses need a converter as
implemented for torch tensors and
:class:`~hologradpy.optics.complex_amplitude.ComplexAmplitude`.
"""

from __future__ import annotations

import contextlib
import os
import typing
from collections.abc import Generator, Mapping, Sequence
from dataclasses import MISSING, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, TypeAlias, TypeVar

import asdf
import numpy as np
import torch
from asdf.extension import Converter, Extension, SerializationContext

from .optics.complex_amplitude import COMPONENT_DIM, ComplexAmplitude
from .phase_levels import LinearResponse, LookupResponse
from .record import Record

NAMESPACE = "asdf://hologradpy.org"

# Every type that can be written, by the stable name it is written under.
RECORD_TYPES: dict[str, type[Record]] = {}


T = TypeVar("T", bound=Record)


def record_type(name: str, version: int = 1) -> Callable[[type[T]], type[T]]:
    """Register a class under a name that does not change when the class moves.

    Args:
        name: What the class is called on disk. Snake case by convention, and
            never changed once files carrying it exist.
        version: Bumped when the fields change in a way older files need help
            with, at which point the class also gains a
            :meth:`SaveableRecord._migrate`.

    Returns:
        Callable[[type[T]], type[T]]: A decorator that registers the class and
        hands it back.

    Raises:
        TypeError: when the class is not a dataclass. The converter writes a
            record by walking :func:`dataclasses.fields`, so a plain class
            registers without complaint and then fails at the first save.
    """

    def decorate(cls: type[T]) -> type[T]:
        if not is_dataclass(cls):
            raise TypeError(
                f"{cls.__name__} is not a dataclass, so it cannot be written "
                f"as the {name!r} record. Make it one, or give it a Converter "
                "as the torch tensor and ComplexAmplitude types have."
            )
        cls.RECORD_TYPE = name
        cls.RECORD_VERSION = version
        RECORD_TYPES[name] = cls
        install_extension()
        return cls

    return decorate


def _tag_for(name: str, version: int) -> str:
    return f"{NAMESPACE}/tags/{name}-{version}.0.0"


def _name_and_version(tag: str) -> tuple[str, int]:
    stem = tag.rsplit("/", 1)[-1]
    name, _, semver = stem.rpartition("-")
    return name, int(semver.split(".")[0])


# The node types that asdf's Converter.from_yaml_tree declares.
_YamlNode: TypeAlias = Mapping[Any, Any] | Sequence[Any] | str


def _as_mapping(node: _YamlNode, tag: str) -> Mapping[Any, Any]:
    """Narrow ``node`` to the mapping that every converter of this module
    writes.

    Args:
        node: The node of ``tag``, as asdf passes it to ``from_yaml_tree``.
        tag: The tag of the node, for the error message.

    Returns:
        Mapping[Any, Any]: ``node`` itself.

    Raises:
        TypeError: when the node is a sequence or a string.
    """
    if not isinstance(node, Mapping):
        raise TypeError(
            f"Expected a mapping under {tag}, got a {type(node).__name__}."
        )
    return node


class RecordConverter(Converter):
    """One converter for every registered dataclass.

    ASDF picks a converter by the object's type and writes the tag returned by
    :meth:`select_tag`, so a single converter serves all of them.
    """

    def __init__(self, record_types: dict[str, type[Record]]) -> None:
        self._record_types = record_types

    @property
    def tags(self) -> list[str]:
        # Every version of each name, not only the current one: a converter is
        # consulted only for the tags it claims, so claiming the current
        # version alone would leave an older file unrecognized and its
        # migration unreachable.
        return [
            _tag_for(name, version)
            for name, cls in self._record_types.items()
            for version in range(1, cls.RECORD_VERSION + 1)
        ]

    @property
    def types(self) -> list[type]:
        return list(self._record_types.values())

    def select_tag(
        self, obj: Any, tags: list[str], ctx: SerializationContext
    ) -> str:
        return _tag_for(type(obj).RECORD_TYPE, type(obj).RECORD_VERSION)

    def to_yaml_tree(
        self, obj: Any, tag: str, ctx: SerializationContext
    ) -> dict:
        # Values pass straight through: ASDF walks them and tags anything it
        # knows, including nested records and numpy arrays.
        return {
            field.name: _to_yaml(getattr(obj, field.name))
            for field in fields(obj)
        }

    def from_yaml_tree(
        self, node: _YamlNode, tag: str, ctx: SerializationContext
    ) -> Any:
        node = _as_mapping(node, tag)
        name, version = _name_and_version(tag)
        if name not in RECORD_TYPES:
            raise TypeError(
                f"This file holds a {name!r} record, which no class is "
                "registered for. It was written by a newer version, or the "
                "registration was removed."
            )
        cls = RECORD_TYPES[name]
        # Tuples and datetimes are restored first, so a migration sees plain
        # values.
        stored = {key: _from_yaml(value) for key, value in node.items()}

        if version < cls.RECORD_VERSION:
            stored = cls._migrate(version, stored)

        declared = {field.name: field for field in fields(cls)}
        required = {
            field.name
            for field in declared.values()
            if field.default is MISSING and field.default_factory is MISSING
        }
        missing = required - stored.keys()
        if missing:
            raise TypeError(
                f"A stored {name!r} is missing {sorted(missing)}, which "
                f"{cls.__name__} requires and has no default for. Add a "
                f"_migrate for version {version}."
            )

        # Unknown keys are dropped, so a field the class no longer declares is
        # not an error. Declared tuple fields are coerced back, since YAML has
        # no tuple.
        return cls(
            **{
                key: _coerce(stored[key], declared[key].type)
                for key in declared.keys() & stored.keys()
            }
        )


class TensorConverter(Converter):
    """torch tensors, stored as the numpy array ASDF already handles."""

    tags: list[str] = [f"{NAMESPACE}/tags/torch_tensor-1.0.0"]
    types: list[type] = [torch.Tensor, torch.nn.Parameter]

    def to_yaml_tree(
        self, obj: torch.Tensor, tag: str, ctx: SerializationContext
    ) -> dict:
        return {"data": obj.detach().cpu().numpy()}

    def from_yaml_tree(
        self, node: _YamlNode, tag: str, ctx: SerializationContext
    ) -> torch.Tensor:
        node = _as_mapping(node, tag)
        return torch.from_numpy(np.asarray(node["data"]))


class ComplexAmplitudeConverter(Converter):
    """Fields on disk.

    A version 1 file holds ``(*batch, wavelength, H, W)`` data with no
    component axis and no pose.
    """

    tags: list[str] = [
        f"{NAMESPACE}/tags/complex_amplitude-2.0.0",
        f"{NAMESPACE}/tags/complex_amplitude-1.0.0",
    ]
    types: list[type] = [ComplexAmplitude]

    def select_tag(
        self, obj: ComplexAmplitude, tags: list[str], ctx: SerializationContext
    ) -> str:
        return self.tags[0]

    def to_yaml_tree(
        self, obj: ComplexAmplitude, tag: str, ctx: SerializationContext
    ) -> dict:
        # Power is not stored: it is the integral of the intensity, so the data
        # carries it already.
        geometry = obj.geometry
        tree = {
            "data": obj.as_tensor().detach().cpu().numpy(),
            "wavelength": obj.wavelength.detach().cpu().numpy(),
            "pixel_size": obj.pixel_size.detach().cpu().numpy(),
        }
        if geometry.origin is not None:
            tree["origin"] = geometry.origin.detach().cpu().numpy()
        if geometry.rotation is not None:
            tree["rotation"] = geometry.rotation.detach().cpu().numpy()
        return tree

    def from_yaml_tree(
        self, node: _YamlNode, tag: str, ctx: SerializationContext
    ) -> ComplexAmplitude:
        node = _as_mapping(node, tag)
        data = torch.from_numpy(np.asarray(node["data"]))
        wavelength = torch.from_numpy(np.asarray(node["wavelength"]))
        if tag.endswith("-1.0.0") and data.ndim > 3:
            # A version 1 file has no component axis, so every leading axis is
            # batch.
            data = data.unsqueeze(COMPONENT_DIM)
        field = ComplexAmplitude(
            data,
            wavelength=wavelength,
            pixel_size=torch.from_numpy(np.asarray(node["pixel_size"])),
        )
        origin = node.get("origin")
        rotation = node.get("rotation")
        if origin is None and rotation is None:
            return field
        return field.with_geometry(
            origin=None
            if origin is None
            else torch.from_numpy(np.asarray(origin)),
            rotation=(
                None
                if rotation is None
                else torch.from_numpy(np.asarray(rotation))
            ),
        )


def _to_yaml(value: Any) -> Any:
    """Prepare a value for the YAML tree.

    Only two things need help: YAML has no tuple, so one would come back as a
    list and fail somewhere far away, and a datetime is not a scalar ASDF
    round-trips through a tag of its own.

    Args:
        value: The field value to write, walked into if it is a tuple, list or
            dict.

    Returns:
        Any: The value, with every tuple and datetime inside it wrapped in a
        dict carrying a marker key.
    """
    if isinstance(value, tuple):
        return {"__tuple__": [_to_yaml(item) for item in value]}
    if isinstance(value, datetime):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, list):
        return [_to_yaml(item) for item in value]
    if isinstance(value, dict):
        return {key: _to_yaml(item) for key, item in value.items()}
    return value


def _from_yaml(value: Any) -> Any:
    if isinstance(value, dict):
        if set(value) == {"__tuple__"}:
            return tuple(_from_yaml(item) for item in value["__tuple__"])
        if set(value) == {"__datetime__"}:
            return datetime.fromisoformat(value["__datetime__"])
        return {key: _from_yaml(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_yaml(item) for item in value]
    return value


def _coerce(value: Any, declared_type: type | str) -> Any:
    """Restore a declared tuple field, which YAML flattened to a list.

    Args:
        value: The stored value, with its tuples and datetimes already
            restored.
        declared_type: The annotation the dataclass field carries, either the
            object itself or the string a postponed annotation leaves behind.

    Returns:
        Any: The value, as a tuple where the field declares one.
    """
    if typing.get_origin(declared_type) is tuple and isinstance(value, list):
        return tuple(value)
    if isinstance(declared_type, str) and declared_type.startswith("tuple"):
        if isinstance(value, list):
            return tuple(value)
    return value


class RecordExtension(Extension):
    extension_uri = f"{NAMESPACE}/extensions/records-1.0.0"

    def __init__(self, record_types: dict[str, type[Record]]) -> None:
        self._record_converter = RecordConverter(record_types)

    @property
    def converters(self) -> list[Converter]:
        return [
            self._record_converter,
            TensorConverter(),
            ComplexAmplitudeConverter(),
        ]

    @property
    def tags(self) -> list[str]:
        return [tag for converter in self.converters for tag in converter.tags]


def install_extension() -> None:
    """Register every currently known record type with ASDF.

    Called again whenever the registry changes.
    """
    config = asdf.get_config()
    for existing in list(config.extensions):
        if (
            getattr(existing, "extension_uri", None)
            == RecordExtension.extension_uri
        ):
            config.remove_extension(existing.extension_uri)
    config.add_extension(RecordExtension(RECORD_TYPES))


@contextlib.contextmanager
def registered_as(name: str, cls: type[Record]) -> Generator[None, None, None]:
    """Point a stable name at a different class for the duration of the block.

    For reading a file whose class has been superseded.

    Args:
        name: The name on disk to point elsewhere.
        cls: The class that name is read as inside the block.
    """
    previous = RECORD_TYPES.get(name)
    RECORD_TYPES[name] = cls
    install_extension()
    try:
        yield
    finally:
        if previous is None:
            del RECORD_TYPES[name]
        else:
            RECORD_TYPES[name] = previous
        install_extension()


@contextlib.contextmanager
def converter_errors_raised() -> Generator[None, None, None]:
    """Let a converter that fails raise its own error while a file is read.

    A record that misses a required field, with no ``_migrate`` to add it, is
    one such error. By default, asdf 6 reports the error as a warning and
    returns the node unconverted.
    """
    with asdf.config_context() as config:
        config.warn_on_failed_conversion = False
        yield


def check_record_recognized(record: Any, source: str | os.PathLike) -> None:
    """Raise if ASDF handed back a raw tagged tree in place of a record.

    Args:
        record: Whatever came back from the tree.
        source: The file it came from, named in the error.

    Raises:
        TypeError: when no class is registered for the tag on disk.
    """
    tag = getattr(record, "_tag", None)
    if tag is not None:
        raise TypeError(
            f"{source} holds a {tag!r} record, which no class is registered "
            "for. It was written by a newer version of hologradpy, or by a "
            "class whose registration has since been removed."
        )


def attach_source_path(value: Any, path: str | os.PathLike) -> None:
    """Tell every record in ``value`` which file it came from.

    Args:
        value: A record, or a dataclass, list, tuple or dict holding records.
        path: The file the records were read from.
    """
    if isinstance(value, SaveableRecord):
        object.__setattr__(value, "_source_path", Path(path))
    if is_dataclass(value) and not isinstance(value, type):
        for entry in fields(value):
            attach_source_path(getattr(value, entry.name), path)
    elif isinstance(value, (list, tuple)):
        for item in value:
            attach_source_path(item, path)
    elif isinstance(value, dict):
        for item in value.values():
            attach_source_path(item, path)


class SaveableRecord(Record):
    """Mixin giving a result dataclass a versioned, type-checked
    ``save``/``load`` pair.

    Mix it into a dataclass, wear :func:`record_type`, and the pair comes for
    free::

        @record_type("camera_mapping")
        @dataclass(frozen=True)
        class CameraMapping(SaveableRecord):
            ...

        mapping.save("mapping.asdf")
        mapping = CameraMapping.load("mapping.asdf")
    """

    _source_path: Path | None = None

    @property
    def source_directory(self) -> Path | None:
        """The directory this record was read from, or None if it was never
        read.
        """
        return (
            None
            if self._source_path is None
            else Path(self._source_path).parent
        )

    def save(self, filename: str | os.PathLike) -> None:
        """Write this record to ``filename``, and create its folder if it is
        missing.

        Args:
            filename: The file to write.
        """
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        asdf.AsdfFile({"record": self}).write_to(str(path))

    @classmethod
    def load(cls: type[RecordType], filename: str | os.PathLike) -> RecordType:
        """Read a record of this class back from ``filename``.

        Args:
            filename: The file to read.

        Returns:
            RecordType: The record the file holds.

        Raises:
            TypeError: when the file holds a record of an unrelated class, one
                that no class is registered for, or an older version that
                misses a required field, with no ``_migrate`` to add it.
        """
        path = Path(filename)
        with converter_errors_raised():
            # memmap=False so the arrays outlive the closed file, which a small
            # record can afford and a caller expects.
            with asdf.open(str(path), lazy_load=False, memmap=False) as file:
                record = file["record"]

        check_record_recognized(record, path)

        if not isinstance(record, cls):
            raise TypeError(
                f"{path} holds a {type(record).__name__}, not a "
                f"{cls.__name__}."
            )
        attach_source_path(record, path)
        return record


RecordType = TypeVar("RecordType", bound=SaveableRecord)


def register_dataclass(cls: type[T], name: str, version: int = 1) -> type[T]:
    """Register a nested dataclass that is not itself a record.

    ``ROI``, the visualization data and anything else that only ever travels
    inside a record. Written for classes that cannot wear the decorator because
    they are declared elsewhere. :func:`record_type` does the checking.

    Args:
        cls: The dataclass to register.
        name: What the class is called on disk.
        version: Bumped when the fields change in a way older files need help
            with.

    Returns:
        type[T]: The same class, now carrying its name and version.
    """
    return record_type(name, version)(cls)


register_dataclass(LinearResponse, "linear_phase_response")
register_dataclass(LookupResponse, "lookup_phase_response")
