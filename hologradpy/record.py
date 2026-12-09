"""The base class of every record that serialization registers."""

from __future__ import annotations

from dataclasses import Field
from typing import Any, ClassVar


class Record:
    """Base of every dataclass that :func:`record_type` registers.

    The decorator sets the name and the version the class is written under.
    """

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    RECORD_TYPE: ClassVar[str]
    RECORD_VERSION: ClassVar[int] = 1

    @classmethod
    def _migrate(cls, version: int, stored: dict) -> dict:
        """Bring an older record's fields up to this class's current shape.

        Overridden alongside a bump to ``version`` in :func:`record_type`. The default
        passes the fields through, which is right while only additions with defaults and
        removals have happened.

        Args:
            version: The version the stored fields were written at.
            stored: The fields as they were read from the file, with their tuples and
                datetimes restored.

        Returns:
            dict: The fields in the shape this class's constructor takes.
        """
        return stored
