"""Read series from a Federal Reserve Board SDMX data package (zip).

A package holds one large XML data file. Each ``Series`` element has a ``SERIES_NAME``
attribute and many ``Obs`` elements (``TIME_PERIOD``, ``OBS_VALUE``, ``OBS_STATUS``).

Missing values: the Fed writes a missing observation as ``OBS_STATUS="ND"`` with
``OBS_VALUE="-9999"`` (a sentinel). Parsing therefore keys on the status, never on the
value, so -9999 can never be read as a number. Any status other than ``A`` is blank.

Safety: the zip is read in memory with size limits, nothing is extracted to disk, and XML
with entity declarations is rejected.
"""

from __future__ import annotations

import io
import zipfile
from collections.abc import Iterable
from xml.etree import ElementTree as ET

NORMAL_STATUS = "A"
MAX_ZIP_MEMBERS = 20


class FedPackageError(ValueError):
    """The package does not have the expected structure."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def read_member(zip_bytes: bytes, member: str, max_member_bytes: int) -> bytes:
    if zip_bytes[:2] != b"PK":
        raise FedPackageError("not a zip file (blocked or error page?)")
    try:
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_MEMBERS:
                raise FedPackageError(f"too many zip members: {len(infos)}")
            match = [i for i in infos if i.filename == member]
            if len(match) != 1:
                raise FedPackageError(f"expected one member {member!r}, found {len(match)}")
            if match[0].file_size > max_member_bytes:
                raise FedPackageError(f"member too large: {match[0].file_size} bytes")
            data = zf.read(match[0])
    except zipfile.BadZipFile as exc:
        raise FedPackageError(f"corrupt zip: {exc}") from exc
    if b"<!ENTITY" in data[:200_000] or b"<!DOCTYPE" in data[:2_000]:
        raise FedPackageError("XML declares entities or a DOCTYPE; refusing to parse")
    return data


def read_series(
    zip_bytes: bytes, member: str, wanted: Iterable[str], max_member_bytes: int
) -> dict[str, list[tuple[str, str | None]]]:
    """Return ``{series_name: [(TIME_PERIOD, value_text_or_None), ...]}`` for wanted series.

    ``None`` marks a blank (status not ``A``). Value text is kept exactly as published.
    Observation order is the file's order. Series that are not found are absent from the
    result, so the caller can report them.
    """
    wanted_set = set(wanted)
    data = read_member(zip_bytes, member, max_member_bytes)
    out: dict[str, list[tuple[str, str | None]]] = {}
    current: str | None = None
    for event, elem in ET.iterparse(io.BytesIO(data), events=("start", "end")):
        name = _local(elem.tag)
        if event == "start" and name == "Series":
            series_name = elem.attrib.get("SERIES_NAME")
            current = series_name if series_name in wanted_set else None
            if current is not None:
                if current in out:
                    raise FedPackageError(f"series {current!r} appears twice")
                out[current] = []
        elif event == "end" and name == "Obs" and current is None:
            elem.clear()  # unwanted series: free memory as we go
        elif event == "end" and name == "Obs":
            period = elem.attrib.get("TIME_PERIOD")
            if not period:
                raise FedPackageError(f"{current}: observation without TIME_PERIOD")
            status = elem.attrib.get("OBS_STATUS", "")
            value = elem.attrib.get("OBS_VALUE")
            out[current].append(
                (period, value if status == NORMAL_STATUS and value not in (None, "") else None)
            )
            elem.clear()
        elif event == "end" and name == "Series":
            current = None
            elem.clear()
    return out
