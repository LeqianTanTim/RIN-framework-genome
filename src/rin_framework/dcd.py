#!/usr/bin/env python3
"""Record-validated shared DCD reader for residue contact calculations."""

from __future__ import annotations

import operator
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np


class DCDFormatError(ValueError):
    """Raised when a DCD violates the supported no-fixed-atoms CHARMM layout."""


@dataclass(frozen=True)
class DCDHeader:
    magic: str
    endian: str
    declared_frames: int
    start_step: int
    save_interval: int
    declared_steps: int
    fixed_atoms: int
    delta: float
    has_unit_cell: bool
    charmm_version: int
    atom_count: int
    titles: tuple[str, ...]
    data_offset: int

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["titles"] = list(self.titles)
        result["endianness"] = "little" if self.endian == "<" else "big"
        return result


class DCDReader:
    """Read and validate float32 DCD trajectories with no fixed atoms.

    Initialization scans record markers for every declared frame.  This is a
    seek-only validation pass: coordinate payloads are read only when a frame
    is requested.
    """

    _SUPPORTED_MAGIC = {b"CORD", b"VELD"}
    _HEADER_RECORD_SIZE = 84
    _UNIT_CELL_SIZES = {24, 48}

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._file: BinaryIO = self.path.open("rb")
        self._file_size = self.path.stat().st_size
        self._frame_offsets: list[int] = []
        try:
            self.header = self._parse_header()
            self._scan_frame_records()
        except Exception:
            self._file.close()
            raise

    @property
    def atom_count(self) -> int:
        return self.header.atom_count

    @property
    def n_frames(self) -> int:
        return len(self._frame_offsets)

    @property
    def file_size(self) -> int:
        return self._file_size

    def _parse_header(self) -> DCDHeader:
        handle = self._file
        marker_bytes = handle.read(4)
        if len(marker_bytes) != 4:
            raise DCDFormatError("DCD is too short to contain a header record")

        little = struct.unpack("<i", marker_bytes)[0]
        big = struct.unpack(">i", marker_bytes)[0]
        if little == self._HEADER_RECORD_SIZE:
            endian = "<"
        elif big == self._HEADER_RECORD_SIZE:
            endian = ">"
        else:
            raise DCDFormatError(
                f"Unsupported DCD header marker: little={little}, big={big}"
            )
        self.endian = endian

        payload = handle.read(self._HEADER_RECORD_SIZE)
        if len(payload) != self._HEADER_RECORD_SIZE:
            raise DCDFormatError("Truncated DCD control header")
        closing = self._read_i32()
        if closing != self._HEADER_RECORD_SIZE:
            raise DCDFormatError(
                f"DCD header record mismatch: {self._HEADER_RECORD_SIZE} != {closing}"
            )

        magic = payload[:4]
        if magic not in self._SUPPORTED_MAGIC:
            raise DCDFormatError(f"Unsupported DCD magic: {magic!r}")
        control = payload[4:]
        values = struct.unpack(f"{endian}20i", control)
        declared_frames = int(values[0])
        fixed_atoms = int(values[8])
        delta = float(struct.unpack(f"{endian}f", control[36:40])[0])
        if declared_frames <= 0:
            raise DCDFormatError(
                f"DCD must declare a positive frame count, got {declared_frames}"
            )
        if fixed_atoms != 0:
            raise DCDFormatError(
                "Fixed-atom DCD trajectories are not supported; "
                f"header declares {fixed_atoms} fixed atoms"
            )

        title_payload = self._read_record_payload()
        if len(title_payload) < 4:
            raise DCDFormatError("DCD title record is too short")
        title_count = struct.unpack(f"{endian}i", title_payload[:4])[0]
        expected_title_size = 4 + 80 * title_count
        if title_count < 0 or len(title_payload) != expected_title_size:
            raise DCDFormatError(
                "Malformed DCD title record: "
                f"count={title_count}, payload={len(title_payload)}"
            )
        titles = tuple(
            title_payload[4 + 80 * index : 4 + 80 * (index + 1)]
            .split(b"\x00", 1)[0]
            .decode("ascii", errors="replace")
            .rstrip()
            for index in range(title_count)
        )

        atom_payload = self._read_record_payload(expected_length=4)
        atom_count = struct.unpack(f"{endian}i", atom_payload)[0]
        if atom_count <= 0:
            raise DCDFormatError(f"DCD declares invalid atom count {atom_count}")

        return DCDHeader(
            magic=magic.decode("ascii"),
            endian=endian,
            declared_frames=declared_frames,
            start_step=int(values[1]),
            save_interval=int(values[2]),
            declared_steps=int(values[3]),
            fixed_atoms=fixed_atoms,
            delta=delta,
            has_unit_cell=bool(values[10]),
            charmm_version=int(values[19]),
            atom_count=atom_count,
            titles=titles,
            data_offset=handle.tell(),
        )

    def _scan_frame_records(self) -> None:
        handle = self._file
        handle.seek(self.header.data_offset)
        coordinate_bytes = self.header.atom_count * 4

        for frame_index in range(self.header.declared_frames):
            if handle.tell() >= self._file_size:
                raise DCDFormatError(
                    f"DCD ended before declared frame {frame_index}"
                )
            self._frame_offsets.append(handle.tell())
            if self.header.has_unit_cell:
                self._skip_record(allowed_lengths=self._UNIT_CELL_SIZES)
            for axis in "xyz":
                try:
                    self._skip_record(expected_length=coordinate_bytes)
                except DCDFormatError as error:
                    raise DCDFormatError(
                        f"Invalid {axis}-coordinate record in frame {frame_index}: {error}"
                    ) from error

        final_position = handle.tell()
        if final_position != self._file_size:
            raise DCDFormatError(
                "DCD file length does not match declared frames: "
                f"parsed={final_position}, size={self._file_size}, "
                f"trailing={self._file_size - final_position}"
            )

    def _read_i32(self) -> int:
        raw = self._file.read(4)
        if len(raw) != 4:
            raise DCDFormatError("Unexpected EOF while reading a record marker")
        return int(struct.unpack(f"{self.endian}i", raw)[0])

    def _read_record_payload(self, expected_length: int | None = None) -> bytes:
        length = self._read_i32()
        if length < 0:
            raise DCDFormatError(f"Negative DCD record length {length}")
        if expected_length is not None and length != expected_length:
            raise DCDFormatError(
                f"Expected record length {expected_length}, found {length}"
            )
        if self._file.tell() + length + 4 > self._file_size:
            raise DCDFormatError(f"Record of {length} bytes extends beyond end of DCD")
        payload = self._file.read(length)
        if len(payload) != length:
            raise DCDFormatError(
                f"Truncated DCD record payload: expected {length}, got {len(payload)}"
            )
        closing = self._read_i32()
        if closing != length:
            raise DCDFormatError(
                f"DCD record marker mismatch: opening={length}, closing={closing}"
            )
        return payload

    def _skip_record(
        self,
        expected_length: int | None = None,
        allowed_lengths: set[int] | None = None,
    ) -> int:
        length = self._read_i32()
        if length < 0:
            raise DCDFormatError(f"Negative DCD record length {length}")
        if expected_length is not None and length != expected_length:
            raise DCDFormatError(
                f"Expected record length {expected_length}, found {length}"
            )
        if allowed_lengths is not None and length not in allowed_lengths:
            raise DCDFormatError(
                f"Expected record length in {sorted(allowed_lengths)}, found {length}"
            )
        payload_end = self._file.tell() + length
        if payload_end + 4 > self._file_size:
            raise DCDFormatError(
                f"Record of {length} bytes extends beyond end of DCD"
            )
        self._file.seek(payload_end)
        closing = self._read_i32()
        if closing != length:
            raise DCDFormatError(
                f"DCD record marker mismatch: opening={length}, closing={closing}"
            )
        return length

    def _validate_index(self, index: int) -> int:
        if isinstance(index, (bool, np.bool_)):
            raise TypeError("Frame index must be an integer, not a boolean")
        normalized = operator.index(index)
        if normalized < 0 or normalized >= self.n_frames:
            raise IndexError(
                f"Frame index {normalized} is outside [0, {self.n_frames - 1}]"
            )
        return normalized

    def read_frame(self, index: int) -> np.ndarray:
        """Return one frame as native float32 ``(n_atoms, 3)`` coordinates."""
        frame_index = self._validate_index(index)
        self._file.seek(self._frame_offsets[frame_index])
        if self.header.has_unit_cell:
            unit_cell = self._read_record_payload()
            if len(unit_cell) not in self._UNIT_CELL_SIZES:
                raise DCDFormatError(
                    f"Unexpected unit-cell record length {len(unit_cell)}"
                )

        dtype = np.dtype(f"{self.endian}f4")
        dimensions = []
        expected_bytes = self.atom_count * 4
        for axis in "xyz":
            payload = self._read_record_payload(expected_length=expected_bytes)
            values = np.frombuffer(payload, dtype=dtype)
            if values.size != self.atom_count:
                raise DCDFormatError(
                    f"Frame {frame_index} {axis} axis has {values.size} atoms; "
                    f"expected {self.atom_count}"
                )
            dimensions.append(values.astype(np.float32, copy=True))

        coordinates = np.column_stack(dimensions)
        if coordinates.shape != (self.atom_count, 3):
            raise DCDFormatError(
                f"Unexpected coordinate shape {coordinates.shape} in frame {frame_index}"
            )
        if not np.isfinite(coordinates).all():
            bad = int(np.size(coordinates) - np.isfinite(coordinates).sum())
            raise DCDFormatError(
                f"Frame {frame_index} contains {bad} non-finite coordinate values"
            )
        return coordinates

    def read_frames(self, indices: Iterable[int]) -> Iterable[tuple[int, np.ndarray]]:
        for index in indices:
            normalized = self._validate_index(index)
            yield normalized, self.read_frame(normalized)

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def __enter__(self) -> "DCDReader":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
