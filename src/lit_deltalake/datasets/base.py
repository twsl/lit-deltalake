from abc import ABC, abstractmethod
from collections.abc import Sequence
import hashlib
import json
from typing import Any, cast

from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import Dataset

from lit_deltalake.datasets.conversion import RowType, dataclass_columns, to_sample
from lit_deltalake.readers.base import DeltaReader
from lit_deltalake.readers.types import ColumnSpec, DeltaScan, Record, SampleT, Transform
from lit_deltalake.utils.errors import InvalidDatasetConfigurationError


class BaseDeltaDataset[SampleT](ABC, Dataset[SampleT], Stateful):
    """Shared configuration and record conversion for Delta datasets."""

    reader: DeltaReader
    scan: DeltaScan
    column_specs: tuple[ColumnSpec, ...] | None
    row_type: RowType | None
    transform: Transform | None
    row_transform: Transform | None

    def __init__(
        self,
        reader: DeltaReader,
        scan: DeltaScan,
        column_specs: tuple[ColumnSpec, ...] | None,
        row_transform: Transform | None,
        row_type: RowType | None,
        transform: Transform | None,
    ) -> None:
        """Initialize shared Delta dataset configuration.

        Args:
            reader: Reader used to scan the table.
            scan: Configuration for the table snapshot.
            column_specs: Optional mappings from source columns to sample fields.
            row_transform: Optional transform applied to each selected row.
            row_type: Optional dataclass type used to construct samples.
            transform: Optional transform applied to each selected row.

        Raises:
            InvalidDatasetConfigurationError: If shared configuration is invalid.
        """
        super().__init__()
        self.reader = reader
        self.scan = scan
        self.column_specs = column_specs or self._default_column_specs(scan)
        self.transform = self._resolve_transform(row_transform, transform)
        self.row_transform = self.transform
        self.row_type = row_type
        self._validate_common_configuration()

    @staticmethod
    def _default_column_specs(scan: DeltaScan) -> tuple[ColumnSpec, ...] | None:
        """Create default column mappings from selected scan columns.

        Args:
            scan: Configuration containing selected columns.

        Returns:
            One mapping per selected column, or None when columns are not explicit.
        """
        if scan.columns is None:
            return None
        return tuple(ColumnSpec(column) for column in scan.columns)

    @staticmethod
    def _resolve_transform(row_transform: Transform | None, transform: Transform | None) -> Transform | None:
        """Resolve the backwards-compatible transform aliases.

        Args:
            row_transform: Legacy transform argument.
            transform: Preferred transform argument.

        Returns:
            The configured transform, or None.

        Raises:
            InvalidDatasetConfigurationError: If both transform arguments are provided.
        """
        if row_transform is not None and transform is not None:
            raise InvalidDatasetConfigurationError("Provide transform or row_transform, not both.")
        return transform if transform is not None else row_transform

    def _validate_common_configuration(self) -> None:
        """Validate column mappings and dataclass field alignment."""
        if self.column_specs is None:
            if self.row_type is not None:
                raise InvalidDatasetConfigurationError("row_type requires explicit column_specs or scan.columns.")
            return
        if self.scan.columns is not None and {spec.source for spec in self.column_specs} - set(self.scan.columns):
            raise InvalidDatasetConfigurationError("Every ColumnSpec source must be selected by the scan.")
        output_names = [spec.output_name for spec in self.column_specs]
        if len(set(output_names)) != len(output_names):
            raise InvalidDatasetConfigurationError("ColumnSpec output names must be unique.")
        if self.row_type is not None and tuple(output_names) != dataclass_columns(self.row_type):
            raise InvalidDatasetConfigurationError(
                "ColumnSpec output names must match row_type dataclass fields in order."
            )

    @abstractmethod
    def _validate_configuration(self) -> None:
        """Validate configuration specific to the concrete dataset protocol."""

    def state_dict(self) -> dict[str, Any]:
        """Return serializable reader and transform state."""
        state: dict[str, Any] = {
            "reader": self.reader.state_dict(),
            "scan_identity": self._scan_identity(),
        }
        transform_state = self._stateful_component_state()
        if transform_state is not None:
            state["transform_state"] = transform_state
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore reader and stateful transform state."""
        if not isinstance(state_dict, dict):
            raise TypeError("dataset state must be a dictionary.")
        scan_identity = state_dict.get("scan_identity")
        if scan_identity is None:
            if state_dict.get("row_positions") or state_dict.get("position", 0):
                raise ValueError("Checkpoint is missing scan identity for mid-epoch resume.")
        elif not isinstance(scan_identity, str):
            raise TypeError("scan_identity must be a string.")
        elif scan_identity != self._scan_identity():
            raise ValueError("Checkpoint scan identity does not match the configured scan and transform pipeline.")
        reader_state = state_dict.get("reader", {})
        if not isinstance(reader_state, dict):
            raise TypeError("reader state must be a dictionary.")
        self.reader.load_state_dict(reader_state)
        transform_state = state_dict.get("transform_state")
        if transform_state is not None:
            self._load_stateful_component_state(transform_state)

    @staticmethod
    def _callback_identity(callback: object | None) -> tuple[str, str] | None:
        if callback is None:
            return None
        callback_type = type(callback)
        return (
            getattr(callback, "__module__", callback_type.__module__),
            getattr(callback, "__qualname__", callback_type.__qualname__),
        )

    def _stateful_components(self) -> tuple[object | None, ...]:
        transforms = (self.transform,) if callable(self.transform) else tuple(self.transform or ())
        column_components = tuple(
            component for spec in self.column_specs or () for component in (spec.decoder, spec.transform)
        )
        return (*transforms, *column_components)

    def _stateful_component_state(self) -> list[dict[str, Any] | None] | None:
        component_state = []
        for component in self._stateful_components():
            state_dict = getattr(component, "state_dict", None)
            component_state.append(state_dict() if callable(state_dict) else None)
        return component_state if any(state is not None for state in component_state) else None

    def _load_stateful_component_state(self, state: object) -> None:
        if not isinstance(state, list) or len(state) != len(self._stateful_components()):
            raise TypeError("Checkpoint transform state does not match the configured transform pipeline.")
        for component, component_state in zip(self._stateful_components(), state, strict=True):
            if component_state is None:
                continue
            if not isinstance(component_state, dict):
                raise TypeError("transform component state must be a dictionary.")
            load_state_dict = getattr(component, "load_state_dict", None)
            if not callable(load_state_dict):
                raise TypeError("Checkpoint contains state for a non-stateful transform component.")
            load_state_dict(component_state)

    def _scan_identity(self) -> str:
        filters = []
        for clause in self.scan.filters:
            value = clause.value
            if isinstance(value, Sequence) and not isinstance(value, str):
                value = list(value)
            function_type = type(clause.function)
            filters.append(
                (
                    clause.column,
                    value,
                    getattr(clause.function, "__module__", function_type.__module__),
                    getattr(clause.function, "__qualname__", function_type.__qualname__),
                )
            )
        reader_type = type(self.reader)
        transforms = (self.transform,) if callable(self.transform) else tuple(self.transform or ())
        identity = {
            "table_uri": self.scan.table_uri,
            "columns": self.scan.columns,
            "filters": filters,
            "version": self.scan.version,
            "storage_options": dict(sorted((self.scan.storage_options or {}).items())),
            "batch_size": self.scan.batch_size,
            "reader": (reader_type.__module__, reader_type.__qualname__),
            "column_specs": [
                (
                    spec.source,
                    spec.name,
                    self._callback_identity(spec.decoder),
                    self._callback_identity(spec.transform),
                )
                for spec in self.column_specs or ()
            ],
            "row_type": self._callback_identity(self.row_type),
            "transforms": [self._callback_identity(callback) for callback in transforms],
        }
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def transform_record(self, record: Record) -> SampleT:
        """Convert one Arrow-derived Python record into the configured sample.

        ``RecordBatch.to_pylist()`` has already converted the Arrow row into a
        Python mapping when this hook runs. Column decoders, column transforms,
        dataclass construction, and the whole-sample transform are applied
        here. Subclasses can override this method to customize per-record
        conversion.
        """
        if self.column_specs is None:
            converted: Any = to_sample(record, self.row_type, self.transform)
            return cast(SampleT, converted)
        sample: Record = {}
        for spec in self.column_specs:
            value = record[spec.source]
            if spec.decoder is not None:
                value = spec.decoder(value)
            if spec.transform is not None:
                value = spec.transform(value)
            sample[spec.output_name] = value
        converted: Any = to_sample(sample, self.row_type, self.transform)
        return cast(SampleT, converted)
