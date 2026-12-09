from collections.abc import Iterator
import random
from typing import Any, cast

import pyarrow as pa
import torch.distributed as distributed
from torch.utils.data import IterableDataset, get_worker_info

from lit_deltalake.datasets.base import BaseDeltaDataset
from lit_deltalake.datasets.conversion import RowType
from lit_deltalake.readers.base import DeltaReader
from lit_deltalake.readers.types import ColumnSpec, DeltaScan, Record, SampleT, Transform
from lit_deltalake.utils.errors import InvalidDatasetConfigurationError


def _distributed_rank_world_size() -> tuple[int, int]:
    if distributed.is_available() and distributed.is_initialized():
        return distributed.get_rank(), distributed.get_world_size()
    return 0, 1


class DeltaIterableDataset(BaseDeltaDataset[SampleT], IterableDataset[SampleT]):
    """Stream transformed rows from a Delta table through a reader implementation."""

    def __init__(
        self,
        table_uri: str,
        reader: DeltaReader,
        scan: DeltaScan | None = None,
        column_specs: tuple[ColumnSpec, ...] | None = None,
        row_transform: Transform | None = None,
        row_type: RowType | None = None,
        transform: Transform | None = None,
        shuffle_buffer_size: int = 0,
        shuffle_seed: int | None = None,
    ) -> None:
        """Create a streaming dataset for a Delta table.

        Args:
            table_uri: URI of the Delta table.
            reader: Reader used to scan the table.
            scan: Optional configuration for the table snapshot.
            column_specs: Optional mappings from source columns to sample fields.
            row_transform: Optional transform applied to each selected row.
            row_type: Optional dataclass type used to construct samples.
            transform: Optional transform applied to each selected row.
            shuffle_buffer_size: Maximum number of rows held for streaming shuffle.
            shuffle_seed: Optional seed for streaming shuffle.

        Raises:
            InvalidDatasetConfigurationError: If dataset configuration is invalid.
        """
        self.scan = scan or DeltaScan(table_uri)
        if scan is not None and scan.table_uri != table_uri:
            raise InvalidDatasetConfigurationError("scan.table_uri must match table_uri.")
        super().__init__(reader, self.scan, column_specs, row_transform, row_type, transform)
        self.shuffle_buffer_size = shuffle_buffer_size
        self.shuffle_seed = shuffle_seed
        self._effective_shuffle_seed: int | None = (
            shuffle_seed
            if shuffle_seed is not None
            else (random.SystemRandom().randrange(2**63) if shuffle_buffer_size > 0 else None)
        )
        self._epoch = 0
        self._resolved_version: int | None = self.scan.version
        self._row_positions: dict[int, int] = {}
        self._worker_count: int | None = None
        rank, world_size = _distributed_rank_world_size()
        self._distributed_rank: int | None = rank if world_size > 1 else None
        self._distributed_world_size: int | None = world_size if world_size > 1 else None
        self._expected_topology: dict[str, int] | None = None
        self._checkpoint_tracking_enabled = False
        self._validate_configuration()

    def _validate_configuration(self) -> None:
        """Validate streaming-specific configuration."""
        if self.shuffle_buffer_size < 0:
            raise InvalidDatasetConfigurationError("shuffle_buffer_size must not be negative.")

    def __iter__(self) -> Iterator[SampleT]:
        """Yield rows assigned to the current rank and worker."""
        worker_info = get_worker_info()
        if worker_info is not None and not self._checkpoint_tracking_enabled:
            raise InvalidDatasetConfigurationError(
                "DeltaIterableDataset checkpointing with DataLoader workers requires DeltaDataLoader."
            )
        if worker_info is not None and not self.reader.capabilities.supports_worker_processes:
            raise InvalidDatasetConfigurationError(
                f"{type(self.reader).__name__} cannot run in DataLoader worker processes; use num_workers=0."
            )

        worker_id = worker_info.id if worker_info else 0
        worker_count = worker_info.num_workers if worker_info else 1
        rank, world_size = self._effective_rank_world_size()
        topology = {"rank": rank, "world_size": world_size, "worker_count": worker_count}
        self._validate_topology(topology)

        self._resolve_version_if_needed()
        shard_id = rank * worker_count + worker_id
        shard_count = world_size * worker_count
        stream_limit = self._per_stream_limit(world_size, shard_count)
        resume_at = self._row_positions.get(shard_id, 0)

        if self.shuffle_buffer_size:
            if type(self).transform_shard is DeltaIterableDataset.transform_shard:
                emitted = 0
                for record in self._shuffle(self._iter_records(shard_id, shard_count), shard_id):
                    if emitted < resume_at:
                        emitted += 1
                        continue
                    if stream_limit is not None and emitted >= stream_limit:
                        break
                    sample = self.transform_record(record)
                    emitted += 1
                    self._record_shard_progress(shard_id, emitted)
                    yield sample
            else:
                emitted = 0
                for row in self._shuffle(self._iter_rows(shard_id, shard_count), shard_id):
                    if emitted < resume_at:
                        emitted += 1
                        continue
                    if stream_limit is not None and emitted >= stream_limit:
                        break
                    emitted += 1
                    self._record_shard_progress(shard_id, emitted)
                    yield row
        else:
            emitted = resume_at
            for row in self._iter_rows(shard_id, shard_count, skip=resume_at):
                if stream_limit is not None and emitted >= stream_limit:
                    break
                emitted += 1
                self._record_shard_progress(shard_id, emitted)
                yield row

        self._row_positions.pop(shard_id, None)
        self._expected_topology = None

    def __len__(self) -> int:
        """Return the exact number of rows in the configured scan.

        Raises:
            TypeError: If the reader cannot provide an exact length.
        """
        exact_length = self.reader.length(self._effective_scan())
        if exact_length is None:
            raise TypeError(f"{type(self.reader).__name__} does not provide an exact dataset length.")
        return exact_length

    def set_epoch(self, epoch: int) -> None:
        """Set epoch used to derive the seeded streaming shuffle order.

        Args:
            epoch: Non-negative epoch number.

        Raises:
            ValueError: If epoch is negative.
        """
        if epoch < 0:
            raise ValueError("epoch must be non-negative.")
        self._epoch = epoch
        self._reset_progress()

    def configure_workers(self, worker_count: int = 1) -> None:
        """Record the DataLoader worker count used by checkpoint tracking."""
        if not isinstance(worker_count, int) or worker_count < 0:
            raise TypeError("worker_count must be a non-negative integer.")
        self._worker_count = worker_count if worker_count else 1
        self._checkpoint_tracking_enabled = True

    def configure_distributed(self, rank: int, world_size: int) -> None:
        """Record parent process rank and world_size for spawned DataLoader workers."""
        self._distributed_rank = rank
        self._distributed_world_size = world_size

    def _effective_rank_world_size(self) -> tuple[int, int]:
        if distributed.is_available() and distributed.is_initialized():
            return distributed.get_rank(), distributed.get_world_size()
        if self._distributed_rank is not None and self._distributed_world_size is not None:
            return self._distributed_rank, self._distributed_world_size
        return 0, 1

    def _current_topology(self) -> dict[str, int]:
        rank, world_size = self._effective_rank_world_size()
        worker_info = get_worker_info()
        worker_count = worker_info.num_workers if worker_info is not None else (self._worker_count or 1)
        return {"rank": rank, "world_size": world_size, "worker_count": worker_count}

    def _validate_topology(self, topology: dict[str, int]) -> None:
        if self._expected_topology is not None and topology != self._expected_topology:
            raise ValueError(
                "Checkpoint topology does not match current DataLoader topology: "
                f"expected {self._expected_topology}, got {topology}."
            )

    def _effective_scan(self) -> DeltaScan:
        if self.scan.version is None and self._resolved_version is not None:
            return DeltaScan(
                table_uri=self.scan.table_uri,
                columns=self.scan.columns,
                filters=self.scan.filters,
                version=self._resolved_version,
                storage_options=self.scan.storage_options,
                batch_size=self.scan.batch_size,
            )
        return self.scan

    def _resolve_version_if_needed(self) -> int | None:
        if self._resolved_version is None:
            self._resolved_version = self.reader.resolve_version(self.scan)
        return self._resolved_version

    def _set_resolved_version(self, version: int | None) -> None:
        self._resolved_version = version

    def _record_shard_progress(self, shard_id: int, position: int) -> None:
        self._row_positions[shard_id] = position

    def _reset_progress(self) -> None:
        self._row_positions.clear()
        self._expected_topology = None

    def state_dict(self) -> dict[str, Any]:
        """Return serializable streaming dataset state."""
        state = super().state_dict()
        state["epoch"] = self._epoch
        state["shuffle_buffer_size"] = self.shuffle_buffer_size
        if self._row_positions:
            state["row_positions"] = dict(self._row_positions)
        if self.shuffle_buffer_size > 0 and self._effective_shuffle_seed is not None:
            state["shuffle_seed"] = self._effective_shuffle_seed
        if self._resolved_version is not None:
            state["version"] = self._resolved_version
        if self.reader.checkpoint_shard_order is not None:
            state["shard_order"] = self.reader.checkpoint_shard_order
        state["topology"] = self._current_topology()
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore serializable streaming dataset state."""
        if not isinstance(state_dict, dict):
            raise TypeError("dataset state must be a dictionary.")
        epoch = state_dict.get("epoch", 0)
        row_positions = state_dict.get("row_positions", {})
        shuffle_buffer_size = state_dict.get("shuffle_buffer_size")
        shuffle_seed = state_dict.get("shuffle_seed")
        version = state_dict.get("version")
        topology = state_dict.get("topology")
        if not isinstance(epoch, int) or epoch < 0:
            raise TypeError("epoch must be a non-negative integer.")
        if not isinstance(row_positions, dict):
            raise TypeError("row_positions must be a dictionary.")
        if any(
            not isinstance(shard_id, int) or not isinstance(position, int) or position < 0
            for shard_id, position in row_positions.items()
        ):
            raise TypeError("row_positions must map integer shard IDs to non-negative integer positions.")
        if any(row_positions.values()) and state_dict.get("shard_order") != self.reader.checkpoint_shard_order:
            raise ValueError("Checkpoint shard order does not match the current reader's shard order.")
        if shuffle_buffer_size is None:
            if any(row_positions.values()):
                raise ValueError("Checkpoint is missing shuffle_buffer_size for mid-epoch resume.")
        elif not isinstance(shuffle_buffer_size, int) or shuffle_buffer_size < 0:
            raise TypeError("shuffle_buffer_size must be a non-negative integer.")
        elif shuffle_buffer_size != self.shuffle_buffer_size:
            raise ValueError(
                f"Checkpoint shuffle_buffer_size={shuffle_buffer_size} does not match "
                f"configured shuffle_buffer_size={self.shuffle_buffer_size}."
            )
        if shuffle_seed is not None and not isinstance(shuffle_seed, int):
            raise TypeError("shuffle_seed must be an integer or None.")
        if version is not None:
            if not isinstance(version, int) or version < 0:
                raise TypeError("version must be a non-negative integer or None.")
            if self.scan.version is not None and version != self.scan.version:
                raise ValueError(
                    f"Checkpoint Delta table version={version} does not match configured scan version={self.scan.version}."
                )

        parsed_topology: dict[str, int] | None = None
        if topology is not None:
            if not isinstance(topology, dict) or set(topology) != {"rank", "world_size", "worker_count"}:
                raise TypeError("topology must contain rank, world_size, and worker_count.")
            if any(not isinstance(value, int) or value < 0 for value in topology.values()):
                raise TypeError("topology values must be non-negative integers.")
            if topology["world_size"] < 1 or topology["worker_count"] < 1:
                raise ValueError("topology world_size and worker_count must be positive.")
            if topology["rank"] >= topology["world_size"]:
                raise ValueError("topology rank must be less than world_size.")
            parsed_topology = cast(dict[str, int], topology)
            current = self._current_topology()
            if parsed_topology != current:
                raise ValueError(
                    "Checkpoint topology does not match current DataLoader topology: "
                    f"expected {parsed_topology}, got {current}."
                )

        if parsed_topology is not None:
            first_shard = parsed_topology["rank"] * parsed_topology["worker_count"]
            last_shard = first_shard + parsed_topology["worker_count"]
            if any(shard_id < first_shard or shard_id >= last_shard for shard_id in row_positions):
                raise ValueError("Checkpoint shard IDs do not belong to its topology rank.")

        super().load_state_dict(state_dict)
        self._epoch = epoch
        self._row_positions = dict(row_positions)
        if shuffle_seed is not None:
            self._effective_shuffle_seed = shuffle_seed
        if version is not None:
            self._resolved_version = version
        self._expected_topology = dict(parsed_topology) if parsed_topology is not None else None

    def _per_stream_limit(self, world_size: int, shard_count: int) -> int | None:
        if world_size == 1 or not self.reader.capabilities.exact_length:
            return None
        row_count = self.reader.length(self._effective_scan())
        if row_count is None:
            return None
        return row_count // shard_count

    def _iter_rows(self, shard_id: int, shard_count: int, *, skip: int = 0) -> Iterator[SampleT]:
        row_index = 0
        remaining_skip = skip
        for batch in self.reader.scan_shard(self._effective_scan(), shard_id, shard_count):
            if remaining_skip > 0 and type(self).transform_shard is DeltaIterableDataset.transform_shard:
                shard_rows = self._count_shard_rows(batch.num_rows, shard_id, shard_count, row_index)
                if shard_rows <= remaining_skip:
                    remaining_skip -= shard_rows
                    row_index += batch.num_rows
                    continue
            if type(self).transform_shard is DeltaIterableDataset.transform_shard:
                for record in self._select_shard_records(batch, shard_id, shard_count, row_index):
                    if remaining_skip > 0:
                        remaining_skip -= 1
                        continue
                    yield self.transform_record(record)
                row_index += batch.num_rows
                continue
            for sample in self.transform_shard(batch, shard_id, shard_count, row_index):
                if remaining_skip > 0:
                    remaining_skip -= 1
                    continue
                yield sample
            row_index += batch.num_rows

    def _iter_records(self, shard_id: int, shard_count: int) -> Iterator[Record]:
        row_index = 0
        for batch in self.reader.scan_shard(self._effective_scan(), shard_id, shard_count):
            yield from self._select_shard_records(batch, shard_id, shard_count, row_index)
            row_index += batch.num_rows

    def _count_shard_rows(self, num_rows: int, shard_id: int, shard_count: int, row_index: int) -> int:
        if self.reader.capabilities.supports_source_sharding:
            return num_rows
        first_row = (shard_id - row_index) % shard_count
        if first_row >= num_rows:
            return 0
        return (num_rows - 1 - first_row) // shard_count + 1

    def _select_shard_records(
        self,
        read_batch: pa.RecordBatch,
        shard_id: int,
        shard_count: int,
        row_index: int,
    ) -> list[Record]:
        if self.reader.capabilities.supports_source_sharding:
            return cast(list[Record], read_batch.to_pylist())
        first_row = (shard_id - row_index) % shard_count
        indices = list(range(first_row, read_batch.num_rows, shard_count))
        try:
            return cast(list[Record], read_batch.take(indices).to_pylist())
        except Exception as error:
            if type(error).__name__ != "ArrowNotImplementedError":
                raise
            return [cast(Record, read_batch.slice(index, 1).to_pylist()[0]) for index in indices]

    def transform_shard(
        self,
        read_batch: pa.RecordBatch,
        shard_id: int,
        shard_count: int,
        row_index: int,
    ) -> Iterator[SampleT]:
        """Convert one scanned Arrow read batch into samples for this shard.

        Readers with ``supports_source_sharding=True`` have already limited
        ``read_batch`` to this shard. Otherwise, this method applies row-level
        round-robin sharding using ``row_index``. Override it to customize
        read-batch-level conversion while retaining the reader's sharding
        contract.
        """
        for record in self._select_shard_records(read_batch, shard_id, shard_count, row_index):
            yield self.transform_record(record)

    def _shuffle[ItemT](self, rows: Iterator[ItemT], worker_id: int) -> Iterator[ItemT]:
        seed = (
            f"{self._effective_shuffle_seed}:{self._epoch}:{worker_id}"
            if self._effective_shuffle_seed is not None
            else None
        )
        random_source = random.Random(seed)  # noqa: S311  # nosec B311
        buffer: list[ItemT] = []
        for row in rows:
            if len(buffer) < self.shuffle_buffer_size:
                buffer.append(row)
                continue
            index = random_source.randrange(len(buffer))
            yield buffer[index]
            buffer[index] = row
        random_source.shuffle(buffer)
        yield from buffer
