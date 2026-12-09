from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
from torch.distributed.checkpoint.stateful import Stateful

from lit_deltalake.readers.types import DeltaScan


@dataclass(frozen=True, slots=True)
class ReaderCapabilities:
    """Operations supported by a Delta reader implementation.

    ``supports_source_sharding`` is false when ``scan_shard`` cannot restrict
    the source query to assigned data, as with readers that collect a full
    Spark or Sail query. In that case, the dataset applies row-level sharding
    after scanning each batch.
    """

    supports_worker_processes: bool = True
    supports_keyed_lookup: bool = False
    exact_length: bool = False
    supports_source_sharding: bool = False
    requires_spawn_workers: bool = False


class DeltaReader(ABC, Stateful):
    """Read a Delta table scan as Arrow record batches."""

    capabilities = ReaderCapabilities()
    checkpoint_shard_order: str | None = None

    def __init__(self) -> None:
        """Initialize serializable reader-owned state."""
        super().__init__()
        self._state: dict[str, Any] = {}

    def state_dict(self) -> dict[str, Any]:
        """Return a shallow copy of serializable reader-owned state."""
        return dict(getattr(self, "_state", {}))

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore serializable reader-owned state without mutating runtime sessions."""
        if not isinstance(state_dict, dict):
            raise TypeError("reader state must be a dictionary.")
        self._state = dict(state_dict)

    @abstractmethod
    def scan(self, request: DeltaScan) -> Iterator[pa.RecordBatch]:
        """Yield Arrow record batches for a configured Delta table scan."""

    def scan_shard(self, request: DeltaScan, shard_id: int, shard_count: int) -> Iterator[pa.RecordBatch]:
        """Yield record batches assigned to one distributed shard.

        Readers without source-level sharding fall back to a full scan; callers
        must apply row-level sharding to that result.
        """
        del shard_id, shard_count
        yield from self.scan(request)

    def length(self, request: DeltaScan) -> int | None:
        """Return exact scan cardinality when it is cheap and reliable."""
        del request
        return None

    def resolve_version(self, request: DeltaScan) -> int | None:
        """Return the concrete Delta table version for a scan when available."""
        return request.version
