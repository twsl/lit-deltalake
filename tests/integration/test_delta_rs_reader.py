from collections.abc import Iterator
from pathlib import Path
from typing import Any

from deltalake import DeltaTable, write_deltalake
import pyarrow as pa
import pyarrow.dataset as ds
import pytest
from torch.utils.data import DataLoader

from lit_deltalake.dataloaders import DeltaDataLoader
from lit_deltalake.datasets import DeltaIterableDataset
from lit_deltalake.readers import DeltaRsReader
from lit_deltalake.readers.types import DeltaScan, Filter

SAMPLE_TABLE = Path(__file__).parents[2] / "data" / "sample_events"


def equals_filter(column: object, value: object) -> object:
    return column == value


def test_delta_rs_reader_projects_filters_and_shards_workers() -> None:
    dataset = DeltaIterableDataset(
        str(SAMPLE_TABLE),
        DeltaRsReader(),
        DeltaScan(
            str(SAMPLE_TABLE),
            columns=("event_id", "current_balance", "deposit_amount"),
            filters=(Filter("is_test", equals_filter, False),),
            batch_size=2,
        ),
    )

    batches = list(DeltaDataLoader(dataset, batch_size=1, num_workers=2, multiprocessing_context="spawn"))
    identifiers = {batch["event_id"][0] for batch in batches}

    assert len(identifiers) == 95
    assert all(batch["current_balance"].item() >= 0 for batch in batches)
    assert sum(batch["deposit_amount"].item() > 0 for batch in batches) == 40


def test_delta_rs_reader_streams_record_batches() -> None:
    reader = DeltaRsReader()
    request = DeltaScan(str(SAMPLE_TABLE), columns=("event_id", "current_balance"), batch_size=32)

    batches: Iterator[pa.RecordBatch] = reader.scan(request)

    assert [batch.num_rows for batch in batches] == [32, 32, 32, 4]


def test_delta_rs_dataset_balances_rows_within_single_fragment(tmp_path: Path) -> None:
    table_path = tmp_path / "table"
    write_deltalake(str(table_path), pa.table({"id": list(range(7))}))
    scan = DeltaScan(str(table_path), columns=("id",), batch_size=3)
    dataset = DeltaIterableDataset(str(table_path), DeltaRsReader(), scan)

    shards = [list(dataset._iter_rows(shard_id, shard_count=2)) for shard_id in range(2)]

    assert [[row["id"] for row in shard] for shard in shards] == [[0, 2, 4, 6], [1, 3, 5]]


def test_delta_rs_shard_assignment_is_independent_of_fragment_enumeration(tmp_path: Path) -> None:
    table_path = tmp_path / "table"
    for identifier in range(4):
        write_deltalake(str(table_path), pa.table({"id": [identifier]}), mode="append")

    class ReversedFragments:
        def __init__(self, dataset: Any) -> None:
            self.dataset = dataset

        def get_fragments(self, **kwargs: Any) -> Iterator[Any]:
            return iter(reversed(list(self.dataset.get_fragments(**kwargs))))

    class ReversedTable:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.table = DeltaTable(*args, **kwargs)

        def to_pyarrow_dataset(self) -> ReversedFragments:
            return ReversedFragments(self.table.to_pyarrow_dataset())

    class ReversedReader(DeltaRsReader):
        @staticmethod
        def _load_dependencies() -> tuple[Any, Any]:
            return ReversedTable, ds

    scan = DeltaScan(str(table_path), columns=("id",))
    for shard_id in range(2):
        original = list(DeltaIterableDataset(str(table_path), DeltaRsReader(), scan)._iter_rows(shard_id, 2))
        reversed_order = list(DeltaIterableDataset(str(table_path), ReversedReader(), scan)._iter_rows(shard_id, 2))
        assert reversed_order == original


@pytest.mark.parametrize("shard_order", [None, "other_order"])
def test_delta_rs_checkpoint_rejects_incompatible_shard_order(shard_order: str | None) -> None:
    scan = DeltaScan(str(SAMPLE_TABLE), columns=("event_id",))
    dataset = DeltaIterableDataset(str(SAMPLE_TABLE), DeltaRsReader(), scan)
    next(iter(dataset))
    state = dataset.state_dict()
    assert state["shard_order"] == "fragment_path_row_round_robin_v1"
    if shard_order is None:
        state.pop("shard_order")
    else:
        state["shard_order"] = shard_order

    restored = DeltaIterableDataset(str(SAMPLE_TABLE), DeltaRsReader(), scan)
    with pytest.raises(ValueError, match="shard order"):
        restored.load_state_dict(state)


def test_delta_rs_reader_reports_filtered_scan_length() -> None:
    reader = DeltaRsReader()
    request = DeltaScan(str(SAMPLE_TABLE), filters=(Filter("is_test", equals_filter, False),))

    assert reader.length(DeltaScan(str(SAMPLE_TABLE))) == 100
    assert reader.length(request) == 95
