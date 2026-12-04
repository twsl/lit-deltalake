from collections.abc import Iterator
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, cast

from lightning.fabric.utilities.types import _Stateful
import pytest
import torch
from torch.utils.data import DataLoader, Dataset, IterableDataset

from lit_deltalake.dataloaders import DeltaDataLoader, create_pytorch_dataloader
import lit_deltalake.dataloaders.pytorch as pytorch_module
from lit_deltalake.datasets import DeltaIterableDataset, DeltaKeyDataset
import lit_deltalake.datasets.iterable_dataset as dataset_module
from lit_deltalake.readers import DeltaReader, ReaderCapabilities
from lit_deltalake.readers.types import ColumnSpec, DeltaScan, Filter
from lit_deltalake.utils.errors import InvalidDatasetConfigurationError


class FakeRecordBatch:
    def __init__(self, rows: list[dict[str, object]]) -> None:
        self.rows = rows
        self.converted_rows: list[dict[str, object]] | None = None
        self.taken_batches: list[FakeRecordBatch] = []

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    def take(self, indices: list[int]) -> "FakeRecordBatch":
        batch = FakeRecordBatch([self.rows[index] for index in indices])
        self.taken_batches.append(batch)
        return batch

    def to_pylist(self) -> list[dict[str, object]]:
        self.converted_rows = self.rows
        return self.rows


def apply_filter_to_value(filter_function: object, value: object, filter_value: object) -> bool:
    try:
        return bool(cast(Any, filter_function)(value, filter_value))
    except AttributeError:
        assert isinstance(filter_value, tuple)
        return value in filter_value


class FakeReader(DeltaReader):
    def __init__(self, rows: list[dict[str, object]], length: int | None = None) -> None:
        self.rows = rows
        self.exact_length = length
        self.cursor = 0

    def state_dict(self) -> dict[str, object]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state_dict: dict[str, object]) -> None:
        cursor = state_dict.get("cursor", 0)
        if not isinstance(cursor, int):
            raise TypeError("cursor must be an integer.")
        self.cursor = cursor

    def scan(self, request: DeltaScan) -> Iterator[FakeRecordBatch]:
        del request
        yield FakeRecordBatch(self.rows)

    def length(self, request: DeltaScan) -> int | None:
        del request
        return self.exact_length


class KeyedFakeReader(FakeReader):
    capabilities = ReaderCapabilities(supports_keyed_lookup=True)

    def __init__(self, rows: list[dict[str, object]]) -> None:
        super().__init__(rows)
        self.scan_count = 0

    def scan(self, request: DeltaScan) -> Iterator[FakeRecordBatch]:
        self.scan_count += 1
        rows = self.rows
        for filter_clause in request.filters:
            rows = [
                row
                for row in rows
                if apply_filter_to_value(filter_clause.function, row[filter_clause.column], filter_clause.value)
            ]
        yield FakeRecordBatch(rows)


class SingleProcessFakeReader(FakeReader):
    capabilities = ReaderCapabilities(supports_worker_processes=False)


class StatefulTransform:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, sample: object) -> object:
        self.calls += 1
        return sample

    def state_dict(self) -> dict[str, int]:
        return {"calls": self.calls}

    def load_state_dict(self, state_dict: dict[str, int]) -> None:
        self.calls = state_dict["calls"]


class TrackingFakeReader(FakeReader):
    def __init__(self, rows: list[dict[str, object]]) -> None:
        super().__init__(rows)
        self.batch = FakeRecordBatch(rows)

    def scan(self, request: DeltaScan) -> Iterator[FakeRecordBatch]:
        del request
        yield self.batch


class BatchedFakeReader(FakeReader):
    def __init__(self, rows: list[dict[str, object]], batch_sizes: list[int]) -> None:
        super().__init__(rows, length=len(rows))
        self.batch_sizes = batch_sizes

    def scan(self, request: DeltaScan) -> Iterator[FakeRecordBatch]:
        del request
        offset = 0
        for batch_size in self.batch_sizes:
            yield FakeRecordBatch(self.rows[offset : offset + batch_size])
            offset += batch_size


@dataclass
class TrainingRow:
    feature: float
    label: int


def test_create_pytorch_dataloader_composes_scan_dataset_and_loader() -> None:
    reader = FakeReader([{"feature": 2, "label": 1}], length=1)
    label_filter = Filter("label", lambda column, value: column == value, 1)
    loader = create_pytorch_dataloader(
        "memory://table",
        columns=("feature", "label"),
        column_specs=(ColumnSpec("feature", transform=lambda value: cast(int, value) * 3), ColumnSpec("label")),
        filters=(label_filter,),
        version=3,
        scan_batch_size=1024,
        shuffle_buffer_size=2,
        shuffle_seed=7,
        batch_size=1,
        reader=reader,
    )

    dataset = loader.dataset

    assert isinstance(dataset, DeltaIterableDataset)
    assert dataset.reader is reader
    assert dataset.scan == DeltaScan(
        "memory://table",
        columns=("feature", "label"),
        filters=(label_filter,),
        version=3,
        batch_size=1024,
    )
    assert dataset.shuffle_buffer_size == 2
    assert dataset.shuffle_seed == 7
    assert next(iter(loader)) == {"feature": 6, "label": 1}


def test_create_pytorch_dataloader_rejects_unsupported_worker_processes() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="worker processes"):
        create_pytorch_dataloader(
            "memory://table",
            columns=("feature",),
            reader=SingleProcessFakeReader([]),
            num_workers=1,
        )


def test_create_pytorch_dataloader_derives_columns_and_batches_dataclass() -> None:
    loader = create_pytorch_dataloader(
        "memory://table",
        row_type=TrainingRow,
        batch_size=2,
        reader=FakeReader([{"feature": 1.5, "label": 1}, {"feature": 2.5, "label": 0}]),
    )

    batch = next(iter(loader))

    assert isinstance(loader.dataset, DeltaIterableDataset)
    assert loader.dataset.scan.columns == ("feature", "label")
    assert isinstance(batch, TrainingRow)
    assert torch.equal(batch.feature, torch.tensor([1.5, 2.5]))
    assert torch.equal(batch.label, torch.tensor([1, 0]))


def test_create_pytorch_dataloader_rejects_columns_and_row_type() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="not both"):
        create_pytorch_dataloader(
            "memory://table",
            columns=("feature", "label"),
            row_type=TrainingRow,
        )


def test_create_pytorch_dataloader_creates_selected_spark_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    session = object()

    class FakeSparkReader(FakeReader):
        def __init__(self, received_session: object) -> None:
            super().__init__([])
            self.session = received_session

    monkeypatch.setattr(
        pytorch_module,
        "import_module",
        lambda name: SimpleNamespace(SparkDeltaReader=FakeSparkReader) if name.endswith(".spark") else None,
    )

    loader = create_pytorch_dataloader("memory://table", columns=("feature",), backend="spark", spark_session=session)

    assert isinstance(loader.dataset, DeltaIterableDataset)
    assert isinstance(loader.dataset.reader, FakeSparkReader)
    assert loader.dataset.reader.session is session


def test_create_pytorch_dataloader_rejects_reader_backend_conflict() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="reader or backend"):
        create_pytorch_dataloader("memory://table", columns=("feature",), reader=FakeReader([]), backend="spark")


def test_iterable_dataset_rejects_dataclass_field_mismatch() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="match row_type"):
        DeltaIterableDataset(
            "memory://table",
            reader=FakeReader([]),
            scan=DeltaScan("memory://table", columns=("feature", "label")),
            column_specs=(ColumnSpec("feature", name="renamed"), ColumnSpec("label")),
            row_type=TrainingRow,
        )


def test_tensordict_batch_format_stacks_dataclass_fields() -> None:
    pytest.importorskip("tensordict")
    loader = create_pytorch_dataloader(
        "memory://table",
        row_type=TrainingRow,
        batch_format="tensordict",
        batch_size=2,
        reader=FakeReader([{"feature": 1.5, "label": 1}, {"feature": 2.5, "label": 0}]),
    )

    batch = next(iter(loader))

    assert batch.batch_size == torch.Size([2])
    assert torch.equal(batch["feature"], torch.tensor([1.5, 2.5]))
    assert torch.equal(batch["label"], torch.tensor([1, 0]))


def test_iterable_dataset_transforms_and_batches_selected_columns() -> None:
    dataset = DeltaIterableDataset(
        "memory://table",
        reader=FakeReader([{"feature": 2, "label": 1, "ignored": "row"}], length=1),
        scan=DeltaScan("memory://table", columns=("feature", "label")),
        column_specs=(
            ColumnSpec("feature", name="x", transform=lambda value: cast(int, value) * 3),
            ColumnSpec("label"),
        ),
    )

    batch = next(iter(DataLoader(dataset, batch_size=1)))

    assert batch == {"x": 6, "label": 1}
    assert len(dataset) == 1


def test_iterable_dataset_rejects_unselected_column_spec() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="must be selected"):
        DeltaIterableDataset(
            "memory://table",
            reader=FakeReader([]),
            scan=DeltaScan("memory://table", columns=("feature",)),
            column_specs=(ColumnSpec("label"),),
        )


def test_iterable_dataset_rejects_unknown_length() -> None:
    dataset = DeltaIterableDataset("memory://table", FakeReader([]), DeltaScan("memory://table", columns=("feature",)))

    with pytest.raises(TypeError, match="exact dataset length"):
        len(dataset)


def test_iterable_dataset_seeded_buffer_shuffle_is_reproducible() -> None:
    scan = DeltaScan("memory://table", columns=("id",))
    rows: list[dict[str, object]] = [{"id": index} for index in range(10)]
    first = DeltaIterableDataset("memory://table", FakeReader(rows), scan, shuffle_buffer_size=3, shuffle_seed=7)
    second = DeltaIterableDataset("memory://table", FakeReader(rows), scan, shuffle_buffer_size=3, shuffle_seed=7)

    assert list(first) == list(second)


def test_datasets_implement_lightning_stateful_protocol() -> None:
    iterable = DeltaIterableDataset("memory://table", FakeReader([]))
    keyed = DeltaKeyDataset(
        reader=KeyedFakeReader([]),
        scan=DeltaScan("memory://table", columns=("id",), version=3),
        id_column="id",
        keys=(1,),
    )

    from lit_deltalake.readers import DeltaRsReader
    from lit_deltalake.readers.sail import SailDeltaReader
    from lit_deltalake.readers.spark import SparkDeltaReader

    assert isinstance(iterable, _Stateful)
    assert isinstance(keyed, _Stateful)
    assert isinstance(DeltaScan("memory://table"), _Stateful)
    assert isinstance(DeltaRsReader(), _Stateful)
    assert issubclass(SparkDeltaReader, _Stateful)
    assert issubclass(SailDeltaReader, _Stateful)
    assert isinstance(iterable, IterableDataset)
    assert isinstance(iterable, Dataset)
    assert isinstance(keyed, Dataset)


def test_iterable_dataset_checkpoint_restores_epoch() -> None:
    dataset = DeltaIterableDataset("memory://table", FakeReader([]), shuffle_seed=7)
    dataset.set_epoch(4)

    restored = DeltaIterableDataset("memory://table", FakeReader([]), shuffle_seed=7)
    restored.load_state_dict(dataset.state_dict())

    restored_state = restored.state_dict()
    assert restored_state["epoch"] == 4
    assert restored_state["reader"] == {"cursor": 0}
    assert "scan" not in restored_state


def test_delta_rs_reader_state_round_trip() -> None:
    from lit_deltalake.readers import DeltaRsReader

    source = DeltaRsReader()
    source._state["cursor"] = 11

    restored = DeltaRsReader()
    restored.load_state_dict(source.state_dict())

    assert restored.state_dict() == {"cursor": 11}


def test_base_dataset_checkpoint_restores_reader_state() -> None:
    source_reader = FakeReader([], length=0)
    source_reader.cursor = 9
    dataset = DeltaIterableDataset("memory://table", source_reader)

    restored_reader = FakeReader([], length=0)
    restored = DeltaIterableDataset("memory://table", restored_reader)
    restored.load_state_dict(dataset.state_dict())

    assert restored_reader.cursor == 9


def test_base_dataset_checkpoint_restores_stateful_transform() -> None:
    scan = DeltaScan("memory://table", columns=("id",))
    rows: list[dict[str, object]] = [{"id": index} for index in range(3)]
    transform = StatefulTransform()
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), scan, transform=transform)
    iterator = iter(dataset)
    next(iterator)

    restored_transform = StatefulTransform()
    restored = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        scan,
        transform=restored_transform,
    )
    restored.load_state_dict(dataset.state_dict())

    assert restored_transform.state_dict() == transform.state_dict() == {"calls": 1}


def test_base_dataset_checkpoint_rejects_changed_transform_pipeline() -> None:
    scan = DeltaScan("memory://table", columns=("id",))
    dataset = DeltaIterableDataset("memory://table", FakeReader([]), scan, transform=StatefulTransform())
    restored = DeltaIterableDataset("memory://table", FakeReader([]), scan, transform=lambda sample: sample)

    with pytest.raises(ValueError, match="transform pipeline"):
        restored.load_state_dict(dataset.state_dict())


def test_iterable_dataset_checkpoint_restores_shard_position() -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(6)]
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), DeltaScan("memory://table", columns=("id",)))

    iterator = iter(dataset)
    assert next(iterator) == {"id": 0}
    restored = DeltaIterableDataset("memory://table", FakeReader(rows), DeltaScan("memory://table", columns=("id",)))
    restored.load_state_dict(dataset.state_dict())

    assert list(restored) == [{"id": index} for index in range(1, 6)]


@pytest.mark.parametrize("mode", ["filter", "expand"])
def test_iterable_dataset_checkpoint_restores_custom_shard_output_position(mode: str) -> None:
    class CustomShardDataset(DeltaIterableDataset[dict[str, object]]):
        def transform_shard(
            self, read_batch: Any, shard_id: int, shard_count: int, row_index: int
        ) -> Iterator[dict[str, object]]:
            for record in super().transform_shard(read_batch, shard_id, shard_count, row_index):
                if mode == "filter":
                    if cast(int, record["id"]) % 2 == 0:
                        yield record
                else:
                    yield record
                    yield record

    rows: list[dict[str, object]] = [{"id": index} for index in range(6)]
    scan = DeltaScan("memory://table", columns=("id",))
    dataset = CustomShardDataset("memory://table", BatchedFakeReader(rows, [2, 2, 2]), scan)
    iterator = iter(dataset)
    consumed = [next(iterator), next(iterator)]

    restored = CustomShardDataset("memory://table", BatchedFakeReader(rows, [2, 2, 2]), scan)
    restored.load_state_dict(dataset.state_dict())

    expected = (
        [row for row in rows if cast(int, row["id"]) % 2 == 0]
        if mode == "filter"
        else [row for row in rows for _ in range(2)]
    )
    assert consumed + list(restored) == expected


def test_iterable_dataset_checkpoint_restores_shuffle_progress() -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(8)]
    scan = DeltaScan("memory://table", columns=("id",))
    dataset = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        scan,
        shuffle_buffer_size=3,
        shuffle_seed=7,
    )
    iterator = iter(dataset)
    first = next(iterator)

    restored = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        scan,
        shuffle_buffer_size=3,
        shuffle_seed=7,
    )
    restored.load_state_dict(dataset.state_dict())

    remaining = list(restored)
    assert len(remaining) == 7
    assert first not in remaining


@pytest.mark.parametrize(("saved_size", "restored_size"), [(0, 3), (3, 0), (3, 4)])
def test_iterable_dataset_checkpoint_rejects_changed_shuffle_buffer(saved_size: int, restored_size: int) -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(8)]
    scan = DeltaScan("memory://table", columns=("id",))
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), scan, shuffle_buffer_size=saved_size)
    next(iter(dataset))

    restored = DeltaIterableDataset("memory://table", FakeReader(rows), scan, shuffle_buffer_size=restored_size)
    with pytest.raises(ValueError, match="shuffle_buffer_size"):
        restored.load_state_dict(dataset.state_dict())


@pytest.mark.parametrize("missing_field", ["scan_identity", "shuffle_buffer_size"])
def test_iterable_dataset_rejects_legacy_mid_epoch_checkpoint(missing_field: str) -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(4)]
    scan = DeltaScan("memory://table", columns=("id",))
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), scan)
    next(iter(dataset))
    state = dataset.state_dict()
    state.pop(missing_field)

    restored = DeltaIterableDataset("memory://table", FakeReader(rows), scan)
    with pytest.raises(ValueError, match="missing"):
        restored.load_state_dict(state)


@pytest.mark.parametrize("changed_field", ["table_uri", "columns", "filters", "batch_size"])
def test_iterable_dataset_checkpoint_rejects_changed_scan(changed_field: str) -> None:
    def equals(column: object, value: object) -> bool:
        return column == value

    scan = DeltaScan(
        "memory://user:secret@table",
        columns=("id",),
        filters=(Filter("id", equals, 1),),
        batch_size=2,
    )
    dataset = DeltaIterableDataset(scan.table_uri, FakeReader([{"id": 1}, {"id": 2}]), scan)
    next(iter(dataset))
    state = dataset.state_dict()
    assert "secret" not in repr(state)

    changes: dict[str, object] = {
        "table_uri": "memory://other",
        "columns": ("id", "other"),
        "filters": (Filter("id", equals, 2),),
        "batch_size": 4,
    }
    changed_scan = replace(scan, **{changed_field: changes[changed_field]})
    restored = DeltaIterableDataset(changed_scan.table_uri, FakeReader([]), changed_scan)

    with pytest.raises(ValueError, match="scan"):
        restored.load_state_dict(state)


def test_iterable_dataset_checkpoint_rejects_changed_topology() -> None:
    dataset = DeltaIterableDataset("memory://table", FakeReader([{"id": 0}], length=1))
    assert next(iter(dataset)) == {"id": 0}

    restored = DeltaIterableDataset("memory://table", FakeReader([{"id": 0}], length=1))
    state = dataset.state_dict()
    state["topology"] = {"rank": 1, "world_size": 2, "worker_count": 1}

    with pytest.raises(ValueError, match="topology"):
        restored.load_state_dict(state)


def test_delta_scan_checkpoint_restores_configuration() -> None:
    scan = DeltaScan(
        "memory://table",
        columns=("id", "feature"),
        version=7,
        storage_options={"account": "test"},
        batch_size=128,
    )
    restored = DeltaScan("memory://table")

    restored.load_state_dict(scan.state_dict())

    assert restored == scan


def test_delta_scan_checkpoint_rejects_non_mapping_state() -> None:
    with pytest.raises(TypeError, match="scan state"):
        DeltaScan("memory://table").load_state_dict(cast(Any, []))


def test_iterable_dataset_resets_progress_after_full_epoch() -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(4)]
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), DeltaScan("memory://table", columns=("id",)))

    assert list(dataset) == rows
    assert list(dataset) == rows


def test_iterable_dataset_shuffle_checkpoint_skips_transform_for_consumed_rows() -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(8)]
    transformed_ids: list[int] = []

    def track_transform(sample: object) -> object:
        record = cast(dict[str, object], sample)
        transformed_ids.append(cast(int, record["id"]))
        return record

    scan = DeltaScan("memory://table", columns=("id",))
    dataset = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        scan,
        shuffle_buffer_size=3,
        shuffle_seed=7,
        transform=track_transform,
    )
    iterator = iter(dataset)
    first_three = [next(iterator) for _ in range(3)]

    restored = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        scan,
        shuffle_buffer_size=3,
        shuffle_seed=7,
        transform=track_transform,
    )
    restored.load_state_dict(dataset.state_dict())

    remaining = list(restored)
    assert len(remaining) == 5
    assert len(transformed_ids) == 8
    assert {item["id"] for item in first_three + remaining} == set(range(8))


def test_keyed_dataset_checkpoint_restores_position() -> None:
    reader = KeyedFakeReader([{"id": 1, "feature": "first"}])
    dataset = DeltaKeyDataset(
        reader=reader,
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )
    assert dataset[0] == {"id": 1, "feature": "first"}

    restored_reader = KeyedFakeReader([{"id": 1, "feature": "first"}])
    restored = DeltaKeyDataset(
        reader=restored_reader,
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )
    restored.load_state_dict(dataset.state_dict())

    assert restored[0] == {"id": 1, "feature": "first"}
    assert restored_reader.scan_count == 1
    state = dataset.state_dict()
    assert state["reader"] == {"cursor": 0}
    assert state["position"] == 1
    assert state["scan_identity"] == restored.state_dict()["scan_identity"]
    assert state["key_identity"] == restored.state_dict()["key_identity"]


@pytest.mark.parametrize("changed_field", ["keys", "version", "id_column"])
def test_keyed_dataset_checkpoint_rejects_changed_identity(changed_field: str) -> None:
    scan = DeltaScan("memory://table", columns=("id",), version=3)
    dataset = DeltaKeyDataset(reader=KeyedFakeReader([]), scan=scan, id_column="id", keys=(1, 2))
    restored_scan = replace(scan, version=4) if changed_field == "version" else scan
    restored = DeltaKeyDataset(
        reader=KeyedFakeReader([]),
        scan=restored_scan,
        id_column="other" if changed_field == "id_column" else "id",
        keys=(2, 1) if changed_field == "keys" else (1, 2),
    )

    with pytest.raises(ValueError, match="key"):
        restored.load_state_dict(dataset.state_dict())


def test_keyed_dataset_checkpoint_resumes_at_next_position() -> None:
    dataset = DeltaKeyDataset(
        reader=KeyedFakeReader(
            [
                {"id": 1, "feature": "first"},
                {"id": 2, "feature": "second"},
            ]
        ),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1, 2),
    )
    assert dataset[0] == {"id": 1, "feature": "first"}

    restored = DeltaKeyDataset(
        reader=KeyedFakeReader(
            [
                {"id": 1, "feature": "first"},
                {"id": 2, "feature": "second"},
            ]
        ),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1, 2),
    )
    restored.load_state_dict(dataset.state_dict())

    assert restored.state_dict()["position"] == 1
    assert restored[1] == {"id": 2, "feature": "second"}


def test_keyed_dataset_checkpoint_rejects_changed_topology(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = DeltaKeyDataset(
        reader=KeyedFakeReader([{"id": 1, "feature": "first"}]),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )
    dataset.configure_workers(worker_count=2)
    state = dataset.state_dict()
    state["topology"] = {"rank": 1, "world_size": 2, "worker_count": 2}

    monkeypatch.setattr(dataset_module.distributed, "is_available", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataset_module.distributed, "get_rank", lambda: 0)

    with pytest.raises(ValueError, match="topology"):
        dataset.load_state_dict(state)


def test_keyed_dataset_empty_state_contains_compact_identity() -> None:
    dataset = DeltaKeyDataset(
        reader=KeyedFakeReader([]),
        scan=DeltaScan("memory://table", columns=("id",), version=3),
        id_column="id",
        keys=(1,),
    )

    state = dataset.state_dict()
    assert state["reader"] == {"cursor": 0}
    assert state["position"] == 0
    assert len(state["scan_identity"]) == 64
    assert len(state["key_identity"]) == 64


def test_iterable_dataset_seeded_buffer_shuffle_changes_by_epoch() -> None:
    scan = DeltaScan("memory://table", columns=("id",))
    rows: list[dict[str, object]] = [{"id": index} for index in range(10)]
    dataset = DeltaIterableDataset("memory://table", FakeReader(rows), scan, shuffle_buffer_size=3, shuffle_seed=7)

    first_epoch = list(dataset)
    dataset.set_epoch(1)
    second_epoch = list(dataset)
    dataset.set_epoch(0)

    assert first_epoch != second_epoch
    assert list(dataset) == first_epoch


@pytest.mark.parametrize(
    ("shard_id", "expected_ids"),
    ((0, [0, 3, 6]), (1, [1, 4, 7]), (2, [2, 5])),
)
def test_iterable_dataset_converts_only_rows_assigned_to_shard(shard_id: int, expected_ids: list[int]) -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(8)]
    reader = TrackingFakeReader(rows)
    dataset = DeltaIterableDataset("memory://table", reader, DeltaScan("memory://table", columns=("id",)))

    output = list(dataset._iter_rows(shard_id, shard_count=3))

    assert output == [{"id": index} for index in expected_ids]
    assert reader.batch.converted_rows is None
    assert [batch.converted_rows for batch in reader.batch.taken_batches] == [[{"id": index} for index in expected_ids]]


def test_iterable_dataset_captures_rank_at_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dataset_module.distributed, "is_available", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "get_world_size", lambda: 3)
    monkeypatch.setattr(dataset_module.distributed, "get_rank", lambda: 2)

    dataset = DeltaIterableDataset("memory://table", FakeReader([{"id": 0}], length=1))

    assert dataset._current_topology() == {"rank": 2, "world_size": 3, "worker_count": 1}


def test_iterable_dataset_shards_disjoint_complete_rows_across_ranks_and_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(7)]
    dataset = DeltaIterableDataset(
        "memory://table",
        BatchedFakeReader(rows, batch_sizes=[2, 3, 2]),
        DeltaScan("memory://table", columns=("id",)),
    )
    dataset.configure_workers(2)
    monkeypatch.setattr(dataset_module.distributed, "is_available", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(dataset_module.distributed, "get_world_size", lambda: 2)

    shard_rows: dict[tuple[int, int], list[dict[str, object]]] = {}
    for rank in range(2):
        monkeypatch.setattr(dataset_module.distributed, "get_rank", lambda rank=rank: rank)
        for worker_id in range(2):
            monkeypatch.setattr(
                dataset_module,
                "get_worker_info",
                lambda worker_id=worker_id: SimpleNamespace(id=worker_id, num_workers=2),
            )
            shard_rows[(rank, worker_id)] = list(dataset)

    assert shard_rows == {
        (0, 0): [{"id": 0}, {"id": 4}],
        (0, 1): [{"id": 1}, {"id": 5}],
        (1, 0): [{"id": 2}, {"id": 6}],
        (1, 1): [{"id": 3}],
    }
    flattened = [cast(int, row["id"]) for rows_for_shard in shard_rows.values() for row in rows_for_shard]
    assert sorted(flattened) == list(range(7))
    assert len(flattened) == len(set(flattened))


def test_iterable_dataset_loads_complete_disjoint_rows_with_spawn_workers() -> None:
    rows: list[dict[str, object]] = [{"id": index} for index in range(11)]
    dataset = DeltaIterableDataset(
        "memory://table",
        FakeReader(rows),
        DeltaScan("memory://table", columns=("id",)),
    )
    loader = DeltaDataLoader(
        dataset,
        batch_size=1,
        num_workers=2,
        multiprocessing_context="spawn",
    )

    identifiers = [cast(int, batch["id"].item()) for batch in loader]

    assert sorted(identifiers) == list(range(11))
    assert len(identifiers) == len(set(identifiers))


def test_keyed_dataset_loads_all_batches_with_spawn_workers_and_sampler() -> None:
    dataset = DeltaKeyDataset(
        reader=KeyedFakeReader([{"id": index, "feature": str(index)} for index in range(7)]),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=tuple(range(7)),
    )
    loader = DeltaDataLoader(
        dataset,
        batch_size=2,
        num_workers=2,
        multiprocessing_context="spawn",
    )

    identifiers = [identifier for batch in loader for identifier in batch["id"].tolist()]

    assert identifiers == list(range(7))


def test_iterable_dataset_preserves_reader_worker_capability() -> None:
    assert FakeReader([]).capabilities == ReaderCapabilities()


def test_iterable_dataset_uses_default_scan_for_table_uri() -> None:
    dataset = DeltaIterableDataset("memory://table", FakeReader([{"feature": 2}]))

    assert dataset.scan == DeltaScan("memory://table")
    assert list(dataset) == [{"feature": 2}]


def test_keyed_dataset_returns_requested_batch_order() -> None:
    dataset = DeltaKeyDataset(
        reader=KeyedFakeReader([{"id": 2, "feature": "second"}, {"id": 1, "feature": "first"}]),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1, 2),
    )

    assert dataset.__getitems__([1, 0]) == [
        {"id": 2, "feature": "second"},
        {"id": 1, "feature": "first"},
    ]


def test_keyed_dataset_caches_repeated_single_key_lookups() -> None:
    reader = KeyedFakeReader([{"id": 1, "feature": "first"}])
    dataset = DeltaKeyDataset(
        reader=reader,
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )

    assert dataset[0] == {"id": 1, "feature": "first"}
    assert dataset[0] == {"id": 1, "feature": "first"}
    assert reader.scan_count == 1


def test_keyed_dataset_requires_pinned_version() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="explicit Delta table version"):
        DeltaKeyDataset(
            reader=KeyedFakeReader([]),
            scan=DeltaScan("memory://table", columns=("id",)),
            id_column="id",
            keys=(1,),
        )
