from pathlib import Path

from deltalake import write_deltalake
import pyarrow as pa
import torch.distributed as distributed

from lit_deltalake.dataloaders.dataloader import DeltaDataLoader
from lit_deltalake.datasets.iterable_dataset import DeltaIterableDataset
from lit_deltalake.readers.delta_rs import DeltaRsReader
from lit_deltalake.readers.types import DeltaScan


def test_delta_rs_loader_defaults_to_spawn(tmp_path: Path) -> None:
    table = str(tmp_path / "table")
    write_deltalake(table, pa.table({"value": list(range(12))}))
    dataset = DeltaIterableDataset(table, DeltaRsReader(), DeltaScan(table, columns=("value",)))

    loader = DeltaDataLoader(dataset, batch_size=1, num_workers=2)

    assert loader.multiprocessing_context.get_start_method() == "spawn"
    assert sorted(batch["value"].item() for batch in loader) == list(range(12))


def test_delta_streams_have_equal_lengths(tmp_path: Path, monkeypatch) -> None:
    table = str(tmp_path / "table")
    write_deltalake(table, pa.table({"value": [1, 2, 3]}))
    write_deltalake(table, pa.table({"value": [4, 5]}), mode="append")
    scan = DeltaScan(table, columns=("value",))
    counts = []

    monkeypatch.setattr(distributed, "is_available", lambda: True)
    monkeypatch.setattr(distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(distributed, "get_world_size", lambda: 2)
    for rank in range(2):
        monkeypatch.setattr(distributed, "get_rank", lambda current=rank: current)
        counts.append(len(list(DeltaIterableDataset(table, DeltaRsReader(), scan))))

    assert counts == [2, 2]


def test_resume_does_not_transform_skipped_rows(tmp_path: Path) -> None:
    table = str(tmp_path / "table")
    write_deltalake(table, pa.table({"value": [10, 20, 30, 40]}))
    scan = DeltaScan(table, columns=("value",))
    seen: list[int] = []

    def transform(row: dict[str, int]) -> dict[str, int]:
        seen.append(row["value"])
        return row

    dataset = DeltaIterableDataset(table, DeltaRsReader(), scan, transform=transform)  # ty: ignore[invalid-argument-type]
    iterator = iter(dataset)
    next(iterator)
    next(iterator)
    state = dataset.state_dict()

    seen.clear()
    resumed = DeltaIterableDataset(table, DeltaRsReader(), scan, transform=transform)  # ty: ignore[invalid-argument-type]
    resumed.load_state_dict(state)

    assert list(resumed) == [{"value": 30}, {"value": 40}]
    assert seen == [30, 40]
