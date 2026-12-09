from typing import Any

import pytest

from lit_deltalake.dataloaders import DeltaDataLoader
from lit_deltalake.datasets import DeltaIterableDataset
from lit_deltalake.readers import DeltaReader, ReaderCapabilities
from lit_deltalake.readers.types import DeltaScan
from lit_deltalake.utils.errors import InvalidDatasetConfigurationError


class EmptyReader(DeltaReader):
    def scan(self, request: DeltaScan):
        del request
        return iter(())


class SingleProcessReader(EmptyReader):
    capabilities = ReaderCapabilities(supports_worker_processes=False)


def make_dataset(reader: DeltaReader | None = None) -> DeltaIterableDataset:
    return DeltaIterableDataset(
        "memory://table", reader or EmptyReader(), DeltaScan("memory://table", columns=("feature",))
    )


def test_dataloader_forwards_configuration() -> None:
    loader = DeltaDataLoader(
        make_dataset(),
        batch_size=4,
        num_workers=1,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=3,
        multiprocessing_context="spawn",
        drop_last=True,
        snapshot_every_n_steps=5,
    )

    assert loader.batch_size == 4
    assert loader.num_workers == 1
    assert loader.pin_memory is True
    assert loader.persistent_workers is True
    assert loader.prefetch_factor == 3
    assert loader.multiprocessing_context is not None
    assert loader.drop_last is True
    assert loader.snapshot_every_n_steps == 5


def test_dataloader_defaults_delta_rs_worker_context_to_spawn() -> None:
    from lit_deltalake.readers import DeltaRsReader

    loader = DeltaDataLoader(
        make_dataset(DeltaRsReader()),
        batch_size=2,
        num_workers=1,
    )

    assert loader.multiprocessing_context is not None
    assert loader.multiprocessing_context.get_start_method() == "spawn"


def test_dataloader_allows_dataloader_overrides() -> None:
    def collate_fn(batch: list[Any]) -> list[Any]:
        return batch

    def worker_init_fn(worker_id: int) -> None:
        del worker_id

    loader = DeltaDataLoader(
        make_dataset(),
        batch_size=2,
        shuffle=False,
        collate_fn=collate_fn,
        timeout=4,
        worker_init_fn=worker_init_fn,
        pin_memory_device="cpu",
        in_order=False,
    )

    assert loader.timeout == 4
    assert loader.worker_init_fn is worker_init_fn
    assert loader.collate_fn is collate_fn
    assert loader.pin_memory_device == "cpu"
    assert loader.in_order is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"batch_size": 0}, "batch_size"),
        ({"num_workers": -1}, "num_workers"),
        ({"persistent_workers": True}, "persistent_workers"),
        ({"prefetch_factor": 2}, "prefetch_factor"),
    ],
)
def test_dataloader_rejects_invalid_configuration(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match=message):
        DeltaDataLoader(make_dataset(), **kwargs)


class RangeReader(DeltaReader):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.count = count

    def scan(self, request: DeltaScan):
        del request
        import pyarrow as pa

        return iter([pa.RecordBatch.from_pylist([{"id": index} for index in range(self.count)])])


def test_dataloader_streaming_multi_worker_resumes_with_prefetch() -> None:
    def make_loader() -> DeltaDataLoader[Any]:
        dataset = DeltaIterableDataset(
            "memory://table",
            RangeReader(20),
            DeltaScan("memory://table", columns=("id",)),
        )
        return DeltaDataLoader(
            dataset,
            batch_size=2,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=lambda batch: batch,
        )

    loader = make_loader()
    iterator = iter(loader)
    seen_before = [next(iterator), next(iterator), next(iterator)]
    state = loader.state_dict()
    del iterator

    restored = make_loader()
    restored.load_state_dict(state)
    seen_after = list(restored)

    all_ids = [row["id"] for batch in seen_before + seen_after for row in batch]
    assert len(all_ids) == 20
    assert sorted(all_ids) == list(range(20))


def test_dataloader_streaming_multi_worker_shuffle_resumes_with_prefetch() -> None:
    def make_loader() -> DeltaDataLoader[Any]:
        dataset = DeltaIterableDataset(
            "memory://table",
            RangeReader(20),
            DeltaScan("memory://table", columns=("id",)),
            shuffle_buffer_size=4,
            shuffle_seed=19,
        )
        return DeltaDataLoader(
            dataset,
            batch_size=2,
            num_workers=2,
            prefetch_factor=2,
            collate_fn=lambda batch: batch,
        )

    loader = make_loader()
    iterator = iter(loader)
    seen_before = [next(iterator), next(iterator), next(iterator)]
    state = loader.state_dict()
    del iterator

    restored = make_loader()
    restored.load_state_dict(state)
    seen_after = list(restored)

    all_ids = [row["id"] for batch in seen_before + seen_after for row in batch]
    assert len(all_ids) == 20
    assert sorted(all_ids) == list(range(20))


def test_plain_worker_loader_rejects_delta_dataset_checkpoint_workers() -> None:
    from torch.utils.data import DataLoader

    dataset = DeltaIterableDataset("memory://table", RangeReader(4), DeltaScan("memory://table", columns=("id",)))
    loader = DataLoader(dataset, batch_size=1, num_workers=1, multiprocessing_context="spawn")

    with pytest.raises(InvalidDatasetConfigurationError, match="requires DeltaDataLoader"):
        next(iter(loader))


def test_dataloader_rejects_restore_into_running_persistent_workers() -> None:
    dataset = DeltaIterableDataset("memory://table", RangeReader(20), DeltaScan("memory://table", columns=("id",)))
    loader = DeltaDataLoader(dataset, batch_size=2, num_workers=1, persistent_workers=True)
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()

    with pytest.raises(RuntimeError, match="persistent workers"):
        loader.load_state_dict(state)


def test_dataloader_constructed_before_ddp_init_iterates_after_ddp_init(monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = DeltaIterableDataset(
        "memory://table",
        RangeReader(6),
        DeltaScan("memory://table", columns=("id",)),
    )
    loader = DeltaDataLoader(dataset, batch_size=2, collate_fn=lambda batch: batch)

    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 1)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda obj, src=0: None)

    batches = list(loader)
    assert [row["id"] for batch in batches for row in batch] == [1, 3, 5]


def test_dataloader_rejects_unsupported_worker_reader() -> None:
    with pytest.raises(InvalidDatasetConfigurationError, match="SingleProcessReader"):
        DeltaDataLoader(make_dataset(SingleProcessReader()), num_workers=1)


def test_dataloader_checkpoint_delegates_dataset_state() -> None:
    dataset = make_dataset()
    loader = DeltaDataLoader(dataset, batch_size=2)
    dataset.set_epoch(3)

    restored_dataset = make_dataset()
    restored = DeltaDataLoader(restored_dataset, batch_size=2)
    restored.load_state_dict(loader.state_dict())
    iter(restored)

    assert restored_dataset.state_dict()["epoch"] == 3


def test_dataloader_set_epoch_delegates_to_dataset() -> None:
    dataset = make_dataset()
    loader = DeltaDataLoader(dataset, batch_size=2)

    loader.set_epoch(4)

    assert dataset.state_dict()["epoch"] == 4


def test_dataloader_checkpoint_delegates_keyed_dataset_cache() -> None:
    from lit_deltalake.datasets import DeltaKeyDataset
    from lit_deltalake.readers.types import DeltaScan

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

        def scan(self, request: DeltaScan):
            rows = [{"id": 1, "feature": "first"}]
            for filter_clause in request.filters:
                assert isinstance(filter_clause.value, tuple)
                rows = [row for row in rows if row[filter_clause.column] in filter_clause.value]
            import pyarrow as pa

            return iter([pa.RecordBatch.from_pylist(rows)])

    dataset = DeltaKeyDataset(
        reader=KeyedReader(),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )
    assert dataset[0] == {"id": 1, "feature": "first"}

    restored = DeltaKeyDataset(
        reader=KeyedReader(),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(1,),
    )
    loader = DeltaDataLoader(dataset, batch_size=1)
    restored_loader = DeltaDataLoader(restored, batch_size=1)

    restored_loader.load_state_dict(loader.state_dict())
    iter(restored_loader)

    restored_state = restored.state_dict()
    assert restored_state == dataset.state_dict()
    assert restored_state["reader"] == {}
    assert restored_state["position"] == 1
    assert restored_state["topology"] == {"rank": 0, "world_size": 1, "worker_count": 1}


def test_dataloader_keyed_dataset_resumes_sampler_position() -> None:
    from lit_deltalake.datasets import DeltaKeyDataset
    from lit_deltalake.readers.types import DeltaScan

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

        def scan(self, request: DeltaScan):
            rows = [{"id": index, "feature": str(index)} for index in range(3)]
            for filter_clause in request.filters:
                assert isinstance(filter_clause.value, tuple)
                rows = [row for row in rows if row[filter_clause.column] in filter_clause.value]
            import pyarrow as pa

            return iter([pa.RecordBatch.from_pylist(rows)])

    dataset = DeltaKeyDataset(
        reader=KeyedReader(),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(0, 1, 2),
    )
    loader = DeltaDataLoader(dataset, batch_size=1, collate_fn=lambda batch: batch)
    iterator = iter(loader)
    assert next(iterator) == [{"id": 0, "feature": "0"}]

    restored_dataset = DeltaKeyDataset(
        reader=KeyedReader(),
        scan=DeltaScan("memory://table", columns=("id", "feature"), version=3),
        id_column="id",
        keys=(0, 1, 2),
    )
    restored_loader = DeltaDataLoader(restored_dataset, batch_size=1, collate_fn=lambda batch: batch)
    restored_loader.load_state_dict(loader.state_dict())

    assert list(restored_loader) == [
        [{"id": 1, "feature": "1"}],
        [{"id": 2, "feature": "2"}],
    ]


def test_dataloader_keyed_dataset_restores_random_order() -> None:
    import torch

    from lit_deltalake.datasets import DeltaKeyDataset
    from lit_deltalake.readers.types import DeltaScan

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

        def scan(self, request: DeltaScan):
            rows = [{"id": index} for index in range(5)]
            for filter_clause in request.filters:
                assert isinstance(filter_clause.value, tuple)
                rows = [row for row in rows if row[filter_clause.column] in filter_clause.value]
            import pyarrow as pa

            return iter([pa.RecordBatch.from_pylist(rows)])

    def make_keyed_loader(seed: int) -> DeltaDataLoader:
        dataset = DeltaKeyDataset(
            reader=KeyedReader(),
            scan=DeltaScan("memory://table", columns=("id",), version=3),
            id_column="id",
            keys=tuple(range(5)),
        )
        generator = torch.Generator().manual_seed(seed)
        return DeltaDataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            generator=generator,
            collate_fn=lambda batch: batch,
        )

    reference = list(make_keyed_loader(17))
    loader = make_keyed_loader(17)
    iterator = iter(loader)
    first = next(iterator)

    restored = make_keyed_loader(99)
    restored.load_state_dict(loader.state_dict())

    assert [first, *list(restored)] == reference


@pytest.mark.parametrize("missing_field", ["scan_identity", "key_identity"])
def test_dataloader_rejects_legacy_keyed_worker_progress(missing_field: str) -> None:
    import pyarrow as pa

    from lit_deltalake.datasets import DeltaKeyDataset

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

        def scan(self, request: DeltaScan):
            rows = [{"id": index} for index in range(4)]
            for filter_clause in request.filters:
                assert isinstance(filter_clause.value, tuple)
                rows = [row for row in rows if row[filter_clause.column] in filter_clause.value]
            return iter([pa.RecordBatch.from_pylist(rows)])

    def make_loader() -> DeltaDataLoader:
        dataset = DeltaKeyDataset(
            reader=KeyedReader(),
            scan=DeltaScan("memory://table", columns=("id",), version=3),
            id_column="id",
            keys=(0, 1, 2, 3),
        )
        return DeltaDataLoader(dataset, batch_size=1)

    loader = make_loader()
    iterator = iter(loader)
    next(iterator)
    state = loader.state_dict()
    dataset_state = state["dataloader"]["dataset_state"]
    assert dataset_state["position"] == 1
    dataset_state.pop(missing_field)

    restored = make_loader()
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="identity"):
        iter(restored)


def test_dataloader_rejects_unordered_keyed_worker_checkpoint() -> None:
    from lit_deltalake.datasets import DeltaKeyDataset

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

    dataset = DeltaKeyDataset(
        reader=KeyedReader(),
        scan=DeltaScan("memory://table", columns=("id",), version=3),
        id_column="id",
        keys=(0, 1),
    )
    loader = DeltaDataLoader(dataset, num_workers=2, in_order=False)

    with pytest.raises(RuntimeError, match="in_order=True"):
        loader.state_dict()


def test_dataloader_keyed_checkpoint_rejects_changed_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    from lit_deltalake.datasets import DeltaKeyDataset
    from lit_deltalake.readers.types import DeltaScan

    class KeyedReader(EmptyReader):
        capabilities = ReaderCapabilities(supports_keyed_lookup=True)

        def scan(self, request: DeltaScan):
            import pyarrow as pa

            return iter([pa.RecordBatch.from_pylist([{"id": 0}])])

    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)
    source = DeltaDataLoader(
        DeltaKeyDataset(
            reader=KeyedReader(),
            scan=DeltaScan("memory://table", columns=("id",), version=3),
            id_column="id",
            keys=(0,),
        )
    )
    # Single-rank checkpoint format (e.g., per-rank checkpoint) must reject loading on a different rank.
    state = source._local_state_dict()

    monkeypatch.setattr("torch.distributed.get_rank", lambda: 1)
    restored = DeltaDataLoader(
        DeltaKeyDataset(
            reader=KeyedReader(),
            scan=DeltaScan("memory://table", columns=("id",), version=3),
            id_column="id",
            keys=(0,),
        )
    )

    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="topology"):
        iter(restored)


def test_dataloader_multi_rank_checkpoint_rejects_changed_world_size(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 2)
    monkeypatch.setattr("torch.distributed.get_rank", lambda: 0)

    def fake_all_gather(output: list[Any], obj: Any) -> None:
        output[0] = obj
        output[1] = {
            "dataloader": {},
            "num_workers": 0,
        }

    monkeypatch.setattr("torch.distributed.all_gather_object", fake_all_gather)
    monkeypatch.setattr("torch.distributed.broadcast_object_list", lambda obj, src: None)
    source = DeltaDataLoader(make_dataset())
    state = source.state_dict()

    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 4)
    restored = DeltaDataLoader(make_dataset())

    with pytest.raises(ValueError, match="world_size"):
        restored.load_state_dict(state)
