from pathlib import Path
import socket
from typing import Any

from deltalake import write_deltalake
import lightning as lightning
import pyarrow as pa
import pytest
import torch
import torch.distributed as distributed
import torch.multiprocessing as mp
from torch.utils.data.distributed import DistributedSampler

from lit_deltalake.dataloaders import DeltaDataLoader
from lit_deltalake.datamodule import DeltaDataModule
from lit_deltalake.datasets import DeltaIterableDataset, DeltaKeyDataset
from lit_deltalake.readers import DeltaRsReader
from lit_deltalake.readers.types import ColumnSpec, DeltaScan


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_multi_fragment_table(table_path: Path, num_fragments: int, rows_per_fragment: int) -> list[int]:
    all_ids: list[int] = []
    next_id = 0
    for fragment_idx in range(num_fragments):
        ids = list(range(next_id, next_id + rows_per_fragment))
        next_id += rows_per_fragment
        all_ids.extend(ids)
        table = pa.table({"id": pa.array(ids, type=pa.int64()), "value": pa.array([float(i) for i in ids])})
        if fragment_idx == 0:
            write_deltalake(str(table_path), table, mode="overwrite")
        else:
            write_deltalake(str(table_path), table, mode="append")
    return all_ids


def _append_extra_version(table_path: Path, start_id: int, count: int) -> None:
    ids = list(range(start_id, start_id + count))
    table = pa.table({"id": pa.array(ids, type=pa.int64()), "value": pa.array([float(i) for i in ids])})
    write_deltalake(str(table_path), table, mode="append")


def _ddp_streaming_worker(
    rank: int,
    world_size: int,
    port: int,
    table_uri: str,
    ckpt_path: str,
    output_dir: str,
    shuffle_buffer_size: int,
) -> None:
    distributed.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:

        def make_loader() -> DeltaDataLoader[Any]:
            dataset = DeltaIterableDataset(
                table_uri,
                DeltaRsReader(),
                DeltaScan(table_uri, columns=("id", "value"), batch_size=4),
                shuffle_buffer_size=shuffle_buffer_size,
                shuffle_seed=42 if shuffle_buffer_size else None,
            )
            return DeltaDataLoader(
                dataset,
                batch_size=2,
                num_workers=2,
                prefetch_factor=2,
                multiprocessing_context="spawn",
            )

        loader = make_loader()
        iterator = iter(loader)
        seen_before: list[int] = []
        for _ in range(3):
            batch = next(iterator)
            seen_before.extend(int(item) for item in batch["id"].tolist())

        # All ranks call state_dict(); only rank 0 writes the single checkpoint file (mirrors Lightning DDP).
        state = loader.state_dict()
        del iterator
        if rank == 0:
            torch.save(state, ckpt_path)
            _append_extra_version(Path(table_uri), start_id=10_000, count=16)
        distributed.barrier()

        # Resume on all ranks from the single rank-0 checkpoint file.
        restored_loader = make_loader()
        loaded_state = torch.load(ckpt_path, weights_only=False)
        restored_loader.load_state_dict(loaded_state)

        seen_after: list[int] = []
        for batch in restored_loader:
            seen_after.extend(int(item) for item in batch["id"].tolist())

        torch.save({"before": seen_before, "after": seen_after}, Path(output_dir) / f"rank_{rank}.pt")
        distributed.barrier()
    finally:
        distributed.destroy_process_group()


def _ddp_keyed_worker(
    rank: int,
    world_size: int,
    port: int,
    table_uri: str,
    version: int,
    keys: tuple[int, ...],
    ckpt_path: str,
    output_dir: str,
) -> None:
    distributed.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:

        def make_loader() -> DeltaDataLoader[Any]:
            dataset = DeltaKeyDataset(
                reader=DeltaRsReader(),
                scan=DeltaScan(table_uri, columns=("id", "value"), version=version),
                id_column="id",
                keys=keys,
                column_specs=(ColumnSpec("id"), ColumnSpec("value")),
            )
            sampler: DistributedSampler[int] = DistributedSampler(
                dataset,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=11,
                drop_last=False,
            )
            return DeltaDataLoader(
                dataset,
                batch_size=2,
                sampler=sampler,
                num_workers=2,
                prefetch_factor=2,
                multiprocessing_context="spawn",
            )

        loader = make_loader()
        iterator = iter(loader)
        seen_before: list[int] = []
        for _ in range(3):
            batch = next(iterator)
            seen_before.extend(int(item) for item in batch["id"].tolist())

        state = loader.state_dict()
        del iterator
        if rank == 0:
            torch.save(state, ckpt_path)
        distributed.barrier()

        restored_loader = make_loader()
        restored_loader.load_state_dict(torch.load(ckpt_path, weights_only=False))
        seen_after: list[int] = []
        for batch in restored_loader:
            seen_after.extend(int(item) for item in batch["id"].tolist())

        torch.save({"before": seen_before, "after": seen_after}, Path(output_dir) / f"rank_{rank}.pt")
        distributed.barrier()
    finally:
        distributed.destroy_process_group()


@pytest.mark.parametrize("shuffle_buffer_size", [0, 6])
def test_multi_rank_streaming_checkpoint_and_resume_with_workers(tmp_path: Path, shuffle_buffer_size: int) -> None:
    table_path = tmp_path / "delta_table"
    expected_ids = _write_multi_fragment_table(table_path, num_fragments=8, rows_per_fragment=8)
    ckpt_path = tmp_path / "loader.ckpt"
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()

    world_size = 2
    port = _find_free_port()
    mp.spawn(
        _ddp_streaming_worker,
        args=(world_size, port, str(table_path), str(ckpt_path), str(output_dir), shuffle_buffer_size),
        nprocs=world_size,
        join=True,
    )

    combined: list[int] = []
    for rank in range(world_size):
        record = torch.load(output_dir / f"rank_{rank}.pt", weights_only=False)
        assert record["before"]
        assert record["after"]
        combined.extend(record["before"])
        combined.extend(record["after"])

    assert len(combined) == len(expected_ids)
    assert sorted(combined) == expected_ids


def test_multi_rank_keyed_checkpoint_and_resume_with_workers(tmp_path: Path) -> None:
    table_path = tmp_path / "keyed_table"
    expected_ids = _write_multi_fragment_table(table_path, num_fragments=4, rows_per_fragment=8)
    version = DeltaRsReader().resolve_version(DeltaScan(str(table_path)))
    ckpt_path = tmp_path / "keyed_loader.ckpt"
    output_dir = tmp_path / "keyed_outputs"
    output_dir.mkdir()

    world_size = 2
    port = _find_free_port()
    mp.spawn(
        _ddp_keyed_worker,
        args=(world_size, port, str(table_path), version, tuple(expected_ids), str(ckpt_path), str(output_dir)),
        nprocs=world_size,
        join=True,
    )

    combined: list[int] = []
    for rank in range(world_size):
        record = torch.load(output_dir / f"rank_{rank}.pt", weights_only=False)
        assert record["before"]
        assert record["after"]
        combined.extend(record["before"])
        combined.extend(record["after"])

    assert len(combined) == len(expected_ids)
    assert sorted(combined) == expected_ids


class _RecordingLightningModule(lightning.LightningModule):
    def __init__(self, stop_after_step: int | None = None, ckpt_path: Path | None = None) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.stop_after_step = stop_after_step
        self.ckpt_path = ckpt_path
        self.seen_ids: list[int] = []

    def training_step(self, batch: dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        self.seen_ids.extend(int(item) for item in batch["id"].tolist())
        return (self.weight - batch["value"].float().mean()).pow(2)

    def on_train_batch_end(
        self,
        outputs: torch.Tensor,
        batch: dict[str, torch.Tensor],
        batch_idx: int,
    ) -> None:
        del outputs, batch, batch_idx
        if self.stop_after_step is not None and len(self.seen_ids) >= self.stop_after_step:
            assert self.ckpt_path is not None
            self.trainer.save_checkpoint(str(self.ckpt_path))
            self.trainer.should_stop = True

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.SGD(self.parameters(), lr=0.01, momentum=0.9)


def test_lightning_trainer_mid_epoch_checkpoint_and_resume_with_workers(tmp_path: Path) -> None:
    table_path = tmp_path / "lit_table"
    expected_ids = _write_multi_fragment_table(table_path, num_fragments=4, rows_per_fragment=8)
    ckpt_path = tmp_path / "mid_epoch.ckpt"

    def make_datamodule() -> DeltaDataModule[Any]:
        return DeltaDataModule(
            train_factory=lambda: DeltaIterableDataset(
                str(table_path),
                DeltaRsReader(),
                DeltaScan(str(table_path), columns=("id", "value"), batch_size=4),
                shuffle_buffer_size=4,
                shuffle_seed=123,
            ),
            validation_factory=lambda: DeltaIterableDataset(
                str(table_path),
                DeltaRsReader(),
                DeltaScan(str(table_path), columns=("id", "value"), batch_size=4),
            ),
            batch_size=2,
            num_workers=2,
            prefetch_factor=2,
            multiprocessing_context="spawn",
        )

    first_model = _RecordingLightningModule(stop_after_step=10, ckpt_path=ckpt_path)
    first_trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    first_trainer.fit(first_model, datamodule=make_datamodule())
    assert ckpt_path.exists()
    assert 0 < len(first_model.seen_ids) < len(expected_ids)

    uninterrupted_model = _RecordingLightningModule()
    uninterrupted_trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    uninterrupted_trainer.fit(uninterrupted_model, datamodule=make_datamodule())

    # Append new data while stopped; resumed run must stay pinned to the checkpointed Delta version.
    _append_extra_version(table_path, start_id=50_000, count=16)

    resumed_model = _RecordingLightningModule()
    resumed_trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_val_batches=0,
    )
    resumed_trainer.fit(resumed_model, datamodule=make_datamodule(), ckpt_path=str(ckpt_path))

    combined = first_model.seen_ids + resumed_model.seen_ids
    assert combined == uninterrupted_model.seen_ids
    assert len(combined) == len(expected_ids)
    assert sorted(combined) == expected_ids

    torch.testing.assert_close(resumed_model.weight, uninterrupted_model.weight)
    uninterrupted_optimizer = uninterrupted_trainer.optimizers[0]
    resumed_optimizer = resumed_trainer.optimizers[0]
    assert isinstance(uninterrupted_optimizer, torch.optim.SGD)
    assert isinstance(resumed_optimizer, torch.optim.SGD)
    assert uninterrupted_optimizer.state_dict()["param_groups"] == resumed_optimizer.state_dict()["param_groups"]
    torch.testing.assert_close(
        uninterrupted_optimizer.state_dict()["state"][0]["momentum_buffer"],
        resumed_optimizer.state_dict()["state"][0]["momentum_buffer"],
    )
