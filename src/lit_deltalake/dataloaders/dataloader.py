from collections.abc import Callable
from typing import Any, Literal

import torch.distributed as distributed
from torchdata.stateful_dataloader import StatefulDataLoader

from lit_deltalake.datasets.base import BaseDeltaDataset
from lit_deltalake.datasets.conversion import dataclass_collate, tensordict_collate
from lit_deltalake.datasets.iterable_dataset import DeltaIterableDataset
from lit_deltalake.datasets.key_dataset import DeltaKeyDataset
from lit_deltalake.readers.types import SampleT
from lit_deltalake.utils.errors import InvalidDatasetConfigurationError


def _distributed_rank_world_size() -> tuple[int, int]:
    if distributed.is_available() and distributed.is_initialized():
        return distributed.get_rank(), distributed.get_world_size()
    return 0, 1


class DeltaDataLoader(StatefulDataLoader[SampleT]):
    """Load batches from a Delta dataset with resumable iteration state."""

    def __init__(
        self,
        dataset: BaseDeltaDataset[SampleT],
        batch_size: int | None = 1,
        shuffle: bool | None = None,
        sampler: Any = None,
        batch_sampler: Any = None,
        num_workers: int = 0,
        collate_fn: Callable[[list[SampleT]], object] | None = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        timeout: float = 0,
        worker_init_fn: Callable[[int], None] | None = None,
        multiprocessing_context: str | None = None,
        generator: object = None,
        *,
        prefetch_factor: int | None = None,
        persistent_workers: bool = False,
        pin_memory_device: str = "",
        in_order: bool = True,
        snapshot_every_n_steps: int | None = 1,
        batch_format: Literal["default", "tensordict"] = "default",
    ) -> None:
        """Create a DataLoader with Delta-specific batching support.

        Args:
            dataset: Dataset that provides Delta table samples.
            batch_size: Number of samples per batch.
            shuffle: Whether to shuffle samples using the PyTorch DataLoader API.
            sampler: Optional sampler for selecting samples.
            batch_sampler: Optional sampler that yields batches of indices.
            num_workers: Number of worker processes used to load data.
            collate_fn: Function used to combine samples into a batch.
            pin_memory: Whether to copy batches into pinned memory.
            drop_last: Whether to drop the final incomplete batch.
            timeout: Maximum time in seconds to wait for a worker response.
            worker_init_fn: Optional function called when each worker starts.
            multiprocessing_context: Multiprocessing context used by workers.
            generator: Optional random generator used by the loader.
            prefetch_factor: Number of batches loaded in advance by each worker.
            persistent_workers: Whether to keep workers alive between iterations.
            pin_memory_device: Device used for pinned memory.
            in_order: Whether to yield batches in worker order.
            snapshot_every_n_steps: Worker-state snapshot interval used for checkpoints.
            batch_format: Batch collation format.
        """
        if batch_size is not None and batch_size < 1:
            raise InvalidDatasetConfigurationError("batch_size must be positive.")
        if num_workers < 0:
            raise InvalidDatasetConfigurationError("num_workers must not be negative.")
        if persistent_workers and num_workers == 0:
            raise InvalidDatasetConfigurationError("persistent_workers requires num_workers > 0.")
        if prefetch_factor is not None and num_workers == 0:
            raise InvalidDatasetConfigurationError("prefetch_factor requires num_workers > 0.")
        if num_workers and not dataset.reader.capabilities.supports_worker_processes:
            raise InvalidDatasetConfigurationError(
                f"{type(dataset.reader).__name__} cannot run in DataLoader worker processes; use num_workers=0."
            )
        if batch_format not in {"default", "tensordict"}:
            raise InvalidDatasetConfigurationError("batch_format must be 'default' or 'tensordict'.")
        if num_workers > 0 and multiprocessing_context is None and dataset.reader.capabilities.requires_spawn_workers:
            multiprocessing_context = "spawn"

        selected_collate_fn = (
            collate_fn
            if collate_fn is not None
            else (tensordict_collate if batch_format == "tensordict" else dataclass_collate)
        )
        super().__init__(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            collate_fn=selected_collate_fn,
            pin_memory=pin_memory,
            drop_last=drop_last,
            timeout=timeout,
            worker_init_fn=worker_init_fn,
            multiprocessing_context=multiprocessing_context,
            generator=generator,
            prefetch_factor=prefetch_factor,
            persistent_workers=persistent_workers,
            pin_memory_device=pin_memory_device,
            in_order=in_order,
            snapshot_every_n_steps=snapshot_every_n_steps,
        )

    def _sync_resolved_version(self, dataset: DeltaIterableDataset[Any]) -> None:
        """Pin and broadcast one concrete Delta snapshot version across all ranks."""
        rank, world_size = _distributed_rank_world_size()
        if world_size > 1:
            version_box: list[int | None] = [dataset._resolve_version_if_needed() if rank == 0 else None]
            distributed.broadcast_object_list(version_box, src=0)
            dataset._set_resolved_version(version_box[0])
        else:
            dataset._resolve_version_if_needed()

    def _get_iterator(self) -> Any:
        """Configure Delta topology before TorchData creates its iterator."""
        rank, world_size = _distributed_rank_world_size()
        if isinstance(self.dataset, (DeltaIterableDataset, DeltaKeyDataset)):
            self.dataset.configure_distributed(rank, world_size)
            self.dataset.configure_workers(self.num_workers)
        if isinstance(self.dataset, DeltaIterableDataset):
            self._sync_resolved_version(self.dataset)
        return super()._get_iterator()

    def _local_state_dict(self) -> dict[str, Any]:
        if self.num_workers > 0 and not self.in_order:
            raise RuntimeError("Worker checkpoints require in_order=True.")
        return {
            "dataloader": super().state_dict(),
            "num_workers": self.num_workers,
        }

    def state_dict(self) -> dict[str, Any]:
        """Return DataLoader and dataset checkpoint state across all active ranks."""
        local_state = self._local_state_dict()
        _, world_size = _distributed_rank_world_size()
        if world_size > 1:
            gathered: list[dict[str, Any] | None] = [None] * world_size
            distributed.all_gather_object(gathered, local_state)
            return {
                "world_size": world_size,
                "num_workers": self.num_workers,
                "ranks": dict(enumerate(gathered)),
            }
        return local_state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore DataLoader and dataset checkpoint state for the current rank."""
        if not isinstance(state_dict, dict):
            raise TypeError("DataLoader state must be a dictionary.")
        if self.persistent_workers and self._iterator is not None:
            raise RuntimeError("Cannot restore after persistent workers have started; create a new DataLoader.")

        rank, world_size = _distributed_rank_world_size()
        local_state = state_dict
        if "ranks" in state_dict:
            saved_world_size = state_dict.get("world_size")
            if not isinstance(saved_world_size, int) or saved_world_size < 1:
                raise TypeError("world_size must be a positive integer.")
            if saved_world_size != world_size:
                raise ValueError(
                    f"Checkpoint world_size={saved_world_size} does not match current world_size={world_size}."
                )
            saved_num_workers = state_dict.get("num_workers", self.num_workers)
            if not isinstance(saved_num_workers, int) or saved_num_workers < 0:
                raise TypeError("num_workers must be a non-negative integer.")
            if saved_num_workers != self.num_workers:
                raise ValueError(
                    f"Checkpoint num_workers={saved_num_workers} does not match current num_workers={self.num_workers}."
                )
            ranks = state_dict["ranks"]
            if not isinstance(ranks, dict):
                raise TypeError("ranks must be a dictionary.")
            rank_state = ranks.get(rank)
            if rank_state is None:
                rank_state = ranks.get(str(rank))
            if not isinstance(rank_state, dict):
                raise ValueError(f"Checkpoint does not contain state for rank {rank}.")
            local_state = rank_state

        num_workers = local_state.get("num_workers", self.num_workers)
        if not isinstance(num_workers, int) or num_workers < 0:
            raise TypeError("num_workers must be a non-negative integer.")
        if num_workers != self.num_workers:
            raise ValueError(
                f"Checkpoint num_workers={num_workers} does not match current num_workers={self.num_workers}."
            )
        dataloader_state = local_state.get("dataloader")
        if not isinstance(dataloader_state, dict):
            raise TypeError("dataloader state must be a dictionary.")
        if isinstance(self.dataset, (DeltaIterableDataset, DeltaKeyDataset)):
            rank, world_size = _distributed_rank_world_size()
            self.dataset.configure_distributed(rank, world_size)
            self.dataset.configure_workers(self.num_workers)
        super().load_state_dict(dataloader_state)

    def set_epoch(self, epoch: int) -> None:
        """Set epoch on streaming datasets and samplers when supported."""
        if isinstance(self.dataset, DeltaIterableDataset):
            self.dataset.set_epoch(epoch)
            return
        target: Any = self.sampler
        if not hasattr(target, "set_epoch") and hasattr(target, "sampler"):
            target = target.sampler
        set_epoch = getattr(target, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(epoch)
