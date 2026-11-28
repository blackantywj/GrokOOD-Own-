"""DDP training with full-subset Polyak evaluation on rank zero."""
import importlib
import traceback

import torch
import torch.distributed as dist
from mmcv.parallel import MMDataParallel
from mmdet.datasets import build_dataloader
from transport_migration.periodic_eval import TransportIterationEvalHook


class TransportDDPIterationEvalHook(TransportIterationEvalHook):
    def __init__(self, dataloader, **kwargs):
        # Rank zero must evaluate the complete subset, not its distributed shard.
        full_loader = build_dataloader(
            dataloader.dataset, samples_per_gpu=1,
            workers_per_gpu=dataloader.num_workers, num_gpus=1,
            dist=False, shuffle=False, persistent_workers=False)
        super().__init__(full_loader, **kwargs)

    def _evaluate_at(self, runner, step):
        dist.barrier()
        failure = [None]
        if dist.get_rank() == 0:
            distributed_model = runner.model
            try:
                # Avoid DDP forward collectives while the other rank waits.
                runner.model = MMDataParallel(
                    distributed_model.module,
                    device_ids=[torch.cuda.current_device()])
                super()._evaluate_at(runner, step)
            except Exception:
                failure[0] = traceback.format_exc()
            finally:
                runner.model = distributed_model
        dist.broadcast_object_list(failure, src=0)
        if failure[0] is not None:
            raise RuntimeError('Periodic Polyak evaluation failed:\n' + failure[0])
        self.last_evaluated = step


def install():
    importlib.import_module('mmdet.apis.train').DistEvalHook = TransportDDPIterationEvalHook
