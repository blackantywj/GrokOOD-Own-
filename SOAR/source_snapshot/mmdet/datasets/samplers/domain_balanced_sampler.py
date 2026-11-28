"""Deterministic per-batch sampling over fine-grained vehicle groups.

The detector has a single foreground label (``vehicle``), so MMDetection's
``ClassAwareSampler`` cannot see the car/van/truck/bus imbalance.  This
sampler uses the training-only ``domain_id`` annotation and emits one image
per group in each batch.  Images containing more than one group can appear in
more than one source list; that is intentional because the selected group is
the source whose coverage the draw balances.
"""

import math

import torch
from mmcv.runner import get_dist_info
from torch.utils.data import Sampler

from mmdet.core.utils import sync_random_seed


class DomainBalancedSampler(Sampler):
    """Cycle uniformly through annotation-domain image pools per batch."""

    def __init__(self,
                 dataset,
                 samples_per_gpu=1,
                 num_replicas=None,
                 rank=None,
                 seed=0,
                 domain_group_map=None):
        inferred_rank, inferred_replicas = get_dist_info()
        self.rank = inferred_rank if rank is None else rank
        self.num_replicas = (inferred_replicas if num_replicas is None
                             else num_replicas)
        self.dataset = dataset
        self.samples_per_gpu = int(samples_per_gpu)
        self.seed = sync_random_seed(seed)
        self.epoch = 0
        self.domain_group_map = list(domain_group_map or [])
        if not self.domain_group_map:
            raise ValueError('domain_group_map is required for domain-balanced sampling')
        self.num_groups = max(self.domain_group_map) + 1
        if self.samples_per_gpu % self.num_groups != 0:
            raise ValueError('samples_per_gpu must be divisible by the number '
                             'of domain groups for balanced batches')
        if not hasattr(dataset, 'get_domain2imgs'):
            raise TypeError('dataset must implement get_domain2imgs')
        self.domain2imgs = dataset.get_domain2imgs(self.domain_group_map)
        missing = [group for group in range(self.num_groups)
                   if not self.domain2imgs.get(group)]
        if missing:
            raise ValueError(f'no training images for domain groups {missing}')

        # Keep the epoch length and optimizer schedule identical to the base
        # protocol; balancing changes which images fill those draws, not how
        # many optimizer steps occur.
        self.num_samples = int(math.ceil(
            len(dataset) / self.num_replicas / self.samples_per_gpu
        )) * self.samples_per_gpu
        self.total_size = self.num_samples * self.num_replicas

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        per_group = {}
        positions = {}
        for group, images in self.domain2imgs.items():
            order = torch.randperm(len(images), generator=generator).tolist()
            per_group[group] = [images[index] for index in order]
            positions[group] = 0

        def next_group_image(group):
            values = per_group[group]
            position = positions[group]
            if position >= len(values):
                order = torch.randperm(len(values), generator=generator).tolist()
                values = [values[index] for index in order]
                per_group[group] = values
                position = 0
            positions[group] = position + 1
            return values[position]

        indices = []
        draws_per_group = self.total_size // self.num_groups
        for draw in range(draws_per_group):
            batch = [next_group_image(group) for group in range(self.num_groups)]
            # Randomize image order inside a batch without changing the exact
            # one-draw-per-group invariant.
            order = torch.randperm(self.num_groups, generator=generator).tolist()
            indices.extend(batch[index] for index in order)
        if len(indices) < self.total_size:
            # This branch is unreachable under the divisibility check, but it
            # keeps the sampler total-size contract explicit.
            indices.extend(indices[:self.total_size - len(indices)])
        indices = indices[:self.total_size]
        offset = self.num_samples * self.rank
        return iter(indices[offset:offset + self.num_samples])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = int(epoch)
