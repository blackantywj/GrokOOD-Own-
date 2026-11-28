"""Finepair eligibility and equal subclass / superclass IntraOrth reduction.

Global fine IDs: vehicle [0,10), ship [10,58), plane [58,92).
Missing labels and out-of-vocabulary labels never form an IntraOrth pair.
Reduction averages active subclasses, then all three superclasses (missing classes contribute zero) in the local DDP batch.
"""
import torch


def superclass_ids(domains):
    major = torch.full_like(domains, -1)
    for idx, (start, end) in enumerate(((0, 10), (10, 58), (58, 92))):
        major[(domains >= start) & (domains < end)] = idx
    return major


def finepair_mask(domains):
    major = superclass_ids(domains)
    return ((domains[:, None] >= 0) & (domains[:, None] < 92)
            & (domains[None, :] >= 0) & (domains[None, :] < 92)
            & (major[:, None] >= 0) & (major[None, :] >= 0)
            & (major[:, None] == major[None, :])
            & (domains[:, None] != domains[None, :]))


def superclass_mean(subclass_losses, subclass_ids, zero):
    """Input already contains one mean over incident pairs per subclass."""
    if not subclass_losses:
        return zero
    values = torch.stack(subclass_losses)
    majors = superclass_ids(torch.as_tensor(
        subclass_ids, dtype=torch.long, device=values.device))
    assert bool((majors >= 0).all())
    return torch.stack([values[majors == m].mean()
                        for m in majors.unique(sorted=True)]).sum() / 3.0
