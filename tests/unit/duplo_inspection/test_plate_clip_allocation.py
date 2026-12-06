"""Regression checks for transition allocation with very different episode lengths."""

from types import SimpleNamespace

import numpy as np
import torch

from mjlab.tasks.dex_tracking.sampling import SurvivalSamplerCfg
from mjlab.tasks.duplo_grasp.plate_sampling import PlateClipRoster, PlateSurvivalSampler


def test_reset_frequency_does_not_allocate_training_transitions():
    n = 100
    refs = SimpleNamespace(clip_ids=("easy", "hard"), lengths=torch.tensor([100, 100]))
    envs = torch.arange(n)
    sampler = PlateSurvivalSampler(
        n,
        "cpu",
        torch.ones(200, dtype=torch.bool),
        SurvivalSamplerCfg(),
        clip_lengths=refs.lengths,
        clip_ids=refs.clip_ids,
        binding_hashes=("a", "b"),
        env_clip=envs % 2,
        bootstrap_frames=(0, 0),
    )
    roster = PlateClipRoster(refs, sampler)
    sampler.assign_worlds(envs, roster.target_clip)
    counts = torch.zeros(2, dtype=torch.long)
    for _ in range(20):
        # The hard clip resets every single step. The easy clip stays mid-episode.
        resetting = (sampler.env_clip == 1).nonzero().flatten()
        sampler.assign_worlds(resetting, roster.target_clip[resetting])
        frames, _ = sampler.sample(resetting)
        sampler.mark_reset(resetting, frames)
        assert (frames >= sampler.clip_starts[1]).all() and (frames < sampler.clip_ends[1]).all()
        counts += torch.bincount(sampler.env_clip)
    assert counts.tolist() == [1000, 1000]
    for frames, failure in ((slice(0, 99), 0.2), (slice(100, 199), 0.8)):
        sampler.stats[:, frames] = torch.tensor([100, 100 * (1 - failure), 100 * (1 - failure) ** 2])[:, None]
    roster.rebalance(68, sampler)
    assert roster.pairs.tolist() == [25, 25]
    roster.rebalance(69, sampler)
    assert np.allclose(roster.shares, [0.353, 0.647], atol=0.003)
    assert roster.pairs.tolist() == [18, 32]
    # In-flight worlds still own their old clip. A moved pair switches at reset.
    assert torch.bincount(sampler.env_clip).tolist() == [50, 50]
    moved = (sampler.env_clip != roster.target_clip).nonzero().flatten()
    assert len(moved) == 14
    restored = PlateClipRoster(refs, sampler)
    restored.restore(roster.state_dict(), 69, sampler)
    assert torch.equal(restored.target_clip, roster.target_clip)
    sampler.assign_worlds(moved, restored.target_clip[moved])
    assert torch.bincount(sampler.env_clip).tolist() == [36, 64]
