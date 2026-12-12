import torch

from supermimic_hope.core import mixed_six
from supermimic_hope.core.task import RIGHT_ARM


def test_only_change_waist_and_racket_arm_before_the_impact_stencil():
    clip = torch.randn((6, 140, 75), generator=torch.Generator().manual_seed(23))
    hold = clip[1, 0].clone()
    out = clip.clone()
    mixed_six.shape_forehands(out, hold)
    changed = torch.zeros_like(out, dtype=torch.bool)
    for f in (2, 4):
        for j in (2, 5, 8, *RIGHT_ARM):
            changed[f, :55, 13+j] = changed[f, :55, 44+j] = True
            if j != 2:
                assert out[f, 30, 13+j] == hold[13+j]
                assert out[f, 30, 44+j] == 0
        assert (out[f, :, 15] - clip[f, :, 15]).abs().max() <= .080001
        assert torch.equal(out[f, :27, 15], clip[f, :27, 15])
        assert not torch.equal(out[f], clip[f])
    assert torch.equal(out[~changed], clip[~changed])


def test_short_and_long_notice_preserve_original():
    lead = torch.tensor([.22, .26, .34, .36, .64, .66, .70, .74, .90])
    for i in range(6):
        actual = mixed_six.use_smooth_forehand(lead, torch.full_like(lead, i))
        assert actual.tolist() == [False, False, False, i in (2, 4), i in (2, 4),
                                   i == 4, i == 4, False, False]
