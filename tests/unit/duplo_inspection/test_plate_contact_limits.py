"""Keep compliant interactions eligible while maintaining rigid contact limits."""

from types import SimpleNamespace

import numpy as np

from plate_contact_limits import BYSTANDER_SUPPORT_LIMIT_M, JAW_BRICK_LIMIT_M, WORLD_LIMIT_M, bank_contact_limits
from plate_scene import BODY_NAMES


def test_compliant_limits_apply_to_the_intended_geometry_pairs():
    names = (
        "fixed_jaw_box4",
        "moving_jaw_sph_tip2",
        "brick_collision",
        "brick_collision_1",
        "plate_floor",
        "table",
        "plate_lip_1",
        "wrist",
    )
    model = SimpleNamespace(
        ngeom=len(names),
        geom_bodyid=np.array([7, 8, 1, 2, 0, 0, 0, 9]),
        body=lambda name: SimpleNamespace(id=1 + BODY_NAMES.index(name)),
        geom=lambda i: SimpleNamespace(name=names[i]),
    )
    limit = bank_contact_limits(model)
    assert np.array_equal(limit, limit.T)
    assert limit[0, 2] == limit[1, 3] == JAW_BRICK_LIMIT_M
    assert limit[3, 4] == limit[3, 5] == BYSTANDER_SUPPORT_LIMIT_M
    assert max(limit[2, 4], limit[2, 3], limit[3, 6], limit[7, 4]) == WORLD_LIMIT_M
    assert 0.00280 < limit[0, 2] and 0.00208 < limit[3, 4]
    assert 0.004 > limit[0, 2] and 0.003 > limit[7, 4]
