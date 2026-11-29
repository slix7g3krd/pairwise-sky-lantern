import pytest
import graphics.skylantern as mod

CASES = [
    ("skl_flame_substep", (1,)),
    ("skl_translucent_sort", (1,)),
    ("skl_texture_generation", (1,)),
    ("skl_noise_seed", (1,)),
    ("skl_lightpool_clear", (1,)),
    ("skl_shadow_pose", (1,)),
    ("load_skylantern", (1,)),
    ("build_skylantern", (1,)),
    ("render_skylantern", (1,)),
    ("validate_skylantern", (1,)),
    ("metrics_skylantern", (1,)),
    ("audit_skylantern", (1,)),
    ("fallback_skylantern", (1,)),
    ("determinism_skylantern", (1,)),
    ("replay_skylantern", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
