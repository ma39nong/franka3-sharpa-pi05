"""Generated-target projection must never grant authority or hide bad inputs."""
from dataclasses import dataclass
from types import SimpleNamespace
import pytest

from deploy.fr3_sharpa_runtime.dagger_hand_retarget import project_target, BoundedRetargeter
from deploy.fr3_sharpa_runtime.protocol import SHARPA_JOINT_NAMES


LIMITS = [(-.17453293, 1.5708)] * 22


def test_recorded_right_index_target_is_projected_without_changing_input():
    values = [0.] * 22
    values[5] = -.194244
    result, corrections = project_target(SHARPA_JOINT_NAMES, values, LIMITS)
    assert result[5] == LIMITS[5][0]
    assert values[5] == -.194244
    assert corrections == [dict(joint='index_MCP_FE', original_rad=-.194244,
                                target_rad=-.17453293, correction_rad=abs(-.194244 + .17453293))]
    assert all(lo <= v <= hi for v, (lo, hi) in zip(result, LIMITS))


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -.3, 2.])
def test_nonfinite_and_large_corrections_still_fail(value):
    values = [0.] * 22
    values[5] = value
    with pytest.raises(ValueError):
        project_target(SHARPA_JOINT_NAMES, values, LIMITS)


def test_schema_errors_are_not_repaired():
    with pytest.raises(ValueError):
        project_target(tuple(reversed(SHARPA_JOINT_NAMES)), [0.] * 22, LIMITS)
    with pytest.raises(ValueError):
        project_target(SHARPA_JOINT_NAMES, [0.] * 21, LIMITS)


@pytest.mark.parametrize('index_target', [0., -.194244])
def test_wrapper_preserves_timestamp_sequence_and_original_target(index_target):
    @dataclass(frozen=True)
    class Action:
        features: dict
        timestamp_s: float
    values = [0.] * 22
    values[5] = index_target
    original = Action(dict(joint_names=SHARPA_JOINT_NAMES, joint_position=tuple(values),
                           source_sequence=17, side='right'), timestamp_s=123.)
    warnings = []
    inner = SimpleNamespace(retarget=lambda frame: original)
    wrapper = BoundedRetargeter(inner, SimpleNamespace(names=SHARPA_JOINT_NAMES, limits=LIMITS), warnings.append)
    result = wrapper.retarget(SimpleNamespace(side='right'))
    assert result.timestamp_s == 123.
    assert result.features['source_sequence'] == 17
    assert result.features['side'] == 'right'
    assert original.features['joint_position'][5] == index_target
    assert result.features['joint_position'][5] == max(LIMITS[5][0], index_target)
    assert bool(warnings) == (index_target < LIMITS[5][0])
