import numpy as np
from minutiae import extract, match, process, synthetic_print, thin


def test_line_has_two_endings():
    s = np.zeros((60, 60), bool)
    s[30, 15:45] = True
    assert [p[2] for p in extract(s)] == ["ending", "ending"]


def test_thin_removes_small_components_and_skeletonises():
    binary = np.zeros((80, 80), dtype=bool)
    binary[20, 10:60] = True
    binary[50:52, 50:52] = True

    result = thin(binary, min_object_size=10)

    assert result.dtype == bool
    assert result[20, 10:60].any()
    assert not result[50:52, 50:52].any()


def test_same_print_beats_different_print():
    a = process(synthetic_print(1))[1]
    noisy = np.clip(synthetic_print(1) + np.random.default_rng(9).normal(0, .02, (256, 256)), 0, 1)
    assert match(a, process(noisy)[1]) > match(a, process(synthetic_print(2))[1])
