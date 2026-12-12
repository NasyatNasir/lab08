import numpy as np
import pytest

from arrays import zscore_rows

def test_zscore_rows_all_zero():
    z = zscore_rows(np.array([[0, 0, 0], [0, 0, 0]]))
    assert z[0] == pytest.approx([0, 0, 0])
    assert z[1] == pytest.approx([0, 0, 0])

def test_zscore_rows_normal():
    z = zscore_rows(np.array([[1, 2, 3], [10, 20, 30]]))
    assert z[0] == pytest.approx([-1.22474487, 0, 1.22474487])
    assert z[1] == pytest.approx([-1.22474487, 0, 1.22474487])

def test_zscore_rows_all_same():
    z = zscore_rows(np.array([[21, 21, 21], [1, 1, 1]]))
    assert z[0] == pytest.approx([0, 0, 0])