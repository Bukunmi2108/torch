import pytest
import torch
from week02.d1_layout import shares_storage, explain_layout, index_to_storage

@pytest.fixture
def base():
    base = torch.arange(24.).reshape(2, 3, 4)
    return base

def test_stride(base):
    assert base.stride() == (12, 4, 1)
    assert base.storage_offset() == 0

    t1 = base.transpose(0, 2)
    assert t1.stride() == (1, 4, 12)
    assert t1.storage_offset() == 0

    t2 = base.permute(2, 0, 1)
    assert t2.stride() == (1, 12, 4)
    assert t2.storage_offset() == 0

    t3 = base[1]
    assert t3.stride() == (4, 1)
    assert t3.storage_offset() == 12

    t4 = base[:, 1:, ::2]
    assert t4.stride() == (12, 4, 2)
    assert t4.storage_offset() == 4

    t5 = base[..., 3]
    assert t5.stride() == (12, 4)
    assert t5.storage_offset() == 3

    t6 = base.unsqueeze(1)
    assert t6.stride() == (12, 12, 4, 1)
    assert t6.storage_offset() == 0

    t7 = torch.arange(5.).expand(4, 5)
    assert t7.stride() == (0, 1)
    assert t7.storage_offset() == 0


def test_shares_storage():
    t = torch.ones((2, 5))[:, 0] 
    assert shares_storage(t, t.t()) == True
    assert shares_storage(t, t.contiguous()) == False


def test_layout():
    t = torch.arange(12.).reshape(3, 4)
    v = t[1:, ::2]
    assert explain_layout(v) == {"shape": (2, 2), "stride": (4, 2), "offset": 4,
                             "contiguous": False, "numel": 4, "storage_size": 12}
    assert index_to_storage(v, (1, 1)) == 4 + 1*4 + 1*2 == 10
    v[0, 0] = 99.
    assert t[1, 0] == 99. 