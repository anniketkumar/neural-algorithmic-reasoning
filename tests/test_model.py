import pytest
import torch

from nar.model import AGGREGATIONS, Processor

H = 16


def _toy(n=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A path 0-1-2-3-4 in both directions, plus self-loops.
    und = [(i, i + 1) for i in range(n - 1)]
    edges = und + [(v, u) for u, v in und] + [(i, i) for i in range(n)]
    edge_index = torch.tensor(edges).T
    hid = torch.randn(n, H, generator=g)
    z = torch.randn(n, H, generator=g)
    e = torch.randn(edge_index.shape[1], H, generator=g)
    return hid, z, e, edge_index


@pytest.mark.parametrize("aggr", AGGREGATIONS)
def test_shape_and_finite(aggr):
    torch.manual_seed(0)
    hid, z, e, ei = _toy()
    out = Processor(H, aggr)(hid, z, e, ei)
    assert out.shape == hid.shape
    assert torch.isfinite(out).all()


@pytest.mark.parametrize("aggr", AGGREGATIONS)
def test_edge_order_does_not_matter(aggr):
    # Neighbours have no natural order, so shuffling the edge list must not change anything.
    torch.manual_seed(0)
    proc = Processor(H, aggr)
    hid, z, e, ei = _toy()
    perm = torch.randperm(ei.shape[1], generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(proc(hid, z, e, ei), proc(hid, z, e[perm], ei[:, perm]))


def test_one_step_only_sees_neighbours():
    # After one step, node 0's state may depend on nodes 0 and 1 only, not on node 4.
    torch.manual_seed(0)
    proc = Processor(H, "max")
    hid, z, e, ei = _toy()
    before = proc(hid, z, e, ei)
    hid2 = hid.clone()
    hid2[4] += 10.0
    after = proc(hid2, z, e, ei)
    torch.testing.assert_close(before[:3], after[:3])  # nodes 0-2 are > 1 hop from 4
    assert not torch.allclose(before[3], after[3])  # node 3 is a neighbour of 4


def test_gradients_reach_all_weights():
    torch.manual_seed(0)
    proc = Processor(H, "max")
    hid, z, e, ei = _toy()
    proc(hid, z, e, ei).sum().backward()
    for name, p in proc.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_bad_aggr():
    with pytest.raises(ValueError):
        Processor(H, "median")
