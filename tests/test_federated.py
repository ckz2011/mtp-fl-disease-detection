import numpy as np
import pytest

from fl_disease.federated import ClientUpdate, check_compatible, fedavg, partition_indices


def test_fedavg_is_sample_weighted():
    a = ClientUpdate([np.zeros((2, 2), np.float32), np.zeros(3, np.float32)], num_samples=1)
    b = ClientUpdate([np.ones((2, 2), np.float32), np.full(3, 4, np.float32)], num_samples=3)
    avg = fedavg([a, b])
    np.testing.assert_allclose(avg[0], np.full((2, 2), 0.75))
    np.testing.assert_allclose(avg[1], np.full(3, 3.0))
    assert avg[0].dtype == np.float32


def test_fedavg_single_client_returns_its_weights():
    w = [np.random.rand(4, 4).astype(np.float32)]
    np.testing.assert_allclose(fedavg([ClientUpdate(w, 10)])[0], w[0], rtol=1e-6)


def test_fedavg_rejects_mismatched_shapes():
    a = ClientUpdate([np.zeros((2, 2))], 1)
    b = ClientUpdate([np.zeros((3, 2))], 1)
    with pytest.raises(ValueError, match="shape"):
        fedavg([a, b])


def test_fedavg_rejects_empty():
    with pytest.raises(ValueError):
        fedavg([])


def test_check_compatible_counts_tensors():
    with pytest.raises(ValueError, match="expected 2"):
        check_compatible([np.zeros(1), np.zeros(1)], [np.zeros(1)])


@pytest.mark.parametrize("iid", [True, False])
def test_partition_covers_every_sample_once(iid):
    labels = np.array([0] * 70 + [1] * 30)
    parts = partition_indices(labels, num_clients=4, iid=iid, seed=1)
    combined = np.concatenate(parts)
    assert len(parts) == 4
    assert sorted(combined.tolist()) == list(range(100))


def test_non_iid_partition_is_label_skewed():
    labels = np.array([0] * 500 + [1] * 500)
    parts = partition_indices(labels, num_clients=5, iid=False, alpha=0.1, seed=0)
    ratios = [labels[p].mean() for p in parts if len(p)]
    assert max(ratios) - min(ratios) > 0.5
