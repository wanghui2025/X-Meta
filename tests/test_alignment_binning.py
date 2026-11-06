"""Teacher token IDs must retain the MAE pretraining vocabulary."""

import numpy as np
import pandas as pd
import pytest
import torch

from gutclip.data.precomputed_chunk_dataset import PrecomputedChunkDataset, _digitize_row
from gutclip.data.unlabeled_dataset import XMetaBinningDataset


@pytest.mark.parametrize("per_feature", [False, True])
def test_zero_threshold_and_bin_boundaries(per_feature):
    threshold = np.float32(1e-6)
    values = np.array([
        0, np.nextafter(threshold, np.float32(0)), threshold,
        np.nextafter(threshold, np.float32(1)), 0.005, 0.01,
        0.05, 0.1, 0.2, 1.0, 2.0,
    ], dtype=np.float32)
    edges = np.array([0, 0.01, 0.1, 1.0], dtype=np.float32)
    if per_feature:
        edges = np.tile(edges, (len(values), 1))
    tokens = _digitize_row(values, edges)
    np.testing.assert_array_equal(tokens, [0, 0, 0, 1, 1, 2, 2, 3, 3, 3, 3])
    assert tokens.dtype == np.int64


def test_nonzero_below_first_edge_and_feature_specific_bins():
    values = np.array([0, 5e-7, 0.0001, 0.05, 0.05], dtype=np.float32)
    edges = np.array([
        [-1, -0.5, -0.1, 1], [-1, -0.5, -0.1, 1],
        [0.001, 0.01, 0.1, 1], [0, 0.01, 0.1, 1], [0, 0.1, 0.2, 1],
    ], dtype=np.float32)
    np.testing.assert_array_equal(_digitize_row(values, edges), [0, 0, 1, 2, 1])


def test_alignment_dataset_matches_mae_pretraining(tmp_path):
    edges = np.array([0, 0.01, 0.1, 1.0], dtype=np.float32)
    # Include an all-zero row and low positive values to expose zero/bin conflation.
    rows = np.array([[0, 0.005, 0.05, 0.2], [0, 0, 0, 0],
                     [5e-7, 2e-6, 0.01, 2.0]], dtype=np.float32)
    frame = pd.DataFrame(rows, columns=['a', 'b', 'c', 'd'])
    frame.insert(0, 'sample_id', ['s0', 's1', 's2'])
    feature_path, edges_path = tmp_path / 'abundance.csv', tmp_path / 'edges.npy'
    frame.to_csv(feature_path, index=False)
    np.save(edges_path, edges)
    chunks = tmp_path / 'chunks'
    chunks.mkdir()
    for sid in frame.sample_id:
        torch.save(torch.ones(2, 6), chunks / f'{sid}.pt')
    mae = XMetaBinningDataset(str(feature_path), str(edges_path))
    alignment = PrecomputedChunkDataset(
        str(chunks), feature_path=str(feature_path), bin_edges_path=str(edges_path),
    )
    batch = alignment.collate_fn([alignment[i] for i in range(len(alignment))])
    expected = torch.stack([mae[i] for i in range(len(mae))])
    assert torch.equal(batch['mae_tokens'], expected)
    assert expected[0].tolist() == [0, 1, 2, 3]
    assert batch['mae_tokens'].dtype == torch.long
