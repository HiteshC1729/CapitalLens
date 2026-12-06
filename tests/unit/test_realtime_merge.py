from __future__ import annotations

import random
from datetime import date, timedelta

import pytest

from capitallens.ingestion.vintages import chunk_vintages, merge_realtime_chunks, values_as_of
from tests.vintage_sim import simulate, true_intervals, value_at

D0 = date(2024, 1, 1)


def random_truth(rng: random.Random, n_vintages: int) -> dict:
    truth = {}
    for k in range(12):
        start = D0 + timedelta(days=rng.randrange(0, n_vintages - 1))
        hist = [(f"{rng.uniform(1, 9):.2f}", start)]
        for _ in range(rng.randrange(0, 4)):
            hist.append(
                (f"{rng.uniform(1, 9):.2f}", hist[-1][1] + timedelta(days=rng.randrange(1, 15)))
            )
        # dedupe equal consecutive values
        hist = [h for i, h in enumerate(hist) if i == 0 or h[0] != hist[i - 1][0]]
        truth[D0 - timedelta(days=k)] = hist
    return truth


@pytest.mark.parametrize("seed", range(25))
def test_stitched_chunks_equal_unchunked_for_any_block_size(seed):
    rng = random.Random(seed)
    n = rng.randrange(20, 60)
    vintages = [D0 + timedelta(days=i) for i in range(n)]
    truth = random_truth(rng, n)
    whole = sorted(simulate(truth, vintages))
    size = rng.randrange(2, 12)
    blocks = chunk_vintages(vintages, size)
    merged = merge_realtime_chunks([simulate(truth, b) for b in blocks])
    assert sorted(merged) == whole


@pytest.mark.parametrize("seed", range(10))
def test_reconstruction_matches_truth_at_every_vintage(seed):
    rng = random.Random(100 + seed)
    n = 40
    vintages = [D0 + timedelta(days=i) for i in range(n)]
    truth = random_truth(rng, n)
    merged = merge_realtime_chunks([simulate(truth, b) for b in chunk_vintages(vintages, 7)])
    for v in vintages:
        expected = {p: value_at(h, v) for p, h in truth.items() if value_at(h, v) is not None}
        assert values_as_of(merged, v) == expected


def test_chunk_boundaries_do_not_split_an_unchanged_value():
    truth = {date(2023, 12, 31): [("5.00", D0)]}
    vintages = [D0 + timedelta(days=i) for i in range(10)]
    merged = merge_realtime_chunks([simulate(truth, b) for b in chunk_vintages(vintages, 3)])
    assert merged == [(date(2023, 12, 31), "5.00", D0, None)]


def test_chunk_vintages_is_prefix_stable():
    v = list(range(10))
    assert chunk_vintages(v, 4)[:2] == chunk_vintages(v + [10, 11], 4)[:2]


def test_true_intervals_helper_is_consistent():
    truth = {date(2024, 1, 1): [("1", D0), ("2", D0 + timedelta(days=5))]}
    assert true_intervals(truth)[0] == (date(2024, 1, 1), "1", D0, D0 + timedelta(days=4))
