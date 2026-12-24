from gpu.splits import drop_every, make_splits

NAMES = [f"P{1180141 + i}.JPG" for i in range(128)]


def test_drop_every_removes_kth_items():
    assert drop_every(list(range(1, 11)), 5) == [1, 2, 3, 4, 6, 7, 8, 9]


def test_test_views_are_every_8th_of_sorted_names():
    splits = make_splits(reversed(NAMES))  # poradie vstupu nehrá rolu / the input order does not matter
    assert splits["test"] == NAMES[::8]
    assert len(splits["test"]) == 16


def test_subset_sizes_and_fractions():
    sizes = {k: len(v) for k, v in make_splits(NAMES)["train"].items()}
    assert sizes == {"1.0": 112, "0.9": 101, "0.8": 90, "0.7": 79,
                     "0.6": 68, "0.5": 57, "0.4": 46, "0.3": 35}


def test_subsets_are_nested_and_never_contain_test_views():
    splits = make_splits(NAMES)
    test = set(splits["test"])
    subsets = list(splits["train"].values())
    for bigger, smaller in zip(subsets, subsets[1:]):
        assert set(smaller) < set(bigger)
    assert all(not (set(s) & test) for s in subsets)


def test_deterministic():
    assert make_splits(NAMES) == make_splits(list(NAMES))
