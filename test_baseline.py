from baseline import always_home_baseline


def test_always_home_baseline():
    actual = ["H", "D", "A", "H"]

    predictions = always_home_baseline(actual)

    assert predictions == ["H", "H", "H", "H"]
    assert len(predictions) == len(actual)