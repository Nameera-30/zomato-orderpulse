import pandas as pd

from orderpulse.features.rolling import trailing_count


def _df(times: list[str], keys: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"restaurant_id": keys, "t": pd.to_datetime(times)})


def test_counts_only_the_past() -> None:
    df = _df(["2022-03-01 12:00", "2022-03-01 12:10", "2022-03-01 12:50"], ["A"] * 3)
    # 12:50 -> window [12:20, 12:50) is empty; 12:10 -> sees 12:00 only
    assert trailing_count(df, "restaurant_id", "t", "30min").tolist() == [0, 1, 0]


def test_future_row_never_changes_past_values() -> None:
    base = _df(["2022-03-01 12:00", "2022-03-01 12:10"], ["A", "A"])
    extended = pd.concat([base, _df(["2022-03-01 12:15"], ["A"])], ignore_index=True)
    before = trailing_count(base, "restaurant_id", "t", "30min").tolist()
    after = trailing_count(extended, "restaurant_id", "t", "30min").tolist()
    assert after[:2] == before


def test_groups_do_not_mix() -> None:
    df = _df(["2022-03-01 12:00", "2022-03-01 12:05"], ["A", "B"])
    assert trailing_count(df, "restaurant_id", "t", "30min").tolist() == [0, 0]