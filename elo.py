"""Elo ratings for Premier League matches.

`compute_elo` walks through the matches in date order and returns, for every
match, the ratings of both teams *before* kickoff. A rating is only updated
after its match has been recorded, so no result ever leaks into its own row.

Model (a football-adapted Elo, in the style of eloratings.net):
  * Expected score of the home side: E = 1 / (1 + 10 ** (-(R_home + home_adv - R_away) / 400)).
  * Actual score: 1 for a win, 0.5 for a draw, 0 for a loss.
  * Update: R += K * G * (S - E), where G grows with the goal difference
    (1 for a 1-goal win, 1.5 for 2 goals, (11 + gd) / 8 for 3 or more).
  * Each new season, every team that played in the previous season is pulled
    `regress` of the way back towards the league mean (squad turnover).
  * A team that was not in the previous season (promoted) starts at `newcomer`,
    below the mean. In the very first season everyone starts at `base`.
"""

from __future__ import annotations

import pandas as pd

BASE_RATING = 1500.0
DEFAULT_K = 20.0
DEFAULT_HOME_ADV = 60.0
DEFAULT_REGRESS = 0.25
DEFAULT_NEWCOMER = 1400.0

ELO_COLUMNS = ["elo_home", "elo_away", "elo_diff", "elo_exp_home"]


def season_of(date: pd.Timestamp) -> int:
    """Season label (the year it starts in). Premier League seasons run Aug-May,
    and the 2019/20 season finished in July 2020, so August starts a new season."""
    return date.year if date.month >= 8 else date.year - 1


def _goal_multiplier(goal_diff: float) -> float:
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def compute_elo(
    matches: pd.DataFrame,
    k: float = DEFAULT_K,
    home_adv: float = DEFAULT_HOME_ADV,
    regress: float = DEFAULT_REGRESS,
    newcomer: float = DEFAULT_NEWCOMER,
    base: float = BASE_RATING,
) -> pd.DataFrame:
    """Pre-match Elo ratings for every match.

    `matches` needs the columns Date (anything pandas can parse as a date),
    HomeTeam, AwayTeam, FTHG and FTAG, with a unique index. The result has the same index and row order as
    `matches` and the columns elo_home, elo_away, elo_diff (home - away) and
    elo_exp_home (the home side's expected score, including home advantage).
    """
    dates = pd.to_datetime(matches["Date"])
    order = dates.sort_values(kind="stable").index
    ordered = matches.loc[order].assign(Date=dates.loc[order])

    ratings: dict[str, float] = {}
    active: set[str] = set()
    current_season: int | None = None
    first_season: int | None = None

    elo_home, elo_away, elo_exp = [], [], []

    for date, home, away, hg, ag in zip(
        ordered["Date"],
        ordered["HomeTeam"],
        ordered["AwayTeam"],
        ordered["FTHG"],
        ordered["FTAG"],
    ):
        season = season_of(date)
        if season != current_season:
            if current_season is None:
                first_season = season
            else:
                # Season rollover: keep only last season's teams, pulled towards the mean.
                ratings = {t: ratings[t] + regress * (base - ratings[t]) for t in active}
            active = set()
            current_season = season

        start = base if season == first_season else newcomer
        r_home = ratings.setdefault(home, start)
        r_away = ratings.setdefault(away, start)

        expected = 1.0 / (1.0 + 10.0 ** (-(r_home + home_adv - r_away) / 400.0))
        elo_home.append(r_home)
        elo_away.append(r_away)
        elo_exp.append(expected)

        actual = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = k * _goal_multiplier(hg - ag) * (actual - expected)
        ratings[home] = r_home + delta
        ratings[away] = r_away - delta
        active.update((home, away))

    out = pd.DataFrame(
        {
            "elo_home": elo_home,
            "elo_away": elo_away,
            "elo_exp_home": elo_exp,
        },
        index=order,
    ).loc[matches.index]
    out["elo_diff"] = out["elo_home"] - out["elo_away"]
    return out[ELO_COLUMNS]
