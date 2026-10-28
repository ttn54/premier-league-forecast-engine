import pandas as pd

BASE_RATING = 1500.0


def season_of(date):
    # seasons start in august (2019/20 ran into july 2020)
    return date.year if date.month >= 8 else date.year - 1


def goal_multiplier(goal_diff):
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def compute_elo(matches, k=20.0, home_adv=60.0, regress=0.25, newcomer=1400.0, base=BASE_RATING):
    """Elo ratings before each match, same index and order as `matches`.

    Needs Date, HomeTeam, AwayTeam, FTHG, FTAG. Ratings are read before a match
    and updated after it, so a result never ends up in its own row. Each new
    season teams get pulled back toward the mean, and promoted teams start at
    `newcomer`.
    """
    dates = pd.to_datetime(matches["Date"])
    order = dates.sort_values(kind="stable").index
    ordered = matches.loc[order].assign(Date=dates.loc[order])

    ratings = {}
    active = set()
    season = None
    first_season = None
    rows = []

    for date, home, away, hg, ag in zip(
        ordered["Date"], ordered["HomeTeam"], ordered["AwayTeam"], ordered["FTHG"], ordered["FTAG"]
    ):
        s = season_of(date)
        if s != season:
            if season is None:
                first_season = s
            else:
                # new season: shrink last season's teams toward the mean, drop the rest
                ratings = {t: ratings[t] + regress * (base - ratings[t]) for t in active}
            active = set()
            season = s

        start = base if s == first_season else newcomer
        r_home = ratings.setdefault(home, start)
        r_away = ratings.setdefault(away, start)

        exp_home = 1.0 / (1.0 + 10.0 ** (-(r_home + home_adv - r_away) / 400.0))
        rows.append((r_home, r_away, exp_home))

        score = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        change = k * goal_multiplier(hg - ag) * (score - exp_home)
        ratings[home] = r_home + change
        ratings[away] = r_away - change
        active.update((home, away))

    out = pd.DataFrame(rows, columns=["elo_home", "elo_away", "elo_exp_home"], index=order)
    out = out.loc[matches.index]
    out["elo_diff"] = out["elo_home"] - out["elo_away"]
    return out[["elo_home", "elo_away", "elo_diff", "elo_exp_home"]]
