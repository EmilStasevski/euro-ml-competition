"""
Google search share for football -> new predictor GoogleDiff.

Idea
----
Google Trends "interest by region" tells, for every country, which share of ALL
Google searches in that country went to a topic (scaled so that the top country
of the request = 100). We use the language-independent topic
"Association football" (/m/02vx4), so a German search for "Fußball" counts the same
as an English search for "football".

For every Euro we take the 12 months BEFORE the tournament starts (no leakage).
Google Trends data begin on 2004-01-01, so for Euro 2004 the window is shorter.

Because every request is scaled by its own maximum country, the raw numbers
are not comparable across years. We therefore use the log ratio

    GoogleDiff = log(share_team) - log(share_opponent)

in which the unknown per-year scaling factor cancels out. It also matches the
other covariates: one number per row, Team - Opponent, mirror sign on the
opponent row.

England / Scotland / Wales / Northern Ireland are not countries in Google
Trends, only regions of the United Kingdom. We fetch the UK regions as well and
rescale them so that their population-weighted average equals the UK value.

Run from the project root:
    uv run python data-engineering/google_football_share.py
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from pytrends.request import TrendReq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_FILE = DATA / "google_trends_football_raw.csv"  # cache, so Google is asked only once

TOPIC = "/m/02vx4"  # Google Knowledge Graph id of "Association football"

# first match day of every tournament (Euro 2020 was played in 2021)
EURO_START = {
    2004: "2004-06-12",
    2008: "2008-06-07",
    2012: "2012-06-08",
    2016: "2016-06-10",
    2020: "2021-06-11",
    2024: "2024-06-14",
}

# names in our data -> names in Google Trends
GOOGLE_NAME = {
    "Czech Republic": "Czechia",
    "Turkey": "Türkiye",
}
UK_NATIONS = ["England", "Scotland", "Wales", "Northern Ireland"]

# rough population in millions (2011 census), only used as weights for the UK split
UK_POP = {"England": 53.0, "Scotland": 5.3, "Wales": 3.1, "Northern Ireland": 1.8}


def time_window(year):
    """12 months before the first match, but not before 2004-01-01."""
    end = pd.Timestamp(EURO_START[year]) - pd.Timedelta(days=1)
    start = max(end - pd.DateOffset(years=1) + pd.Timedelta(days=1), pd.Timestamp("2004-01-01"))
    return f"{start:%Y-%m-%d} {end:%Y-%m-%d}"


def ask_google(timeframe, geo, resolution, tries=5):
    """One Google Trends request with a simple retry (Google answers 429 when asked too fast).

    A new TrendReq object for every request: pytrends keeps the geo of the previous
    request when geo="" is passed, so re-using one object mixes up world and UK requests.
    """
    for k in range(tries):
        try:
            pytrends = TrendReq(hl="en-US", tz=0)
            pytrends.build_payload([TOPIC], timeframe=timeframe, geo=geo)
            df = pytrends.interest_by_region(resolution=resolution, inc_low_vol=True)
            if resolution == "COUNTRY":
                assert len(df) > 100, "world request returned too few countries"
            return df.iloc[:, 0]
        except Exception as e:  # noqa: BLE001
            wait = 30 * (k + 1)
            print(f"  request failed ({e}); waiting {wait}s")
            time.sleep(wait)
    raise RuntimeError("Google Trends did not answer")


def download_raw():
    """Return a long table: Year, place, level ('country' or 'uk_region'), score."""
    rows = []
    for year in EURO_START:
        tf = time_window(year)
        print(year, tf)

        world = ask_google(tf, geo="", resolution="COUNTRY")
        for place, score in world.items():
            rows.append({"Year": year, "timeframe": tf, "place": place, "level": "country", "score": score})
        time.sleep(5)

        uk = ask_google(tf, geo="GB", resolution="REGION")
        for place, score in uk.items():
            rows.append({"Year": year, "timeframe": tf, "place": place, "level": "uk_region", "score": score})
        time.sleep(5)
    return pd.DataFrame(rows)


def team_share(raw, teams):
    """Football search share for every (Year, Team)."""
    out = []
    for year in EURO_START:
        world = raw[(raw.Year == year) & (raw.level == "country")].set_index("place").score
        uk = raw[(raw.Year == year) & (raw.level == "uk_region")].set_index("place").score

        # UK nations: rescale the regional values to the country scale
        uk_mean = sum(UK_POP[n] * uk[n] for n in UK_NATIONS) / sum(UK_POP.values())
        for team in teams:
            if team in UK_NATIONS:
                share = world["United Kingdom"] * uk[team] / uk_mean
            else:
                share = world[GOOGLE_NAME.get(team, team)]
            out.append({"Year": year, "Team": team, "GoogleShare": float(share)})
    return pd.DataFrame(out)


def add_google_diff(d, share):
    d = d.merge(share, on=["Year", "Team"], how="left")
    d = d.merge(share.rename(columns={"Team": "Opponent", "GoogleShare": "GoogleShareOpp"}),
                on=["Year", "Opponent"], how="left")
    # log ratio; max(., 1) guards against a 0 for very low search volume
    d["GoogleDiff"] = np.log(np.maximum(d.GoogleShare, 1)) - np.log(np.maximum(d.GoogleShareOpp, 1))
    assert d.GoogleDiff.notna().all(), "a team has no Google value"
    return d.drop(columns=["GoogleShare", "GoogleShareOpp"])


if __name__ == "__main__":
    train = pd.read_csv(DATA / "EuroTraining_Final.csv")
    test = pd.read_csv(DATA / "EuroTest_Final.csv")
    teams = sorted(set(train.Team) | set(test.Team))

    if RAW_FILE.exists():
        raw = pd.read_csv(RAW_FILE, keep_default_na=False)  # "NA" = Namibia, not missing
    else:
        raw = download_raw()
        raw.to_csv(RAW_FILE, index=False)

    share = team_share(raw, teams)
    share.to_csv(DATA / "google_football_share.csv", index=False)

    add_google_diff(train, share).to_csv(DATA / "EuroTraining_Final_Google.csv", index=False)
    add_google_diff(test, share).to_csv(DATA / "EuroTest_Final_Google.csv", index=False)

    print(share.pivot(index="Team", columns="Year", values="GoogleShare").round(1))
    print("written: EuroTraining_Final_Google.csv, EuroTest_Final_Google.csv")
