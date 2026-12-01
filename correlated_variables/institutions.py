"""Institutions / football-culture covariates on top of the boost-fix framework (sheet 05, "just for fun" part).

New team-minus-opponent differences (raw values: data/team_year_institutions.csv, built by data/build_institutions.py):
  VoiceAccDiff, RuleOfLawDiff, CorruptionDiff, GovEffectDiff     World Bank WGI, year before the Euro
  PolyarchyDiff                                                  V-Dem electoral democracy, year before the Euro
  DemStockDiff                                                   democracy stock (1900.., 1 % depreciation) / 10
  LogRegPlayersDiff, LogClubsDiff                                FIFA Big Count 2006, log per capita
  FootballShareDiff                                              Google-Trends football share of 4 sports, x10

Recipes (same nested protocol as everything else: euro_holdout.run_holdout, inner LOTO search, no leakage):
  GLM|base+<v>          plain Poisson GLM on the six base covariates + one new variable (or a group)
  pen|<Lasso,...>|All9  penalised Poisson GLM on base + all nine (penalty chosen by grouped CV inside training)
  <CatBoost,XGBoost>|base+<v>|none           booster on base + new variable(s)
  <CatBoost,XGBoost>|GLMscore[<v>]+GS|none   booster on (GLM linear predictor with base + v) and GroupStage --
                                             the best "dimension reduction" view of the boost-fix study
"""
from pathlib import Path

import numpy as np
import pandas as pd

import boost_fix as bf
import euro_common as ec

BASE = ec.FEATS_BASE
RAW = {"VoiceAcc": "VoiceAccDiff", "RuleOfLaw": "RuleOfLawDiff", "CorruptionCtrl": "CorruptionDiff",
       "GovEffect": "GovEffectDiff", "Polyarchy": "PolyarchyDiff", "DemStock": "DemStockDiff",
       "LogReg": "LogRegPlayersDiff", "LogClubs": "LogClubsDiff", "FootballShare": "FootballShareDiff"}
NEW = list(RAW.values())
GROUPS = {"Institutions": NEW[:6], "FootballCulture": NEW[6:], "All9": NEW}
LABEL = {"VoiceAccDiff": "Voice & accountability", "RuleOfLawDiff": "Rule of law",
         "CorruptionDiff": "Control of corruption", "GovEffectDiff": "Government effectiveness",
         "PolyarchyDiff": "Electoral democracy (V-Dem)", "DemStockDiff": "Democracy stock",
         "LogRegPlayersDiff": "Registered players p.c.", "LogClubsDiff": "Clubs p.c.",
         "FootballShareDiff": "Football search share", "Institutions": "All 6 institutions",
         "FootballCulture": "All 3 football culture", "All9": "All 9 new"}


def load_inst(root, cache=True):
    root = Path(root)
    f = root / "data" / "cache" / "inst_data.pkl"
    if cache and f.exists():
        return pd.read_pickle(f)
    d = bf.load_full(root)
    t = pd.read_csv(root / "data" / "team_year_institutions.csv")
    t["LogReg"], t["LogClubs"] = np.log(t.RegPer1000), np.log(t.ClubsPer100k)
    t["DemStock"] = t.DemStock / 10
    t["FootballShare"] = t.FootballShare * 10
    cols = list(RAW)
    n = len(d)
    d = (d.merge(t[["Team", "Year", *cols]], on=["Team", "Year"], how="left", validate="m:1")
          .merge(t[["Team", "Year", *cols]].rename(columns={"Team": "Opponent", **{c: c + "_opp" for c in cols}}),
                 on=["Opponent", "Year"], how="left", validate="m:1"))
    assert len(d) == n and d[[*cols, *[c + "_opp" for c in cols]]].notna().all().all()
    for c, dn in RAW.items():
        d[dn] = d[c] - d[c + "_opp"]
    # mirror rows must be exact negatives (same check as for the host join)
    m = d.sort_values(["match_id", "side"])
    for dn in NEW:
        v = m[dn].to_numpy().reshape(-1, 2)
        assert np.allclose(v[:, 0], -v[:, 1]), dn
    if cache:
        d.to_pickle(f)
    return d


def v_glmscore_with(extra):
    """GLM linear predictor with base + extra (fitted on tr) and GroupStage as the two booster inputs."""
    feats = [*BASE, *extra]

    def fit(tr):
        lp, _ = bf.glm_lp(tr, feats)

        def tf(df):
            df = df.copy()
            df["GLMScore"] = lp(df)
            return df
        return bf.FittedView(["GLMScore", "GroupStage"], tf)
    return fit


SETS = {**{v: [v] for v in NEW}, **GROUPS}
BOOSTERS = ["CatBoost", "XGBoost"]

# register views and references in the boost-fix catalogue (so bf.build / bf.Recipe pick them up)
for k, cols in SETS.items():
    bf.VIEWS[f"base+{k}"] = bf.v_select([*BASE, *cols])
    bf.VIEWS[f"GLMscore[{k}]+GS"] = v_glmscore_with(cols)
bf.VIEWS["base-GDP+Institutions"] = bf.v_select([*[f for f in BASE if f != "GDP"], *GROUPS["Institutions"]])
bf.REFS.update({
    "pen|Ridge (Poisson)|All9": (ec.fit_glmnet(0.0), [*BASE, *NEW]),
    "pen|Lasso (Poisson)|All9": (ec.fit_glmnet(1.0), [*BASE, *NEW]),
    "pen|Elastic net (Poisson)|All9": (ec.fit_glmnet(0.5), [*BASE, *NEW]),
})


def names():
    out = [*[f"GLM|base+{k}|none" for k in SETS], "GLM|base-GDP+Institutions|none",
           "pen|Ridge (Poisson)|All9", "pen|Lasso (Poisson)|All9", "pen|Elastic net (Poisson)|All9"]
    for l in BOOSTERS:
        out += [f"{l}|base+{k}|none" for k in SETS]
        out += [f"{l}|GLMscore[{k}]+GS|none" for k in SETS]
    return out


def cache_path(root, name):
    return bf.cache_path(root, name).parent.parent / "inst" / bf.cache_path(root, name).name
