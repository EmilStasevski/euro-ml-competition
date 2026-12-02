# Predicting goals at the UEFA European Championship

Case Studies / Fallstudien II, TU Dortmund.

How well can statistical and machine-learning methods predict **the number of goals a team
scores in a Euro match**? The data cover all 246 matches of the six Euros 2004–2024. Every
match is stored as two rows, one per team, so there are 492 rows. All covariates are
differences *team − opponent*.

**Research questions**

1. How accurately can machine-learning models predict the number of goals scored by a team?
2. Which prediction method performs best on unseen tournament data?
3. Can additional features, such as Elo ratings and host advantage, improve predictive performance?

**Approach**

- **Models:**
  - constant mean (benchmark);
  - Poisson GLM;
  - ridge, lasso and elastic-net Poisson GLMs;
  - random forest, gradient boosting, XGBoost and CatBoost.
  - Every model is run with default settings and, where it has tuning parameters, also tuned.
- **Honest evaluation (nested leave-one-tournament-out):**
  - Each Euro is held out once.
  - Tuning uses leave-one-tournament-out on the other five Euros only.
  - The chosen setting is refitted on those five Euros and then predicts the held-out one.
- **Metrics:** MAE, RMSE, Poisson deviance and R², all computed on the 246 pooled
  out-of-tournament matches.
- **Uncertainty:** 95 % intervals from a paired bootstrap over matches (both rows of a match
  are drawn together).

**Main result**

- Penalised Poisson regression is best:
  - Ridge, lasso and elastic net are statistically tied.
  - The **lasso** is chosen because it is the sparsest of the three.
  - Lasso MAE is 0.819 goals, against 0.870 for the constant mean.
  - Lasso deviance is 1.049, against 1.171 for the constant mean.
- Tuned gradient boosting is not detectably worse. The other tree models are.
- Default tree models overfit badly and do worse than the constant mean.
- Elo is a strong predictor on its own. On top of the course covariates, none of the new
  variables gives a significant improvement.

## Repository layout

| Path | Content |
|:--|:--|
| `data/` | course data (`EuroTraining*.csv`, `EuroTest*.csv`); `*_Final_Google.csv` = final data with all new variables |
| `data-engineering/google_football_share.py` | downloads Google Trends and builds `GoogleDiff` (the only script) |
| `data-engineering/newdata_age.txt` | R code for `AgeScoreDiff` |
| `data-engineering/export_team_ages.R` | writes `data/team_ages.csv` (mean squad ages), used to re-estimate the optimal age inside each fold |
| `data-engineering/new_variables_test.ipynb` | tests the four new variables with un-tuned models |
| `data-exploration/data_exploration.ipynb` | descriptive analysis |
| `models/models.ipynb` | all models with default settings, honest vs apparent error |
| `tuning-models/tuning_models.ipynb` | nested tuning of trees and elastic net |
| `tuning-models/catboost_rescue.ipynb` | five attempts to make CatBoost competitive |
| `winner-model/winner_model.ipynb` | comparison of all models, paired bootstrap, the lasso in detail |
| `figures/` | every figure, file name prefixed by its notebook |
| `tables/` | every table as `.csv` and as LaTeX (`\input{tables/<name>.tex}`, needs `booktabs`) |
| `data-engineering/build_extended_dataset.ipynb` | builds the host-distance, squad-age and Elo covariates (`data/EuroTraining_Final.csv`, `data/EuroTest_Final.csv`) |
| `correlated_variables/` | side study: institution and football-culture variables (correlate with GDP, no gain); not reproducible from this repository |
| `Dockerfile`, `run_all.sh` | rerun the whole analysis in one command (see below) |

R² is exported in separate tables and is not used in the plots:
- `models_default_r2`
- `tuning_r2_default_vs_tuned`
- `winner_r2_all_models`
- `catboost_rescue_r2`

Robustness checks (`winner_model.ipynb`, section 4.6c): `winner_rq3_feature_sets` (lasso/ridge with course covariates only vs all nine, and with the optimal age estimated per fold), conditional Pearson dispersion and within-match residual correlation. Per-year CatBoost vs lasso: `winner_per_year_catboost_vs_lasso`.

## How to run

### With Docker (R 4.6.2 + Python 3.13, everything in one command)

```bash
docker build -t euro-ml .
docker run --rm -v "$PWD":/app euro-ml      # runs run_all.sh: R squad ages, then all notebooks in order
```

Results are written into the mounted folder (`figures/`, `tables/`, executed notebooks). Without
Docker, `JUPYTER="uv run jupyter" bash run_all.sh` does the same with a local R. Not included: the
`build_extended_dataset.ipynb` notebook (it downloads external data and geocodes live with Nominatim;
its output `data/EuroTraining_Final.csv` is cached; run it from the repository with `uv run jupyter lab`) and `correlated_variables/` (needs helper
modules that are not in the repository).

### With uv

```bash
uv sync                                    # Python 3.13, see pyproject.toml / uv.lock
uv run python data-engineering/google_football_share.py   # only needed to refresh Google data (cached)
export OMP_NUM_THREADS=4                   # avoids thread oversubscription in glum
# run notebooks in this order
uv run jupyter nbconvert --to notebook --execute --inplace data-exploration/data_exploration.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace data-engineering/new_variables_test.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace models/models.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace tuning-models/tuning_models.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace tuning-models/catboost_rescue.ipynb   # ~10 min
uv run jupyter nbconvert --to notebook --execute --inplace winner-model/winner_model.ipynb
```

`winner_model.ipynb` reads the prediction files written by `models` and `tuning_models`. The report
(LaTeX) uses `figures/` and `tables/` directly.

## Covariates

### Course covariates

| Variable | Meaning |
|:--|:--|
| `GroupStage` | 1 = group-stage match, 0 = knock-out match |
| `GDP` | GDP of the country, log ratio team / opponent |
| `MarketValue` | cumulative market value of the squad, log ratio team / opponent |
| `FifaRank` | difference in FIFA rank before the tournament (negative = better team) |
| `UefaPoints` | difference in UEFA coefficient points before the tournament |
| `CLPlayers` | difference in the number of players in the UEFA Champions League semi-finals before the tournament |

Raw market values and GDP can't be compared across years: market values have risen sharply
since 2008, and GDP grows from year to year. Both are therefore log-transformed before the
difference is taken, which gives the log of the ratio and removes the yearly level:

$$\text{MarketValue} = \log \text{MV}_{\text{team}} - \log \text{MV}_{\text{opp}} = \log\frac{\text{MV}_{\text{team}}}{\text{MV}_{\text{opp}}}$$

### New variables

**`EloDiff`: Elo rating difference.** Ratings are computed from all men's internationals
since 1872 ([martj42/international_results](https://github.com/martj42/international_results)),
using the World Football Elo scheme. Every team starts at 1500. After a match between A and B,
team A's rating changes by

$$\Delta R_A = K\,G\,(W - W_e), \qquad W_e = \frac{1}{1 + 10^{-(R_A - R_B + h)/400}}$$

and team B's by $-\Delta R_A$. The terms are:
- $W \in \{0, \tfrac12, 1\}$ is the result and $W_e$ the expected result.
- $h = 100$ is a home bonus for non-neutral venues.
- $K$ is a weight by competition:

  | Competition | $K$ |
  |:--|:--|
  | World Cup | 60 |
  | continental finals | 50 |
  | qualifiers, Nations League | 40 |
  | other tournaments | 30 |
  | friendlies | 20 |

- $G$ is a goal-difference multiplier: 1 for a margin of at most 1, 1.5 for a margin of 2,
  and $(11+N)/8$ for a margin $N \ge 3$.

The variable uses the ratings on the day before the tournament, so the tournament's own
matches are never used:

$$\text{EloDiff} = \frac{R_{\text{team}} - R_{\text{opp}}}{100}$$

**`HostDifference_1000`: geographical home advantage.** $D$ is the distance from a team's
capital to the match city:

$$D_{\text{team}} = d(\text{Capital}_{\text{team}}, \text{HostCity}), \qquad D_{\text{opp}} = d(\text{Capital}_{\text{opp}}, \text{HostCity})$$

$$\text{HostDifference} = D_{\text{opp}} - D_{\text{team}}$$

The covariate `HostDifference_1000` is `HostDifference` divided by 1000, i.e. measured in 1000 km.

A positive value means the opponent travels farther, which is an advantage for the team. A
negative value means the team travels farther. Dividing by 1000 puts the variable on a scale
that suits the regression models.

**`AgeScoreDiff`: squad age relative to the optimal age.**
- $A$ is the mean squad age, from the squad lists in
  [guyabel/chord-uefa-ec](https://github.com/guyabel/chord-uefa-ec).
- A Poisson regression is fitted to the 2004–2020 training data. Besides the course
  covariates, it uses $A_{\text{team}} - A_{\text{opp}}$ and $A_{\text{team}}^2 - A_{\text{opp}}^2$,
  so the effect of age is quadratic:

$$f(A) = \beta_1 A + \beta_2 A^2$$

- Setting $f'(A) = \beta_1 + 2\beta_2 A = 0$ gives the estimated optimal age (a maximum when
  $\hat\beta_2 < 0$):

$$\hat A_0 = -\frac{\hat\beta_1}{2\hat\beta_2}$$

- The covariate is the difference of the two squads' squared distances to the optimal age:

$$\text{AgeScoreDiff} = (A_{\text{opp}} - \hat A_0)^2 - (A_{\text{team}} - \hat A_0)^2$$

A positive value means the team's squad is closer to the optimal age than the opponent's.

**`GoogleDiff`: Google search share for football.**
- `google_football_share.py` queries Google Trends via `pytrends`, for the topic
  *Association football* (`/m/02vx4`), at country level.
- The window is the 12 months before each tournament starts.
- The result is each country's share of searches, scaled 0–100 relative to the country with
  the highest share.
- Google reports the United Kingdom as one country. The four home nations are therefore
  rescaled from the regional values $g_k$ within Great Britain, using population weights
  $w_k$:

$$s_k = s_{\text{UK}} \cdot \frac{g_k}{\bar g}, \qquad \bar g = \frac{\sum_k w_k g_k}{\sum_k w_k}$$

$$\text{GoogleDiff} = \log \max(s_{\text{team}}, 1) - \log \max(s_{\text{opp}}, 1)$$

The log ratio cancels each request's own 0–100 scaling. The floor at 1 avoids $\log 0$.

## Metrics

$$\text{MAE} = \frac1n\sum|y_i-\hat\mu_i|, \quad \text{RMSE} = \sqrt{\frac1n\sum(y_i-\hat\mu_i)^2}, \quad
D = \frac1n\sum 2\Big[y_i\log\frac{y_i}{\hat\mu_i} - (y_i-\hat\mu_i)\Big], \quad
R^2 = 1 - \frac{\sum(y_i-\hat\mu_i)^2}{\sum(y_i-\bar y)^2}$$

- Lower is better for MAE, RMSE and deviance; higher is better for R².
- An R² of 0 means no better than predicting the overall mean; a negative R² means worse
  than that.
