# Can a model improve the NBA draft’s top ten?

[Watch the documentary](https://youtu.be/dhoWNcC1edQ) · [Player predictions](results/predictions.csv) · [Yearly results](results/metrics.csv)

In 2017, moving Donovan Mitchell and Bam Adebayo into the top ten in place of Lauri Markkanen and Frank Ntilikina would have added **47.3 Win Shares** over the next five seasons. Those were the only two changes a ranking built from 75% actual draft order and 25% model score made to the group.

I tested that approach across the 2017–2021 NBA drafts. The blended top ten gained **133.1 Win Shares (+18.5%)** across five classes. The model on its own gained 28.4, with losses in 2020 and 2021.

![Top-ten gains relative to NBA selections. The blended ranking gained 47.3, 28.5, 10.1, 21.5 and 25.7 Win Shares in successive years.](assets/top-ten.png)

## What counts as a win?

For each class, I selected ten players under each ranking and added their regular-season Win Shares (WS) over the next five NBA seasons. I also measured how often a ranking correctly ordered two players from the same draft and repeated that test with Value Over Replacement Player (VORP).

| Ranking | Top-ten WS | Top-ten VORP | WS pair accuracy | VORP pair accuracy |
|---|---:|---:|---:|---:|
| NBA draft order | 718.5 | 198.7 | 67.11% | 57.26% |
| Model alone | 746.9 | 234.2 | 64.41% | **61.18%** |
| Draft order + model | **851.6** | **281.6** | **68.33%** | 59.05% |

The model alone picked productive top tens but lost to NBA order on full-class WS accuracy. The choice of outcome matters too. For VORP, the model alone ranked pairs best.

## How the ranking works

1. **Build a draft-day dataset.** I matched 1,079 picks from 2004–2021 to NBA outcomes. The 84 predictors include physical measurements, age, per-40-minute stats, class-relative performance and college development. Of 65,645 college player-seasons, the name and year match linked 634 prospects to college records. Of those, 441 had multiple seasons.
2. **Respect the five-year window.** To score 2017, I trained through 2012. For each later draft I advanced the cutoff one year. Median imputation, missingness indicators and scaling were fit on training rows only. Class medians use the full set of drafted players in that year.
3. **Estimate production and upside.** Nine ridge regressions combine three regularization strengths with three targets (WS, transformed WS and within-class percentile). Three logistic regressions estimate the chance of reaching at least the 80th percentile in WS. I averaged the two components’ rank scores equally.
4. **Compare rankings.** The standalone score excludes pick number. The hybrid uses 75% of the actual draft-order percentile and 25% of that standalone score. Higher scores rank first.

## Reproduce the results

Use Python 3.12. The saved predictions are enough to recalculate all 25 rows of metrics, run the tests and redraw the chart.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
python chart.py
```

To train from scratch, follow the [input guide](data/README.md), then run `python train.py`. It writes to `generated/` and checks all 300 predictions and 25 summary rows against the original experiment.

## Reading the results

- **Scope.** This is a retrospective comparison of players who were drafted. The full pick order becomes available after the draft. The hybrid measures how useful the model was alongside that information. It cannot tell a team who will still be available at its pick.
- **Uncertainty.** Five classes provide limited evidence. Earlier model experiments used overlapping years, so these results are exploratory. Players faced different opportunities, injuries and team contexts.
- **Scoring.** The original experiment dropped exact outcome ties, gave half credit for prediction ties and pooled 8,718 WS pairs and 8,620 VORP pairs. Floating-point sums can break apparent ties. Rounding outcomes to one decimal changes WS accuracy to 67.15%, 64.42% and 68.36% respectively. The top-ten totals stay the same.
- **Coverage.** Missing NBA outcomes count as zero. Unmatched college histories are imputed. Name changes and limited college coverage can leave genuine matches out.

Jed Cain · [GitHub](https://github.com/jedcain1-cmd) · [LinkedIn](https://linkedin.com/in/jed-cain-3a3b39432)
