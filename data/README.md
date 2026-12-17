# Training inputs

The public evaluation uses the two derived CSVs in `results/`. Retraining needs the original exports below. The exports are excluded from version control. Check redistribution terms before sharing source files.

Place these 16 files in `data/raw/`, or pass the directory to `python train.py --data PATH`.

| Input | Contents |
|---|---|
| archive.zip | NBA historical data with Advanced.csv and Draft Pick History.csv at the ZIP root. Keep this archive compressed. |
| draft_players.csv | Prospect measurements and pre-draft stats. The Year and Pick fields identify rows. See BASE in features.py for column names. |
| trank_data*.csv | Fourteen headerless Bart Torvik college exports for seasons ending 2008–2021. Keep one file per season. |

The unsuffixed college file is 2019. Suffixes (1) through (11) correspond to 2008–2018, (12) to 2020 and (13) to 2021. Column 31 supplies the season and column 32 the player ID, both zero-indexed. The match requires a unique normalized name in the draft year, then uses the ID to find earlier seasons.

On macOS, verify the original files from the project root with `(cd data/raw && shasum -a 256 -c ../checksums.txt)`. The hashes identify the exact source versions. Updated exports may change the results.

## Output fields

- **NBA** is negative pick number. **expected** is the mean production rank. **high_value_probability** is the mean logistic prediction. **upside** is its percentile. **final** is the standalone score and **hybrid** incorporates draft order.
- **ws** and **vorp** are five-season totals. A traded player’s aggregate row takes priority over team rows.
- **wins** and **pairs** are correct and eligible WS comparisons. The **vorp_** fields use VORP. **true_top10_hits** counts the selected players who finished in the actual WS top ten. Ties at the cutoff retain source order.
