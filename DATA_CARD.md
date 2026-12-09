# Data Card: Recipe Cuisine Prediction

## Intended use

Course project research on supervised prediction of one of 20 recipe cuisine labels from ingredient lists. The development split is used for training and model selection; the separately collected external set is reserved for the primary final evaluation. This is a proof of concept, not an authoritative cultural labeler or dietary/health recommendation system.

## Data sources

- **Development data:** “What's Cooking?” recipe ingredient data from Kaggle. The team's cleaned, deduplicated copy is included under `data/raw/` and `data/processed/` for reproducibility. Kaggle competition terms govern the original data; check those terms before distributing the raw data outside the course submission.
- **Primary external evaluation:** 325 recipe records, 225 collected through TheMealDB’s official API and 100 from Wikibooks Cookbook pages. The original 258 records are preserved. Raw ingredient strings, source URLs, original recipe-source URLs where available, raw cuisine labels, and the category/source label URL are retained in `data/external_test/recipes_expanded.json`.

## Construction and labels

The development data was cleaned, deduplicated, and stratified into 27,398 training, 5,871 validation, and 5,871 internal held-out recipes (39,140 total). The external recipe labels originate in the source's cuisine area or category and are mapped to the project's canonical 20-class taxonomy; they are not adjudicated by a panel of cuisine experts. The smallest external class has five examples. The expansion added 67 Wikibooks records across nine classes, without editing the original cohort. The target was 20 per class. Thirteen classes reached that target. Exact cleaned ingredient-set checks found no duplicate records within the external set and no overlap with any internal split.

The preprocessing pipeline normalizes ingredient names, strips quantities/units and preparation wording, applies the same cleaner to every model input, and stores canonical class IDs 0–19. `configs/default_config.yaml`, `src/cuisine_prediction/data/cleaner.py`, `src/cuisine_prediction/constants.py`, and `scripts/collect_recipes.py` document the transformations and label aliases.

## Known limitations and risks

- The external set is small and uneven across classes; per-class scores can vary substantially.
- Source labels may reflect a website's taxonomy rather than a single objective definition of cuisine.
- TheMealDB is the dominant collection portal, and preserved original-source domains are concentrated; performance may not transfer to all recipe sites or cultures.
- Ingredient-only features omit instructions, region, author context, and other useful evidence. Similar ingredients occur across cuisines, creating genuine ambiguity.
- Source sites retain their respective rights and licenses. Record-level URLs are kept for attribution. Wikibooks content attribution/license terms apply; TheMealDB's terms should be reviewed before redistributing copied API content.

## Access and citation

The [evaluation data ZIP](CS441-Cuisine-External-Data.zip) contains the self-collected external cohorts. Obtain the development data from the [Kaggle competition](https://www.kaggle.com/c/whats-cooking/data). Use `data/external_test/recipes_expanded.json` to inspect record-level provenance. Cite the Kaggle competition, TheMealDB API/terms, and individual Wikibooks source pages listed in the report and record file. Before public hosting, replace this note with the actual shareable data location and verify redistribution rights.

### Wikibooks attribution

Wikibooks Cookbook contributors are credited via the source URL on each record. This package extracts ingredient sections, normalizes whitespace, and adds study labels and metadata. The extracted Wikibooks text is shared under [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [Wikibooks copyright policy](https://en.wikibooks.org/wiki/Wikibooks:Copyrights).


### Fresh external cohort

`recipes_fresh.json` contains 72 previously unscored Wikibooks recipes across 10 cuisines. It is a supplementary check. The manifest records manual exclusions, cohort counts, and SHA-256 digests. The collection snapshots under `fresh_candidates/` are attributed via each Wikibooks source link under CC BY-SA 4.0. They contain ingredient sections with normalized whitespace. Filtering uses prior IDs, titles and URLs, plus a cleaned ingredient-set Jaccard similarity threshold of 0.80. Site rate limits curtailed collection. The model continues to predict all 20 classes.
