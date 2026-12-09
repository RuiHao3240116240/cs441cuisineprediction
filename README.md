# CS 441 Cuisine Prediction

An ingredient-only classifier for 20 cuisine categories. The project compares
classical baselines, multiview logistic regression, and recipe retrieval.

## Get the code

Download [CS441CuisineCode.zip](CS441CuisineCode.zip) above and extract it. Run the commands below from the extracted directory. The ZIP contains all source code, configurations and tests.

## Setup

```bash
conda env create -f environment.yml
conda activate cuisine-prediction
python -m nltk.downloader -d .nltk_data wordnet
```

Download the labeled `train.json` from the
[Kaggle What's Cooking? competition](https://www.kaggle.com/c/whats-cooking/data)
and save it under `data/raw/train.json`. Run:

```bash
python scripts/prepare_data.py
python scripts/run_multiview.py --select-only
python scripts/run_multiview.py
python scripts/predict_cli.py --model outputs/multiview/model.joblib --ingredients "soy sauce" "sesame oil" "ginger" "tofu"
```

## Data and evaluation

The primary external evaluation contains 325 team-collected recipes from
TheMealDB and Wikibooks across all 20 classes. A separate 72-recipe cohort across
10 cuisines is supplementary. The report links separately to the evaluation
data package. Extract that package at the repository root so the recipes are
under `data/external_test/`.

```bash
python scripts/evaluate_unified.py --split external_test --external-path data/external_test/recipes_expanded.json --models outputs/multiview/model.joblib --output-dir outputs/multiview/external_eval
python scripts/run_retrieval_study.py
```

Multiview logistic regression achieved 71.38% Top-1 and 89.23% Top-3 on the
325-recipe primary cohort. With retrieval, the scores were 72.00% and 88.00%
on that cohort and 76.39% and 90.28% on the 72-recipe supplementary cohort.
