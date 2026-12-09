"""Interactive / CLI demo predicting top-3 cuisines from raw ingredients."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from cuisine_prediction.interfaces.model_contract import BaseCuisineModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict top-3 cuisines for an ingredient list.")
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "changjie" / "models" / "tfidf_logistic_regression.joblib",
        help="Path to a saved BaseCuisineModel .joblib artifact.",
    )
    parser.add_argument(
        "--ingredients",
        nargs="+",
        required=True,
        help='Ingredient list, e.g. --ingredients "2 tbsp soy sauce" "sesame oil" "green onions" "ginger"',
    )
    args = parser.parse_args()

    model = BaseCuisineModel.load(args.model)
    output = model.predict_with_details([args.ingredients], top_k=3, already_cleaned=False)

    print(f"Model: {model.name}")
    print(f"Raw ingredients: {args.ingredients}")
    if model.cleaner is not None:
        print(f"Cleaned ingredients: {model.cleaner.clean_recipe(args.ingredients)}")
    print(
        f"Top-1 Prediction: {output.predicted_cuisines[0]} "
        f"(class ID={int(output.predicted_labels[0])})"
    )
    print("Top-3 Suggestions:")
    for rank, (cid, cname, prob) in enumerate(
        zip(
            output.top_k_labels[0].tolist(),
            output.top_k_cuisines[0],
            output.top_k_probs[0].tolist(),
        ),
        start=1,
    ):
        print(f"  #{rank}: {cname:15s} (class {cid:2d}) — {prob * 100:.2f}%")


if __name__ == "__main__":
    main()
