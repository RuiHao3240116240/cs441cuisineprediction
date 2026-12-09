"""Test nearest training recipes as a complement to the multiview classifier."""
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from run_multiview import ROOT, development_data, score
from cuisine_prediction.data.loader import load_external_test_set
from cuisine_prediction.features.vectorizers import IngredientFeatureBuilder
from cuisine_prediction.interfaces.model_contract import BaseCuisineModel
from cuisine_prediction.models.multiview import MultiviewCuisineModel

OUT = ROOT / "outputs" / "retrieval_study"


def neighbors(builder, features, recipes, k):
    indices, similarities = [], []
    for start in range(0, len(recipes), 128):
        query = builder.transform(recipes[start:start + 128])
        scores = (query @ features.T).toarray()
        batch = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        values = np.take_along_axis(scores, batch, axis=1)
        order = np.argsort(-values, axis=1, kind="stable")
        indices.extend(np.take_along_axis(batch, order, axis=1))
        similarities.extend(np.take_along_axis(values, order, axis=1))
    return np.array(indices), np.array(similarities)


def retrieve(neighbor_ids, similarities, labels, k, temperature, exponent):
    votes = np.eye(20)[labels[neighbor_ids[:, :k]]]
    weights = softmax(similarities[:, :k] / temperature, axis=1)
    probs = (votes * weights[:, :, None]).sum(axis=1)
    probs *= (np.bincount(labels, minlength=20) / len(labels)) ** -exponent
    return probs / probs.sum(axis=1, keepdims=True)


def quality(metrics):
    return (metrics["top1"] + metrics["balanced_top1"]) / 2


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle, cleaner = development_data()
    previous = ROOT / "outputs" / "multiview"
    params = json.loads((previous / "selection.json").read_text(encoding="utf-8"))["selected"]
    reference = MultiviewCuisineModel(
        **{key: params[key] for key in ("char_weight", "pair_weight", "C", "prior_exponent")},
        cleaner=cleaner,
    )
    reference.fit(bundle.train.cleaned_ingredients, bundle.train.labels)
    base = reference.predict_proba(bundle.val.cleaned_ingredients)
    builder = IngredientFeatureBuilder(feature_mode="phrase_and_words", min_df=2)
    features = builder.fit_transform(bundle.train.cleaned_ingredients)
    ids, sim = neighbors(builder, features, bundle.val.cleaned_ingredients, 40)
    candidates = [{"weight": 0, "validation": score(bundle.val, base)}]
    for k in (5, 15, 40):
        for temperature in (0.035, 0.09):
            for exponent in (0, 0.5):
                retrieved = retrieve(ids, sim, bundle.train.labels, k, temperature, exponent)
                for weight in (0.1, 0.25, 0.4):
                    metrics = score(bundle.val, (1 - weight) * base + weight * retrieved)
                    candidates.append(dict(k=k, temperature=temperature, exponent=exponent,
                                           weight=weight, validation=metrics))
    selected = max(candidates, key=lambda row: (quality(row["validation"]), row["validation"]["top3"]))
    (OUT / "selection.json").write_text(json.dumps({"selected": selected, "candidates": candidates},
                                                  indent=2) + "\n", encoding="utf-8")
    print("Selected:", selected, flush=True)
    training = bundle.train.cleaned_ingredients + bundle.val.cleaned_ingredients
    labels = np.concatenate((bundle.train.labels, bundle.val.labels))
    features = builder.fit_transform(training)
    reference = BaseCuisineModel.load(previous / "model.joblib")
    results = {}
    for name in ("expanded", "fresh"):
        split, rejected = load_external_test_set(
            ROOT / "data" / "external_test" / f"recipes_{name}.json", cleaner=cleaner
        )
        if rejected:
            raise ValueError(f"Unmapped recipes in {name}")
        base = reference.predict_proba(split.cleaned_ingredients)
        result = {"n": len(split.labels), "reference": score(split, base)}
        weight = selected["weight"]
        if weight:
            ids, sim = neighbors(builder, features, split.cleaned_ingredients, selected["k"])
            probs = retrieve(ids, sim, labels, selected["k"], selected["temperature"], selected["exponent"])
            blended = (1 - weight) * base + weight * probs
            result["selected"] = score(split, blended)
            np.savez_compressed(OUT / f"{name}_probabilities.npz", ids=np.asarray(split.ids, dtype=str),
                                labels=split.labels, reference=base, selected=blended)
        else:
            result["selected"] = result["reference"]
        results[name] = result
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=3):
        main()

