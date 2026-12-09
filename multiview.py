"""Multiview sparse classifier for ingredient-only cuisine prediction."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from cuisine_prediction.features.vectorizers import IngredientFeatureBuilder
from cuisine_prediction.interfaces.model_contract import BaseCuisineModel, align_proba_to_num_classes


def character_features(recipe):
    """Generate subwords within each ingredient, including internal spaces."""
    for ingredient in recipe:
        text = f" {ingredient} "
        for size in (3, 4, 5):
            for start in range(len(text) - size + 1):
                yield text[start:start + size]


def ingredient_pairs(recipe):
    """Represent unordered pairs of complete ingredient phrases."""
    return combinations(sorted(set(recipe)), 2)


class MultiviewCuisineModel(BaseCuisineModel):
    def __init__(self, char_weight, pair_weight, C, prior_exponent, cleaner=None):
        super().__init__(
            name="MultiviewLogisticRegression",
            model_family="linear_model",
            author="CS 441 Project",
            cleaner=cleaner,
            params={"char_weight": char_weight, "pair_weight": pair_weight,
                    "C": C, "prior_exponent": prior_exponent},
        )
        self.features = IngredientFeatureBuilder()
        self.characters = TfidfVectorizer(
            analyzer=character_features, min_df=3, max_features=30_000,
            binary=True, dtype=np.float32,
        )
        self.pairs = TfidfVectorizer(
            analyzer=ingredient_pairs, min_df=5, max_features=25_000, binary=True,
            dtype=np.float32,
        )
        self.estimator = LogisticRegression(C=C, max_iter=400, tol=0.0003)
        self.char_weight = char_weight
        self.pair_weight = pair_weight
        self.prior_exponent = prior_exponent

    def _fit_impl(self, cleaned_ingredients, y_train, val_ingredients=None, y_val=None):
        views = [self.features.fit_transform(cleaned_ingredients)]
        if self.char_weight:
            views.append(self.characters.fit_transform(cleaned_ingredients) * self.char_weight)
        if self.pair_weight:
            views.append(self.pairs.fit_transform(cleaned_ingredients) * self.pair_weight)
        features = normalize(hstack(views, format="csr"))
        self.estimator.fit(features, y_train)
        counts = Counter(y_train)
        priors = np.array([counts[label] / len(y_train) for label in self.estimator.classes_])
        self.prior_correction = priors ** -self.prior_exponent
        return {"n_features": features.shape[1], "n_iterations": int(self.estimator.n_iter_[0])}

    def _predict_proba_impl(self, cleaned_ingredients):
        views = [self.features.transform(cleaned_ingredients)]
        if self.char_weight:
            views.append(self.characters.transform(cleaned_ingredients) * self.char_weight)
        if self.pair_weight:
            views.append(self.pairs.transform(cleaned_ingredients) * self.pair_weight)
        features = normalize(hstack(views, format="csr"))
        adjusted = self.estimator.predict_proba(features) * self.prior_correction
        adjusted /= adjusted.sum(axis=1, keepdims=True)
        return align_proba_to_num_classes(adjusted, self.estimator.classes_)

