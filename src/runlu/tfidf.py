"""The floor: TF-IDF and logistic regression. Intent only; it never answers with a slot."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from runlu.textform import Parse


def train(train_set, cfg: dict, seed: int):
    features = make_union(
        TfidfVectorizer(ngram_range=tuple(cfg["word_ngrams"]), token_pattern=r"\S+"),
        TfidfVectorizer(ngram_range=tuple(cfg["char_ngrams"]), analyzer="char_wb"),
    )
    model = make_pipeline(
        features, LogisticRegression(alpha=cfg["alpha"], max_iter=2000, random_state=seed)
    )
    return model.fit([u.text for u in train_set], [u.intent for u in train_set])


def predict(model, texts) -> list[Parse]:
    return [Parse(str(intent), ()) for intent in model.predict(texts)]
