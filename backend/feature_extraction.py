"""TF-IDF feature extraction.

Important: fit the vectorizer only on source/meta-training domains.
Do not fit it on the held-out target domain, otherwise information leaks
from the target domain into training.
"""

from sklearn.feature_extraction.text import TfidfVectorizer


def fit_vectorizer(source_texts, max_features=3000):
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        lowercase=True,
        strip_accents="unicode",
        sublinear_tf=True,
        min_df=1
    )
    matrix = vectorizer.fit_transform(source_texts)
    if matrix.shape[1] == 0:
        raise ValueError("TF-IDF produced zero features. Check your log messages.")
    return vectorizer, matrix


def transform_texts(vectorizer, texts):
    return vectorizer.transform(texts).toarray()
