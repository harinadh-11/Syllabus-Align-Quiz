import regex
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from rank_bm25 import BM25Okapi


def terms(text):
    return regex.findall(r"[\p{L}\p{M}\p{N}]+", text.casefold())


def sparse(texts, query, mode):
    if not any(map(terms, texts)):
        return np.zeros(len(texts))
    if mode == "tfidf":
        model = TfidfVectorizer(analyzer=terms)
        matrix = model.fit_transform(texts)
        return (matrix @ model.transform([query]).T).toarray().ravel()
    model = BM25Okapi(list(map(terms, texts)))
    # Positive BM25 IDF keeps frequent terms searchable on small class corpora.
    for word in model.idf:
        df = sum(word in row for row in model.doc_freqs)
        model.idf[word] = np.log1p((len(texts) - df + .5) / (df + .5))
    return model.get_scores(terms(query))
