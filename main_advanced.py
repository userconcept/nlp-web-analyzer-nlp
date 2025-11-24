from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
from keybert import KeyBERT
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
import spacy
import numpy as np
from collections import Counter
from scipy.sparse import csr_matrix

app = FastAPI(title="NLP Web Analyzer")

nlp = spacy.load("ru_core_news_lg")
kw_model = KeyBERT()

class TextBatch(BaseModel):
    texts: List[str]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze")
def analyze_texts(batch: TextBatch):
    texts = batch.texts

    full_text = "\n".join(texts)

    doc = nlp(full_text)

    tokens = [
        token.lemma_.lower()
        for token in doc
        if token.is_alpha and not token.is_stop
    ]

    tokens_full_text = " ".join(tokens)

    lemma_all = Counter(tokens)

    lemma_top = Counter({
        lemma: count for lemma,
        count in lemma_all.items() if count > 1
    })

    lemma_top_dict = dict(
        sorted(
            lemma_top.items(),
            key=lambda x: x[1],
            reverse=True
        )
    )

    russian_stopwords = list(nlp.Defaults.stop_words)
    english_stopwords = list(ENGLISH_STOP_WORDS)

    combined_stopwords = list(set(
        russian_stopwords + english_stopwords
    ))

    vectorizer = TfidfVectorizer(
        analyzer='word',
        ngram_range=(1, 1),
        stop_words=combined_stopwords,
        max_features=1000
    )

    tfidf_matrix = vectorizer.fit_transform([tokens_full_text])
    tfidf_matrix = csr_matrix(tfidf_matrix)
    tfidf_array: np.ndarray = tfidf_matrix.toarray()
    feature_names = vectorizer.get_feature_names_out()
    tfidf_scores = dict(zip(feature_names, tfidf_array[0]))

    sorted_tfidf = sorted(
        (
            (word, round(float(weight), 5)) for word,
            weight in tfidf_scores.items()
        ),
        key=lambda x: x[1],
        reverse=True
    )

    top_tfidf = sorted_tfidf[:10]
    top_tfidf_dict = {word: score for word, score in top_tfidf}

    keybert_keywords = kw_model.extract_keywords(
        full_text,
        keyphrase_ngram_range=(2, 2),
        stop_words=combined_stopwords,
        use_maxsum=False,
        nr_candidates=100,
        top_n=15
    )

    return {
        "lemmas": lemma_top_dict,
        "tfidf": top_tfidf_dict,
        "keybert_keywords": keybert_keywords
    }
