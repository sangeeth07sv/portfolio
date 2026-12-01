from fastapi import APIRouter
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

router = APIRouter()

DOCUMENTS = [
    ("A", "Refund policy", "Annual subscriptions can be refunded within 14 days of purchase. Open a billing ticket with your invoice number."),
    ("B", "Account recovery", "Change a forgotten password using the reset link on the sign-in page. The link expires after 30 minutes."),
    ("C", "File uploads", "Uploads accept PDF and plain text files up to 20 MB. An interrupted upload can be retried from the files page."),
    ("D", "Data retention", "Deleted workspaces can be restored for seven days. After that, the workspace and its documents are removed permanently."),
    ("E", "API limits", "The free API plan allows 60 requests per minute. A 429 response includes a Retry-After header."),
]
QUESTIONS = [("Can I get a refund for an annual plan?", "A"), ("How long does a password link last?", "B"), ("Which types of files can I upload?", "C"), ("Recover a deleted workspace", "D"), ("What happens if I hit the API request limit?", "E")]
retriever = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
corpus = [f"{title} {passage}" for _, title, passage in DOCUMENTS]
document_vectors = retriever.fit_transform(corpus)
analyze = retriever.build_analyzer()
CORPUS_TERMS = [set(analyze(text)) for text in corpus]


class Question(BaseModel):
    text: str = Field(min_length=3, max_length=500)


def rank(query, method):
    if method == "keyword":
        terms = set(analyze(query))
        scores = [len(terms & row) / max(1, len(terms)) for row in CORPUS_TERMS]
    else:
        scores = (document_vectors @ retriever.transform([query]).T).toarray().ravel()
    return [
        {"id": key, "title": title, "passage": passage, "score": float(scores[index])}
        for index in sorted(range(len(DOCUMENTS)), key=lambda i: -scores[i])
        for key, title, passage in [DOCUMENTS[index]]
    ]


@router.post("/api/document")
def ask(question: Question):
    sources = [row for row in rank(question.text, "tfidf")[:3] if row["score"] >= 0.14]
    return {"answer": f'{sources[0]["passage"]} [{sources[0]["id"]}]' if sources else "Insufficient evidence.",
            "sources": sources}


@router.get("/api/document/evaluate")
def evaluate_retrieval():
    result = {}
    for method in ("keyword", "tfidf"):
        rows = []
        for question, expected in QUESTIONS:
            hits = [row["id"] for row in rank(question, method)[:3] if row["score"] > 0]
            position = hits.index(expected) + 1 if expected in hits else None
            rows.append({"question": question, "expected": expected, "retrieved": hits, "rank": position})
        result[method] = {"recall_at_3": sum(row["rank"] is not None for row in rows) / len(rows),
                          "mrr_at_3": sum(1 / row["rank"] for row in rows if row["rank"]) / len(rows), "questions": rows}
    return result
