from fastapi import APIRouter
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

router = APIRouter()

TRAINING = {
    "billing": ["charged twice on invoice", "refund my subscription", "payment card was declined", "billing receipt for purchase", "wrong amount on my invoice"],
    "account": ["reset my account password", "cannot sign in to profile", "change email on account", "locked out after login", "forgot my password"],
    "technical": ["app crashes on startup", "server shows error when exporting", "upload fails with timeout", "page goes blank after update", "application throws error when saving"],
}
HELD_OUT = {
    "billing": ["refund the duplicate payment", "need a receipt", "cancel my account"],
    "account": ["password reset email never arrived", "cannot log into account", "sign in fails after update"],
    "technical": ["file upload error", "app crashes randomly", "export invoice stalls"],
}
vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
features = vectorizer.fit_transform([text for rows in TRAINING.values() for text in rows])
classifier = LogisticRegression(C=8, random_state=0).fit(features, [key for key, rows in TRAINING.items() for _ in rows])


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    threshold: float = Field(default=0.65, ge=0, le=1)


@router.post("/api/ticket")
def classify(ticket: Ticket):
    vector = vectorizer.transform([ticket.text])
    probabilities = classifier.predict_proba(vector)[0]
    index = int(probabilities.argmax())
    score = float(probabilities[index])
    return {"category": str(classifier.classes_[index]), "confidence": score,
            "review_required": vector.nnz == 0 or score < ticket.threshold}


@router.get("/api/ticket/evaluate")
def evaluate_tickets():
    examples = [(text, key) for key, rows in HELD_OUT.items() for text in rows]
    predictions = [classify(Ticket(text=text)) for text, _ in examples]
    actual = [label for _, label in examples]
    predicted = [row["category"] for row in predictions]
    thresholds = []
    for threshold in (0.50, 0.65, 0.80):
        accepted = [classify(Ticket(text=text, threshold=threshold))["review_required"] is False for text, _ in examples]
        count = sum(accepted)
        thresholds.append({"threshold": threshold, "reviews": len(examples) - count,
                           "accepted_accuracy": sum(use and a == b for use, a, b in zip(accepted, actual, predicted)) / count if count else None})
    return {"metrics": classification_report(actual, predicted, output_dict=True, zero_division=0),
            "errors": [{"ticket": text, "actual": label, "predicted": p} for (text, label), p in zip(examples, predicted) if label != p],
            "thresholds": thresholds}
