from html import escape

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

app = FastAPI(title="AI Engineering Portfolio")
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


class Ticket(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    threshold: float = Field(default=0.65, ge=0, le=1)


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


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/ticket")
def classify(ticket: Ticket):
    vector = vectorizer.transform([ticket.text])
    probabilities = classifier.predict_proba(vector)[0]
    index = int(probabilities.argmax())
    score = float(probabilities[index])
    return {"category": str(classifier.classes_[index]), "confidence": score,
            "review_required": vector.nnz == 0 or score < ticket.threshold}


@app.get("/api/ticket/evaluate")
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


@app.post("/api/document")
def ask(question: Question):
    sources = [row for row in rank(question.text, "tfidf")[:3] if row["score"] >= 0.14]
    return {"answer": f'{sources[0]["passage"]} [{sources[0]["id"]}]' if sources else "Insufficient evidence.",
            "sources": sources}


@app.get("/api/document/evaluate")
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


def page(title, content):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{escape(title)}</title>
<style>body{{margin:0;background:#101820;color:#e7edf2;font:16px system-ui}}main{{max-width:840px;margin:auto;padding:48px 22px}}a{{color:#81e6bd}}h1{{font-size:clamp(2rem,6vw,3.6rem);line-height:1.05}}p{{line-height:1.6;color:#b5c3ce}}section,pre{{background:#192731;border:1px solid #334856;border-radius:12px;padding:20px;overflow:auto}}textarea{{box-sizing:border-box;width:100%;min-height:110px;margin:12px 0;padding:14px;background:#101820;color:#fff;border:1px solid #607788;border-radius:8px;font:inherit}}label{{display:block;margin:12px 0}}button{{background:#81e6bd;color:#10251e;border:0;border-radius:7px;padding:10px 15px;font:inherit;font-weight:bold;cursor:pointer;margin:4px 6px 4px 0}}li{{margin:10px 0}}</style>
<main><nav><a href="/">AI Engineering Labs</a></nav><h1>{escape(title)}</h1>{content}</main></html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return page("AI Engineering Labs", '<p>Two interactive projects for practicing model evaluation and retrieval.</p><section><ul><li><a href="/ticket-routing">Support Ticket Routing &amp; Review</a></li><li><a href="/document-qa">Document Q&amp;A with Citations</a></li></ul></section>')


def demo(title, endpoint, description, sample, threshold=False):
    controls = '<label>Review threshold <input id="threshold" type="number" min="0" max="1" step="0.05" value="0.65" required></label>' if threshold else ""
    return page(title, f'''<p>{description}</p><section><form><label for="text">Sample input</label><textarea id="text" minlength="3" maxlength="{2000 if threshold else 500}" required>{escape(sample)}</textarea>{controls}<button type="submit">Run demo</button><button id="eval" type="button">Show evaluation</button></form></section><pre id="result" role="status">Results will appear here.</pre>
<script>
const output = document.querySelector("#result");
async function run(url, options) {{
  output.textContent = "Running…";
  try {{
    const response = await fetch(url, options);
    if (!response.ok) throw new Error("Request failed (" + response.status + ")");
    const data = await response.json();
    output.textContent = JSON.stringify(data, null, 2);
  }} catch (error) {{ output.textContent = error.message; }}
}}
document.querySelector("form").onsubmit = (event) => {{
  event.preventDefault();
  const payload = {{text: document.querySelector("#text").value}};
  const threshold = document.querySelector("#threshold");
  if (threshold) payload.threshold = Number(threshold.value);
  run("/api/{endpoint}", {{method:"POST",headers:{{"Content-Type":"application/json"}},body:JSON.stringify(payload)}});
}};
document.querySelector("#eval").onclick = () => run("/api/{endpoint}/evaluate");
</script>''')


@app.get("/ticket-routing", response_class=HTMLResponse)
def ticket_demo():
    return demo("Support Ticket Routing & Review", "ticket", "Route synthetic support tickets and inspect how confidence affects human review. The evaluation uses nine held-out examples.", "I was charged twice on my latest invoice.", True)


@app.get("/document-qa", response_class=HTMLResponse)
def document_demo():
    return demo("Document Q&A with Citations", "document", "Ask questions about a five-document sample corpus, inspect cited evidence, and compare lexical search with TF-IDF vector ranking.", "How long is my password reset link valid?")
