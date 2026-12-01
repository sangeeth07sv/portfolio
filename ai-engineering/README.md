# AI Engineering Labs

## Run locally

Use Python 3.11 or 3.12 and a virtual environment. From this folder:

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app
```

Open http://127.0.0.1:8000. The two web interfaces call a shared FastAPI service. Both use synthetic data and run without credentials.

## Support Ticket Routing & Review

Train a TF-IDF and logistic regression classifier on labeled tickets. Run **Show evaluation** to inspect per-category precision and recall, the mistakes, and the trade-off between the number of reviewed tickets and accuracy among automatically accepted ones. Scores are model estimates and have not been calibrated.

**Exercise:** Compare thresholds 0.50, 0.65, and 0.80. Pick the lowest threshold that reaches a target accepted accuracy and write down how many tickets still need review. If no threshold reaches the target while accepting at least one ticket, say so.

**Stretch:** Add ambiguous tickets to the held-out data and compare calibrated and uncalibrated scores. Use a separate calibration set.

## Document Q&A with Citations

Search five sample policy passages with TF-IDF and return a matching excerpt with the passage ID. The evaluation compares keyword overlap and TF-IDF using recall@3 and mean reciprocal rank@3. Weak matches produce an insufficient-evidence result.

**Exercise:** Add three labeled questions, including a paraphrase with no obvious keyword match. Run evaluation and inspect any question whose expected passage does not appear in the first three results.

**Stretch:** Add semantic embeddings and compare the same evaluation set against the lexical baselines without tuning on that set.

These initial demos use bundled data and in-memory inference. Review flags are returned per request. Persistent review queues, private uploads, authentication, and Gemini integration require additional implementation.
