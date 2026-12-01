# Document Q&A with Citations

[Live demo](https://sangeeth-ai-engineering-labs.onrender.com/document-qa)

A FastAPI service that ranks sample passages using TF-IDF and returns an excerpt with a citation. A held-out evaluation compares TF-IDF and keyword overlap using Recall@3 and MRR@3.

- `backend.py` defines the sample corpus, retrieval, cited answer API, and evaluation.
- `frontend.py` defines the demo page and uses the shared form in `../frontend.py`.
- `test_backend.py` checks citation, abstention, and evaluation.

From the [parent folder](../README.md), install its requirements and start the shared service. Open `/document-qa` and run `python -m unittest document_qa.test_backend` from that same folder.

**Exercise:** Add three labeled questions, including a paraphrase with no obvious keyword match. Inspect which questions fail to retrieve the expected passage in the first three results.

**Stretch:** Add a semantic embedding baseline and compare it on the same evaluation questions.

The demo uses bundled data and returns excerpts. Private uploads, Gemini generation, and database-backed retrieval are outside this version.
