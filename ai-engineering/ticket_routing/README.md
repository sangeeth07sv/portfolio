# Support Ticket Routing & Review

[Live demo](https://sangeeth-ai-engineering-labs.onrender.com/ticket-routing)

A FastAPI service that classifies synthetic support tickets with TF-IDF and logistic regression. Low-confidence predictions receive a review flag. The evaluation reports precision, recall, errors, and review volume at several thresholds.

- `backend.py` defines the labeled data, classifier, prediction API, and evaluation.
- `frontend.py` defines the interactive demo page and uses the shared form in `../frontend.py`.
- `test_backend.py` checks classification, uncertainty handling, and review workload.

From the [parent folder](../README.md), install its requirements and start the shared service. Open `/ticket-routing` and run `python -m unittest ticket_routing.test_backend` from that same folder.

**Exercise:** Compare the review workload and accuracy among automatically accepted predictions at thresholds of 0.50, 0.65, and 0.80. Choose a threshold that fits a target accuracy and state how many tickets still need review.

**Stretch:** Add ambiguous held-out tickets and compare calibrated and uncalibrated scores using a separate calibration set.

The demo returns review flags for individual requests. It uses synthetic data and has no persistent queue.
