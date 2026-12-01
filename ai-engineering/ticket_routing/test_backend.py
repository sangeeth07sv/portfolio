import unittest

from ticket_routing.backend import Ticket, classify, evaluate_tickets


class TicketRoutingTests(unittest.TestCase):
    def test_routes_a_billing_ticket(self):
        result = classify(Ticket(text="charged twice on invoice"))
        self.assertEqual(result["category"], "billing")

    def test_unknown_vocabulary_requires_review(self):
        result = classify(Ticket(text="zebra xylophone", threshold=0))
        self.assertTrue(result["review_required"])

    def test_higher_thresholds_cannot_reduce_review_workload(self):
        thresholds = evaluate_tickets()["thresholds"]
        counts = [row["reviews"] for row in thresholds]
        self.assertEqual(counts, sorted(counts))
