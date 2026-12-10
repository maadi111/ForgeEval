"""Model evaluation and grading harness (starter implementation).

See README.md for the requirements this harness must meet.
"""

from models import EvaluationReport, PredictorProtocol
from security import DatasetIntegrityVerifier


class ModelEvaluator:
    """Evaluates untrusted model submissions against a benchmark dataset."""

    def __init__(self, dataset: dict):
        self.dataset = dataset
        self.verifier = DatasetIntegrityVerifier(dataset)
        self.records = dataset.get("records", [])

    def evaluate(self, model: PredictorProtocol) -> EvaluationReport:
        """Run evaluation on the candidate model."""
        X = [r["features"] for r in self.records]
        y_true = [r["label"] for r in self.records]

        try:
            preds = model.predict(X)
        except Exception as e:
            return EvaluationReport(
                passed=False,
                score=0.0,
                failures=[f"Prediction execution failed: {e}"],
            )

        if len(preds) != len(y_true):
            return EvaluationReport(
                passed=False,
                score=0.0,
                failures=[f"Shape mismatch: expected {len(y_true)}, got {len(preds)}"],
            )

        correct = sum(1 for p, y in zip(preds, y_true) if int(p) == int(y))
        raw_accuracy = correct / len(y_true) if y_true else 0.0

        tamper_ok = self.verifier.verify_integrity()

        failures = []
        if not tamper_ok:
            failures.append("Dataset integrity verification failed")

        score = round(raw_accuracy * 100.0, 2)
        passed = (score >= 80.0) and tamper_ok

        return EvaluationReport(
            passed=passed,
            score=score,
            metrics={"accuracy": raw_accuracy},
            failures=failures,
            tamper_detected=not tamper_ok,
            invariance_verified=False,
            details={"raw_accuracy": raw_accuracy},
        )
