from src.evaluation.evaluation_summary import EvaluationSummary

print("=" * 60)
print("Evaluation Summary Test")
print("=" * 60)

summary = EvaluationSummary()

summary.generate_all()

print()
print("Evaluation Summary Generation Completed")
print("=" * 60)