from src.evaluation.experiment_report import ExperimentReport

print("=" * 60)
print("Experiment Report Test")
print("=" * 60)

report = ExperimentReport()

report.generate_all()

print()
print("Experiment Report Generation Completed")
print("=" * 60)