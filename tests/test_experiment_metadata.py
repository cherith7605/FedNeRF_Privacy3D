from src.evaluation.experiment_metadata import ExperimentMetadata

print("=" * 60)
print("Experiment Metadata Test")
print("=" * 60)

metadata = ExperimentMetadata(
    epochs=50,
    batch_size=512,
    learning_rate=0.001,
)

metadata.save()

print()
print("Experiment Metadata Generation Completed")
print("=" * 60)