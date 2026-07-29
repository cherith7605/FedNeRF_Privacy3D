from src.core.train import train_model

trainer = train_model(
    epochs=100,
    batch_size=2048,
    batches_per_image=4,
)

print()

print("=" * 60)

print("Training Test Completed")

print("=" * 60)