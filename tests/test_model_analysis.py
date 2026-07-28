from src.models.tiny_nerf import TinyNeRF
from src.evaluation.model_analysis import ModelAnalysis

print("=" * 60)
print("Model Analysis Test")
print("=" * 60)

model = TinyNeRF()

analysis = ModelAnalysis(model)

analysis.save()

print()
print("Model Analysis Completed")
print("=" * 60)