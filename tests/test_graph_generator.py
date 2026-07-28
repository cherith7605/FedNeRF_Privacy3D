"""
test_graph_generator.py

Unit test for graph generation.
"""

from src.evaluation.graph_generator import GraphGenerator


print("=" * 60)
print("Graph Generator Test")
print("=" * 60)

generator = GraphGenerator()

generator.generate_all()

print()
print("Graph Generation Test Completed")
print("=" * 60)