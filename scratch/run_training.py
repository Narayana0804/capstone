"""Retrain all Manganese AI models with clean 65-feature dataset."""
import sys
from mn_platform.d6_manganese_ai.train import train_all_models, select_model

print("Starting retrain of all Manganese AI models...")
cards = train_all_models(test_size=0.30, random_state=42, progress=print)
print("\n--- Training Results ---")
for c in cards:
    if c.metrics:
        print(f"Model: {c.model_name:<30} | Test Acc: {c.metrics.test_accuracy:.2%} | ROC-AUC: {c.metrics.roc_auc:.4f} | Recall: {c.metrics.recall:.2%}")
    else:
        print(f"Model: {c.model_name:<30} | Status: {c.status}")

# Select the ensemble or best model as active
selected = select_model("ensemble")
print(f"\nActive model set to: {selected.model_name}")
