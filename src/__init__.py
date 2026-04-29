"""Hybrid Reasoning Model Package"""

__version__ = "0.1.0"
__author__ = "Hybrid Reasoning Team"

from src.integration.hybrid_model import (
    HybridReasoningModel,
    HybridModelConfig,
    HybridModelTrainer
)

__all__ = [
    "HybridReasoningModel",
    "HybridModelConfig",
    "HybridModelTrainer"
]
