#!/usr/bin/env python3
"""
Example 3: Training & Inference

Shows how to:
1. Load data
2. Train the model
3. Save checkpoints
4. Perform inference
"""

import sys
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.integration.hybrid_model import HybridReasoningModel, HybridModelConfig
from src.datasets.dataset import create_training_dataset, HybridReasoningDataset
from src.symbolic.reasoning_engine import Rule, Fact


def main():
    logger.info("=" * 80)
    logger.info("EXAMPLE 3: Training and Inference")
    logger.info("=" * 80)
    
    # Initialize
    config = HybridModelConfig(
        device="cuda" if torch.cuda.is_available() else "cpu",
        mixed_precision=True
    )
    
    logger.info(f"Device: {config.device}")
    logger.info(f"Mixed precision: {config.mixed_precision}")
    
    # Create model
    logger.info("\nCreating model...")
    model = HybridReasoningModel(config)
    
    # Create dataset (synthetic for demo)
    logger.info("Creating dataset...")
    train_dataset, val_dataset = create_training_dataset(
        dataset_type="synthetic",
        num_samples=500,  # Small dataset for demo
        split_ratio=0.8
    )
    
    logger.info(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    
    # Simple training loop (simplified)
    logger.info("\nTraining...")
    num_batches = 5
    
    for batch_idx in range(num_batches):
        # Get batch
        batch = [train_dataset[i] for i in range(min(4, len(train_dataset)))]
        texts = [ex["text"] for ex in batch]
        
        # Forward pass
        result = model.process_input(texts, update_kg=True, perform_reasoning=True)
        
        # Simulate training step
        if (batch_idx + 1) % 2 == 0:
            kg_stats = result['kg_stats']
            logger.info(f"Batch {batch_idx+1}/{num_batches}: "
                       f"Nodes={kg_stats['num_nodes']}, "
                       f"Edges={kg_stats['num_edges']}")
    
    logger.info("Training complete!")
    
    # Save checkpoint
    checkpoint_path = "example_checkpoint.pt"
    logger.info(f"\nSaving checkpoint to {checkpoint_path}...")
    model.save(checkpoint_path)
    
    # Inference: Load and use
    logger.info("\nLoading checkpoint for inference...")
    model2 = HybridReasoningModel(config)
    model2.load(checkpoint_path)
    
    # Perform inference
    logger.info("\nPerforming inference...")
    test_texts = [
        "The bird flies in the sky",
        "The fish swims in water",
        "The human walks on ground"
    ]
    
    inference_result = model2.process_input(
        test_texts,
        update_kg=False,  # Don't update during inference
        perform_reasoning=True
    )
    
    logger.info("\nInference Results:")
    for i, neural_out in enumerate(inference_result['neural_output']):
        logger.info(f"\n  Text {i+1}: {neural_out['text']}")
        logger.info(f"    Entities: {[e['text'] for e in neural_out['entities']]}")
        logger.info(f"    Relations: {[(r['subject'], r['relation'], r['object']) for r in neural_out['relations']]}")
        logger.info(f"    Confidence: {neural_out['confidence']:.2f}")
    
    # Query
    logger.info("\nQuerying model...")
    answer = model2.query("Can birds fly?", method="hybrid")
    logger.info(f"  Query result confidence: {answer['confidence']:.2f}")
    
    logger.info("\n" + "="*80)
    logger.info("Example 3 complete!")
    logger.info("="*80)
    
    # Cleanup
    Path(checkpoint_path).unlink()
    logger.info(f"Cleaned up {checkpoint_path}")


if __name__ == "__main__":
    main()
