#!/usr/bin/env python3
"""
Main training script for Hybrid Reasoning Model.

Usage:
    python train.py --config configs/default.yaml
    python train.py --dataset-type synthetic --num-samples 1000
"""

import argparse
import logging
import sys
from pathlib import Path
import yaml

import torch
from torch.utils.tensorboard import SummaryWriter

# Add source to path
sys.path.insert(0, str(Path(__file__).parent))

from src.integration.hybrid_model import (
    HybridReasoningModel,
    HybridModelConfig,
    HybridModelTrainer,
    create_example_rules
)
from src.datasets.dataset import create_training_dataset, TrainingLoop


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Train Hybrid Reasoning Model")
    
    # Config
    parser.add_argument(
        "--config",
        type=str,
        help="Path to config YAML file"
    )
    
    # Dataset
    parser.add_argument(
        "--dataset-type",
        type=str,
        default="synthetic",
        choices=["synthetic", "jsonl", "tsv"],
        help="Type of dataset"
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="Number of training samples (for synthetic)"
    )
    parser.add_argument(
        "--data-path",
        type=str,
        help="Path to data file (for jsonl/tsv)"
    )
    
    # Training
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size"
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
        help="Number of epochs"
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate"
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Use mixed precision training"
    )
    
    # Output
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./checkpoints",
        help="Directory to save checkpoints"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="./logs",
        help="Directory for tensorboard logs"
    )
    
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML."""
    
    if not Path(config_path).exists():
        logger.error(f"Config file not found: {config_path}")
        sys.exit(1)
    
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_config_from_args(args) -> HybridModelConfig:
    """Create config from command line args."""
    
    return HybridModelConfig(
        encoder_model="microsoft/MiniLM-L12-H384",
        encoder_dim=256,
        max_inference_iterations=10,
        entity_threshold=0.5,
        relation_threshold=0.4,
        kg_embedding_dim=256,
        learning_rate=args.learning_rate,
        mixed_precision=args.mixed_precision,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )


def main():
    args = parse_args()
    
    logger.info("=" * 80)
    logger.info("HYBRID REASONING MODEL - TRAINING")
    logger.info("=" * 80)
    
    # Load config
    if args.config:
        config_dict = load_config(args.config)
        config = HybridModelConfig(**config_dict)
    else:
        config = create_config_from_args(args)
    
    logger.info(f"Config: {config}")
    logger.info(f"Device: {config.device}")
    
    # Create model
    logger.info("Creating model...")
    model = HybridReasoningModel(config)
    
    # Add domain rules
    rules = create_example_rules()
    model.add_domain_rules(rules)
    logger.info(f"Added {len(rules)} domain rules")
    
    # Create datasets
    logger.info("Creating datasets...")
    train_dataset, val_dataset = create_training_dataset(
        dataset_type=args.dataset_type,
        num_samples=args.num_samples,
        data_path=args.data_path,
        split_ratio=0.8
    )
    logger.info(f"Train: {len(train_dataset)} examples, Val: {len(val_dataset)} examples")
    
    # Create training loop
    logger.info("Setting up training...")
    training_loop = TrainingLoop(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        save_dir=args.save_dir
    )
    
    # TensorBoard
    writer = SummaryWriter(args.log_dir)
    
    # Train
    logger.info("Starting training...")
    try:
        training_loop.train()
        logger.info("Training completed successfully!")
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)
    finally:
        writer.close()
    
    # Save final model
    final_path = Path(args.save_dir) / "final_model.pt"
    model.save(str(final_path))
    logger.info(f"Final model saved to {final_path}")
    
    # Print stats
    logger.info("Final model statistics:")
    stats = model.get_stats()
    logger.info(f"  Knowledge graph: {stats['knowledge_graph_stats']}")
    logger.info(f"  Reasoning: {stats['reasoning_stats']}")
    
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
