#!/usr/bin/env python3
"""
Example 1: Basic Usage

Shows how to use the hybrid model for simple reasoning tasks.
"""

import sys
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add source to path
sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.integration.hybrid_model import (
    HybridReasoningModel,
    HybridModelConfig,
    create_example_rules
)


def main():
    logger.info("=" * 80)
    logger.info("EXAMPLE 1: Basic Hybrid Reasoning")
    logger.info("=" * 80)
    
    # Initialize model
    logger.info("Initializing model...")
    config = HybridModelConfig(
        device="cuda" if torch.cuda.is_available() else "cpu"
    )
    model = HybridReasoningModel(config)
    
    # Add rules
    logger.info("Adding domain rules...")
    rules = create_example_rules()
    model.add_domain_rules(rules)
    
    # Example texts
    texts = [
        "The cat is on the mat",
        "Ram eats apple",
        "The dog plays with ball"
    ]
    
    logger.info(f"Processing {len(texts)} texts...")
    
    # Process through hybrid pipeline
    result = model.process_input(
        texts=texts,
        update_kg=True,
        perform_reasoning=True
    )
    
    # Display results
    logger.info("\n" + "="*80)
    logger.info("RESULTS")
    logger.info("="*80)
    
    for i, neural_out in enumerate(result['neural_output']):
        logger.info(f"\nText {i+1}: {neural_out['text']}")
        
        # Entities
        logger.info("  Entities:")
        for entity in neural_out['entities']:
            logger.info(f"    - {entity['text']} (conf: {entity['confidence']:.2f})")
        
        # Relations
        logger.info("  Relations:")
        for rel in neural_out['relations']:
            logger.info(f"    - {rel['subject']} --{rel['relation']}--> {rel['object']} (conf: {rel['confidence']:.2f})")
    
    # Knowledge graph stats
    logger.info("\n" + "-"*80)
    logger.info("Knowledge Graph Statistics:")
    kg_stats = result['kg_stats']
    logger.info(f"  Nodes: {kg_stats['num_nodes']}")
    logger.info(f"  Edges: {kg_stats['num_edges']}")
    logger.info(f"  Relation types: {kg_stats['num_relation_types']}")
    
    # Reasoning stats
    logger.info("\nReasoning Statistics:")
    reasoning_stats = result['reasoning_output']['metrics']
    logger.info(f"  Total facts: {reasoning_stats['total_facts']}")
    logger.info(f"  Derived facts: {reasoning_stats['derived_facts']}")
    logger.info(f"  Avg confidence: {reasoning_stats['avg_confidence']:.2f}")
    
    logger.info("\n" + "="*80)
    logger.info("Example 1 complete!")
    logger.info("="*80)


if __name__ == "__main__":
    main()
