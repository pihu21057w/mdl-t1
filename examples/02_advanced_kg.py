#!/usr/bin/env python3
"""
Example 2: Advanced - Custom Rules & Knowledge Graph

Shows how to:
1. Create custom reasoning rules
2. Perform graph operations
3. Extract explanations
"""

import sys
from pathlib import Path
import logging
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).parent))

import torch
from src.integration.hybrid_model import HybridReasoningModel, HybridModelConfig
from src.symbolic.reasoning_engine import Rule, Fact


def create_animal_domain_rules():
    """Create rules for an animal domain."""
    
    rules = [
        # Rule 1: If X eats meat, then X is a predator
        Rule(
            name="meat_eater_predator",
            antecedents=[Fact("X", "eats", "meat")],
            consequent=Fact("X", "is", "predator"),
            confidence_multiplier=0.95
        ),
        
        # Rule 2: If X is a predator, then X has teeth
        Rule(
            name="predator_has_teeth",
            antecedents=[Fact("X", "is", "predator")],
            consequent=Fact("X", "has", "teeth"),
            confidence_multiplier=0.9
        ),
        
        # Rule 3: If X eats Y and Y is alive, then X survives
        Rule(
            name="eating_alive_survives",
            antecedents=[
                Fact("X", "eats", "Y"),
                Fact("Y", "is", "alive")
            ],
            consequent=Fact("X", "survives", "on_Y"),
            confidence_multiplier=0.85
        ),
        
        # Rule 4: If X has teeth and eats meat, X is dangerous
        Rule(
            name="dangerous_predator",
            antecedents=[
                Fact("X", "has", "teeth"),
                Fact("X", "eats", "meat")
            ],
            consequent=Fact("X", "is", "dangerous"),
            confidence_multiplier=0.88
        ),
    ]
    
    return rules


def example_knowledge_graph_operations():
    """Demonstrate knowledge graph operations."""
    
    logger.info("=" * 80)
    logger.info("EXAMPLE 2: Advanced Knowledge Graph Operations")
    logger.info("=" * 80)
    
    # Initialize
    config = HybridModelConfig(device="cuda" if torch.cuda.is_available() else "cpu")
    model = HybridReasoningModel(config)
    
    # Add custom rules
    logger.info("\nAdding custom animal domain rules...")
    rules = create_animal_domain_rules()
    model.add_domain_rules(rules)
    for rule in rules:
        logger.info(f"  - {rule.name}")
    
    # Process texts to build knowledge graph
    logger.info("\nProcessing texts to build knowledge graph...")
    texts = [
        "The lion eats meat",
        "The gazelle is alive and eats grass",
        "The tiger is a big cat and dangerous",
        "Dogs are loyal and have teeth"
    ]
    
    result = model.process_input(
        texts=texts,
        update_kg=True,
        perform_reasoning=True
    )
    
    # Graph statistics
    logger.info("\nKnowledge Graph Statistics:")
    kg = model.knowledge_graph
    logger.info(f"  Total nodes: {len(kg.nodes)}")
    logger.info(f"  Total edges: {len(kg.edges)}")
    logger.info(f"  Relation types: {kg.relation_types}")
    
    # Node degree analysis
    logger.info("\nNode Degree Analysis:")
    for node_id, node in list(kg.nodes.items())[:5]:  # Show first 5
        degree = kg.get_node_degree(node_id)
        logger.info(f"  {node.name}: in={degree['in_degree']}, out={degree['out_degree']}")
    
    # Find similar nodes
    if kg.nodes:
        first_node_id = list(kg.nodes.keys())[0]
        logger.info(f"\nFinding similar nodes to '{kg.nodes[first_node_id].name}':")
        similar = kg.find_similar_nodes(first_node_id, top_k=3)
        for sim_node, similarity in similar:
            logger.info(f"  - {sim_node.name} (similarity: {similarity:.2f})")
    
    # Graph traversal
    logger.info("\nGraph Traversal Example:")
    # Find paths between entities
    node_list = list(kg.nodes.values())
    if len(node_list) >= 2:
        start_node = node_list[0]
        end_node = node_list[1]
        
        logger.info(f"  Finding paths from '{start_node.name}' to '{end_node.name}'...")
        paths = kg.find_paths(start_node.id, end_node.id, max_depth=2)
        
        if paths:
            for i, path in enumerate(paths[:3]):  # Show first 3
                logger.info(f"    Path {i+1}: ", end="")
                for j, (node, edge) in enumerate(path):
                    if j > 0:
                        logger.info(f" --{edge.relation_type}→ {node.name}", end="")
                    else:
                        logger.info(f"{node.name}", end="")
                logger.info()
        else:
            logger.info("    No paths found")
    
    # Subgraph extraction
    logger.info("\nSubgraph Extraction:")
    if kg.nodes:
        center_node_id = list(kg.nodes.keys())[0]
        subgraph = kg.get_subgraph(center_node_id, hop_distance=1)
        logger.info(f"  Subgraph around '{kg.nodes[center_node_id].name}':")
        logger.info(f"    Nodes in subgraph: {len(subgraph.nodes)}")
        logger.info(f"    Edges in subgraph: {len(subgraph.edges)}")
    
    # Reasoning results
    logger.info("\nReasoning Results:")
    reasoning_stats = result['reasoning_output']['metrics']
    logger.info(f"  New facts derived: {reasoning_stats['derived_facts']}")
    logger.info(f"  Total facts: {reasoning_stats['total_facts']}")
    logger.info(f"  Average confidence: {reasoning_stats['avg_confidence']:.2f}")
    
    # Query examples
    logger.info("\nQuerying Knowledge Base:")
    query_results = model.reasoning_engine.query_and_explain("lion", "is")
    logger.info(f"  Query: Is the lion...?")
    logger.info(f"  Results: {query_results['count']}")
    for result_item in query_results['results'][:3]:  # Show first 3
        fact = result_item['fact']
        logger.info(f"    - {fact['subject']} {fact['predicate']} {fact['object']} (conf: {fact['confidence']:.2f})")
    
    logger.info("\n" + "="*80)
    logger.info("Example 2 complete!")
    logger.info("="*80)
    
    return model, kg


if __name__ == "__main__":
    model, kg = example_knowledge_graph_operations()
