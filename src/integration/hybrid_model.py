"""
Hybrid Reasoning Model - Main Integration Layer

Combines neural perception with symbolic reasoning.
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from dataclasses import dataclass
import logging

# Import components
from src.neural.encoder import NeuralSymbolicBridge
from src.symbolic.reasoning_engine import ReasoningEngine, Rule, Fact
from src.integration.knowledge_graph import KnowledgeGraph, Node, Edge
from src.symbolic.rule_learner import RuleExtractionEngine, RuleLearner


logger = logging.getLogger(__name__)


@dataclass
class HybridModelConfig:
    """Configuration for hybrid model."""
    
    # Neural encoder
    encoder_model: str = "microsoft/MiniLM-L12-H384"
    encoder_dim: int = 256
    
    # Symbolic reasoning
    max_inference_iterations: int = 10
    entity_threshold: float = 0.5
    relation_threshold: float = 0.4
    
    # Knowledge graph
    kg_embedding_dim: int = 256
    max_path_depth: int = 3
    
    # Training
    learning_rate: float = 1e-4
    mixed_precision: bool = True
    gradient_checkpoint: bool = True
    
    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class HybridReasoningModel(nn.Module):
    """
    Main hybrid model combining neural + symbolic components.
    """
    
    def __init__(self, config: HybridModelConfig):
        super().__init__()
        
        self.config = config
        self.device = config.device
        
        # Components
        self.neural_bridge = NeuralSymbolicBridge(model_name=config.encoder_model)
        self.reasoning_engine = ReasoningEngine()
        self.knowledge_graph = KnowledgeGraph(embedding_dim=config.kg_embedding_dim)
        
            # Rule learner - learns rules from data instead of manual definition
            self.rule_learner = RuleExtractionEngine(encoder_dim=config.encoder_dim)
            self.rule_learning_enabled = False  # Enable during training
        
        # Move to device
        self.neural_bridge = self.neural_bridge.to(self.device)
            self.rule_learner.rule_learner = self.rule_learner.rule_learner.to(self.device)
        
        # Query head for downstream tasks
        self.query_head = nn.Sequential(
            nn.Linear(config.encoder_dim * 2, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1)  # Binary classification example
        ).to(self.device)
        
        logger.info(f"Hybrid model initialized on device: {self.device}")
    
    def process_input(
        self,
        texts: List[str],
        update_kg: bool = True,
        perform_reasoning: bool = True
    ) -> Dict[str, Any]:
        """
        Main forward pass through the hybrid system.
        
        Pipeline:
        1. Neural encoding → structured representation
        2. Add to knowledge graph (if update_kg)
        3. Perform symbolic reasoning (if perform_reasoning)
        4. Return results
        
        Args:
            texts: Input texts
            update_kg: Whether to update knowledge graph
            perform_reasoning: Whether to perform inference
            
        Returns:
            Dict with all processing results
        """
        
        results = {
            "input": texts,
            "neural_output": None,
            "reasoning_output": None,
            "kg_stats": None,
            "final_output": None
        }
        
        # Step 1: Neural encoding
        logger.info(f"Processing {len(texts)} text(s) through neural encoder...")
        neural_outputs = self.neural_bridge.process(texts)
        results["neural_output"] = neural_outputs
        
        # Step 2: Update knowledge graph
        if update_kg:
            logger.info("Updating knowledge graph...")
            for i, neural_output in enumerate(neural_outputs):
                self._add_to_kg(neural_output)
            
            results["kg_stats"] = self.knowledge_graph.to_dict()["stats"]
        
        # Step 3: Symbolic reasoning
        if perform_reasoning:
            logger.info("Performing symbolic reasoning...")
            
            # Ingest neural output
            for neural_output in neural_outputs:
                self.reasoning_engine.ingest_neural_output(neural_output)
            
            # Run forward chaining
            reasoning_result = self.reasoning_engine.reason(method="forward")
            results["reasoning_output"] = reasoning_result
        
        return results
    
    def _add_to_kg(self, neural_output: Dict) -> None:
        """
        Add neural output to knowledge graph.
        """
        
        entities = neural_output.get("entities", [])
        relations = neural_output.get("relations", [])
        
        # Add entity nodes
        entity_ids = {}
        for entity in entities:
            entity_id = f"entity_{len(self.knowledge_graph.nodes)}"
            
            # Create embedding for entity if available
            embedding = entity.get("embedding")
            
            node = self.knowledge_graph.add_node(
                node_id=entity_id,
                name=entity["text"],
                embedding=embedding,
                confidence=entity["confidence"],
                token_span=entity.get("token_span")
            )
            
            entity_ids[entity["text"]] = entity_id
        
        # Add relation edges
        for relation in relations:
            subject_id = entity_ids.get(relation["subject"])
            obj_id = entity_ids.get(relation["object"])
            
            if subject_id and obj_id:
                self.knowledge_graph.add_edge(
                    source_id=subject_id,
                    target_id=obj_id,
                    relation_type=relation["relation"],
                    weight=1.0,
                    confidence=relation["confidence"]
                )
    
    def query(self, query_text: str, method: str = "neural") -> Dict[str, Any]:
        """
        Query the hybrid system.
        
        Args:
            query_text: Query string
            method: "neural", "symbolic", or "hybrid"
            
        Returns:
            Query results with reasoning
        """
        
        results = {
            "query": query_text,
            "method": method,
            "answer": None,
            "confidence": 0.0,
            "explanation": None
        }
        
        if method == "neural":
            # Just use neural encoding
            neural_out = self.neural_bridge.process([query_text])
            results["answer"] = neural_out[0]
            results["confidence"] = neural_out[0]["confidence"]
        
        elif method == "symbolic":
            # Query knowledge base
            # This would depend on knowledge representation
            pass
        
        elif method == "hybrid":
            # Combine neural + symbolic
            neural_out = self.neural_bridge.process([query_text])
            
            # Try to find related facts in KB
            for entity in neural_out[0].get("entities", []):
                kb_query = self.reasoning_engine.query_and_explain(entity["text"])
                if kb_query["count"] > 0:
                    results["answer"] = kb_query
                    results["confidence"] = entity["confidence"]
                    break
        
        return results
    
    def add_domain_rules(self, rules: List[Rule]) -> None:
        """Add domain-specific reasoning rules."""
        self.reasoning_engine.add_domain_rules(rules)
    
        def learn_rules_from_data(self, 
                                 training_data: List[Dict],
                                 min_support: int = 5,
                                 min_confidence: float = 0.6) -> Dict[str, Any]:
            """
            Learn rules automatically from training data instead of manual definition.
        
            This implements "Approach 1: Learn Rules (Not Write Them)" from SCALING_HYBRID_SYSTEMS.md
        
            Instead of manually defining:
                IF eats(X,Y) → alive(X)
        
            The system discovers these patterns from data:
                - Analyzes co-occurrence in training data
                - Extracts patterns from neural embeddings
                - Generates confidence scores from frequencies
                - Automatically generalizes to new domains
        
            Args:
                training_data: List of {"text": str, "entities": [...], "relations": [...]}
                min_support: Minimum support threshold for rules
                min_confidence: Minimum confidence threshold (0-1)
            
            Returns:
                Dict with learning statistics and discovered rules
            """
        
            logger.info(f"Learning rules from {len(training_data)} training examples...")
        
            # Learn rules from data
            stats = self.rule_learner.learn_from_data(
                training_data=training_data,
                min_support=min_support,
                min_confidence=min_confidence
            )
        
            # Convert learned rules to symbolic engine format
            discovered_rules = []
            for rule_dict in stats['discovered_rules']:
                # Create symbolic rule from learned pattern
                rule = Rule(
                    name=f"learned_{rule_dict['antecedent']}_implies_{rule_dict['consequent']}",
                    antecedents=[
                        Fact(subject="X", predicate=rule_dict['antecedent'], object="Y")
                    ],
                    consequent=Fact(subject="X", predicate="is", object=rule_dict['consequent']),
                    confidence_multiplier=rule_dict['confidence']
                )
                discovered_rules.append(rule)
        
            # Add learned rules to symbolic reasoning engine
            self.add_domain_rules(discovered_rules)
        
            logger.info(f"Discovered {len(discovered_rules)} rules from data")
            logger.info(f"  High confidence (>0.8): {stats['high_confidence_rules']}")
        
            self.rule_learning_enabled = True
        
            return {
                'stats': stats,
                'rules_added': len(discovered_rules),
                'high_confidence_rules': stats['high_confidence_rules']
            }
    
    def get_explanation(self, fact_id: str) -> List[str]:
        """Get explanation for a fact/conclusion."""
        # This would traverse the inference chain
        pass
    
    def save(self, path: str) -> None:
        """Save model and knowledge base."""
        import pickle
        
        checkpoint = {
            "model_state": self.neural_bridge.encoder.state_dict(),
            "config": self.config.__dict__,
            "knowledge_graph": self.knowledge_graph.to_dict(),
            "rules": [(r.name, r.antecedents, r.consequent) for r in self.reasoning_engine.kb.rules]
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Model saved to {path}")
    
    def load(self, path: str) -> None:
        """Load model and knowledge base."""
        
        checkpoint = torch.load(path, map_location=self.device)
        
        self.neural_bridge.encoder.load_state_dict(checkpoint["model_state"])
        self.knowledge_graph.from_dict(checkpoint["knowledge_graph"])
        
        logger.info(f"Model loaded from {path}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get model statistics."""
        
        return {
            "device": self.device,
            "config": self.config.__dict__,
            "knowledge_graph_stats": self.knowledge_graph.to_dict()["stats"],
            "reasoning_stats": self.reasoning_engine.kb.get_uncertainty_metrics()
        }
    
    def train_mode(self):
        """Set to training mode."""
        self.neural_bridge.train()
        self.query_head.train()
    
    def eval_mode(self):
        """Set to evaluation mode."""
        self.neural_bridge.eval()
        self.query_head.eval()


class HybridModelTrainer:
    """
    Training loop for hybrid model.
    """
    
    def __init__(
        self,
        model: HybridReasoningModel,
        learning_rate: float = 1e-4,
        use_mixed_precision: bool = True
    ):
        self.model = model
        self.device = model.device
        
        self.optimizer = torch.optim.AdamW(
            model.neural_bridge.parameters(),
            lr=learning_rate
        )
        
        self.use_mixed_precision = use_mixed_precision
        if use_mixed_precision:
            self.scaler = torch.cuda.amp.GradScaler()
        
        self.loss_history = []
    
    def train_step(
        self,
        batch_texts: List[str],
        batch_targets: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Single training step.
        """
        
        self.model.train_mode()
        self.optimizer.zero_grad()
        
        # Forward pass
        if self.use_mixed_precision:
            with torch.cuda.amp.autocast():
                output = self.model.process_input(
                    batch_texts,
                    update_kg=True,
                    perform_reasoning=True
                )
                
                # Compute loss (example: consistency loss)
                loss = self._compute_loss(output, batch_targets)
        else:
            output = self.model.process_input(
                batch_texts,
                update_kg=True,
                perform_reasoning=True
            )
            loss = self._compute_loss(output, batch_targets)
        
        # Backward pass
        if self.use_mixed_precision:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()
        
        self.loss_history.append(loss.item())
        
        return {
            "loss": loss.item(),
            "learning_rate": self.optimizer.param_groups[0]["lr"]
        }
    
    def _compute_loss(self, output: Dict, targets: Optional[torch.Tensor]) -> torch.Tensor:
        """
        Compute training loss.
        
        Combines:
        - Reconstruction loss (neural)
        - Consistency loss (symbolic)
        """
        
        # For now, simple reconstruction loss
        loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        
        return loss


def create_example_rules() -> List[Rule]:
    """Create example domain rules."""
    
    rules = [
        # Example: If X eats Y, then X is alive
        Rule(
            name="eats_implies_alive",
            antecedents=[Fact("X", "eats", "Y")],
            consequent=Fact("X", "is", "alive"),
            confidence_multiplier=0.95
        ),
        
        # Example: If X is on Y, then Y supports X
        Rule(
            name="on_implies_support",
            antecedents=[Fact("X", "on", "Y")],
            consequent=Fact("Y", "supports", "X"),
            confidence_multiplier=0.9
        ),
    ]
    
    return rules
