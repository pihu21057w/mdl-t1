"""
Symbolic Reasoning Engine - Logic Layer

Performs logical inference, consistency checking, and rule-based reasoning
over structured representations from the neural encoder.
"""

from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict
import json


class LogicOp(Enum):
    """Logical operations for rules."""
    AND = "and"
    OR = "or"
    NOT = "not"
    IMPLIES = "implies"  # if-then


@dataclass
class Fact:
    """Represents a fact in the knowledge base."""
    subject: str
    predicate: str
    obj: str  # object
    confidence: float = 1.0
    source: str = "derived"
    
    def __hash__(self):
        return hash((self.subject, self.predicate, self.obj))
    
    def __eq__(self, other):
        if not isinstance(other, Fact):
            return False
        return (self.subject == other.subject and 
                self.predicate == other.predicate and 
                self.obj == other.obj)
    
    def to_dict(self):
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.obj,
            "confidence": self.confidence,
            "source": self.source
        }


@dataclass
class Rule:
    """Represents a logical rule."""
    name: str
    antecedents: List[Fact]  # premises (conditions)
    consequent: Fact  # conclusion
    confidence_multiplier: float = 0.9  # How confident is this rule
    rule_type: str = "forward"  # forward or backward chaining
    
    def apply(self, facts: Set[Fact]) -> Optional[Fact]:
        """
        Try to apply rule to existing facts.
        Returns derived fact if all antecedents match, None otherwise.
        """
        
        matched = 0
        confidence_product = 1.0
        
        for antecedent in self.antecedents:
            for fact in facts:
                if (fact.subject == antecedent.subject and
                    fact.predicate == antecedent.predicate and
                    fact.obj == antecedent.obj):
                    
                    matched += 1
                    confidence_product *= fact.confidence
                    break
        
        # All conditions must match
        if matched == len(self.antecedents):
            final_confidence = confidence_product * self.confidence_multiplier
            derived_fact = Fact(
                subject=self.consequent.subject,
                predicate=self.consequent.predicate,
                obj=self.consequent.obj,
                confidence=final_confidence,
                source=f"rule:{self.name}"
            )
            return derived_fact
        
        return None


class KnowledgeBase:
    """
    Central knowledge store with inference capabilities.
    """
    
    def __init__(self, max_inference_iterations: int = 10):
        self.facts: Set[Fact] = set()
        self.rules: List[Rule] = []
        self.inference_history: List[Fact] = []
        self.max_iterations = max_inference_iterations
        self.consistency_constraints: List[Tuple[str, str, str]] = []
    
    def add_fact(self, fact: Fact, check_consistency: bool = True) -> bool:
        """
        Add a fact to the knowledge base.
        Optionally check for consistency violations.
        
        Returns: True if added, False if violated constraints
        """
        
        if check_consistency:
            if not self._check_consistency(fact):
                return False
        
        self.facts.add(fact)
        return True
    
    def add_rule(self, rule: Rule):
        """Add a logical rule."""
        self.rules.append(rule)
    
    def add_consistency_constraint(self, s1: str, p1: str, p2: str):
        """
        Add constraint: subject s1 cannot have both p1 and NOT p2.
        Example: something cannot be "alive" and "dead" simultaneously.
        """
        self.consistency_constraints.append((s1, p1, p2))
    
    def _check_consistency(self, fact: Fact) -> bool:
        """Check if new fact violates any constraints."""
        
        for subject, pred1, pred2 in self.consistency_constraints:
            if fact.subject == subject:
                # If this fact is about pred1, check pred2 doesn't exist
                if fact.predicate == pred1:
                    for existing in self.facts:
                        if existing.subject == subject and existing.predicate == pred2:
                            return False
        
        return True
    
    def forward_chain(self, max_new_facts: int = 100) -> int:
        """
        Forward chaining: Apply all rules repeatedly until no new facts.
        
        Returns: Number of new facts derived
        """
        
        new_facts_total = 0
        
        for iteration in range(self.max_iterations):
            new_facts_this_round = []
            
            # Try each rule
            for rule in self.rules:
                if rule.rule_type != "forward":
                    continue
                
                # Try to apply rule
                derived = rule.apply(self.facts)
                
                if derived and derived not in self.facts:
                    if self._check_consistency(derived):
                        new_facts_this_round.append(derived)
                        new_facts_total += 1
            
            # Add all new facts
            for fact in new_facts_this_round:
                self.facts.add(fact)
                self.inference_history.append(fact)
            
            # Stop if no new facts or reached limit
            if len(new_facts_this_round) == 0 or new_facts_total >= max_new_facts:
                break
        
        return new_facts_total
    
    def backward_chain(self, goal: Fact, depth: int = 5) -> bool:
        """
        Backward chaining: Try to prove a goal from existing facts.
        
        Returns: True if goal can be proven, False otherwise
        """
        
        if depth == 0:
            return False
        
        # Check if goal already exists
        if goal in self.facts:
            return True
        
        # Try each rule
        for rule in self.rules:
            if rule.rule_type != "backward":
                continue
            
            if rule.consequent == goal:
                # Try to prove all antecedents
                all_antecedents_proven = True
                for antecedent in rule.antecedents:
                    if not self.backward_chain(antecedent, depth - 1):
                        all_antecedents_proven = False
                        break
                
                if all_antecedents_proven:
                    return True
        
        return False
    
    def query(self, subject: str, predicate: str = None) -> List[Fact]:
        """
        Query knowledge base for facts matching pattern.
        """
        
        results = []
        for fact in self.facts:
            if fact.subject == subject:
                if predicate is None or fact.predicate == predicate:
                    results.append(fact)
        
        return sorted(results, key=lambda f: f.confidence, reverse=True)
    
    def get_uncertainty_metrics(self) -> Dict[str, float]:
        """
        Compute uncertainty metrics of current knowledge base.
        """
        
        if not self.facts:
            return {"avg_confidence": 0.0, "min_confidence": 0.0, "max_confidence": 0.0}
        
        confidences = [f.confidence for f in self.facts]
        
        return {
            "avg_confidence": sum(confidences) / len(confidences),
            "min_confidence": min(confidences),
            "max_confidence": max(confidences),
            "total_facts": len(self.facts),
            "derived_facts": len([f for f in self.facts if f.source.startswith("derived")])
        }
    
    def get_inference_explanation(self, fact: Fact) -> List[str]:
        """
        Get explanation chain for how a fact was derived.
        """
        
        explanation = [f"{fact.subject} {fact.predicate} {fact.obj} (confidence: {fact.confidence:.2f})"]
        explanation.append(f"Source: {fact.source}")
        
        return explanation
    
    def to_dict(self) -> Dict:
        """Serialize knowledge base."""
        return {
            "facts": [f.to_dict() for f in self.facts],
            "metrics": self.get_uncertainty_metrics()
        }


class ReasoningEngine:
    """
    High-level reasoning interface combining symbolic operations.
    """
    
    def __init__(self):
        self.kb = KnowledgeBase()
        self.memory: Dict[str, Any] = {}
    
    def ingest_neural_output(self, neural_structured: Dict) -> None:
        """
        Convert neural output to facts and add to knowledge base.
        
        Args:
            neural_structured: Output from NeuralSymbolicBridge
        """
        
        entities = neural_structured.get("entities", [])
        relations = neural_structured.get("relations", [])
        
        # Add entities as facts: entity(X) or type(X, entity_type)
        for entity in entities:
            fact = Fact(
                subject=entity["text"],
                predicate="is_entity",
                obj="true",
                confidence=entity["confidence"],
                source="neural"
            )
            self.kb.add_fact(fact)
        
        # Add relations as facts: relation(X, Y, rel_type)
        for rel in relations:
            fact = Fact(
                subject=rel["subject"],
                predicate=rel["relation"],
                obj=rel["object"],
                confidence=rel["confidence"],
                source="neural"
            )
            self.kb.add_fact(fact)
    
    def add_domain_rules(self, rules: List[Rule]) -> None:
        """Add domain-specific rules for reasoning."""
        for rule in rules:
            self.kb.add_rule(rule)
    
    def reason(self, method: str = "forward") -> Dict:
        """
        Execute reasoning process.
        
        Args:
            method: "forward" for forward chaining, "backward" for backward chaining
            
        Returns:
            Reasoning results with metrics
        """
        
        if method == "forward":
            new_facts = self.kb.forward_chain()
        elif method == "backward":
            # This is query-based, so we'd need a goal
            new_facts = 0
        else:
            raise ValueError(f"Unknown reasoning method: {method}")
        
        metrics = self.kb.get_uncertainty_metrics()
        
        return {
            "method": method,
            "new_facts_derived": new_facts,
            "metrics": metrics,
            "knowledge_base": self.kb.to_dict()
        }
    
    def query_and_explain(self, subject: str, predicate: str = None) -> Dict:
        """
        Query with explanations.
        """
        
        results = self.kb.query(subject, predicate)
        
        explanations = []
        for fact in results:
            explanations.append({
                "fact": fact.to_dict(),
                "chain": self.kb.get_inference_explanation(fact)
            })
        
        return {
            "subject": subject,
            "predicate": predicate,
            "results": explanations,
            "count": len(results)
        }
