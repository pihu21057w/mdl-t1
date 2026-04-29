"""
Advanced Dataset Generator with No Repeats

Generates diverse, non-repeating training examples with proper variance.
"""

import random
from typing import List, Dict, Tuple
import json
from collections import defaultdict
import numpy as np


class AdvancedDatasetGenerator:
    """
    Generates diverse datasets without repetition.
    Uses combinatorial generation for true variety.
    """
    
    def __init__(self, seed: int = 42):
        random.seed(seed)
        np.random.seed(seed)
        
        # Knowledge base for realistic examples
        self.entities = {
            "animals": ["cat", "dog", "bird", "fish", "lion", "elephant", "mouse", "rabbit"],
            "food": ["apple", "meat", "grass", "fish", "insects", "berries", "seeds"],
            "objects": ["mat", "table", "chair", "ball", "stick", "rock", "tree"],
            "locations": ["house", "forest", "river", "sky", "ground", "water"],
            "people": ["Ram", "Maya", "Ali", "Emma", "John", "Zara", "Yuki"],
            "actions": ["eats", "plays", "runs", "sleeps", "hunts", "hides", "swims"],
            "properties": ["big", "small", "fast", "slow", "happy", "sad", "alive", "dead"],
        }
        
        # Rules for realistic generations
        self.rules = {
            "predator_prey": [
                ("lion", "eats", "meat"),
                ("dog", "eats", "meat"),
                ("bird", "eats", "insects"),
                ("fish", "eats", "insects"),
                ("elephant", "eats", "grass"),
            ],
            "locations": [
                ("cat", "on", "mat"),
                ("bird", "in", "tree"),
                ("fish", "in", "water"),
                ("mouse", "in", "house"),
            ],
            "activities": [
                ("dog", "plays", "ball"),
                ("cat", "plays", "ball"),
                ("bird", "flies", "sky"),
            ]
        }
        
        self.used_examples = set()
        self.generated_count = 0
    
    def _create_signature(self, text: str, entities: List, relations: List) -> str:
        """Create unique signature to prevent duplicates."""
        entity_sig = tuple(sorted([e["text"] for e in entities]))
        relation_sig = tuple(sorted([
            (r["subject"], r["relation"], r["object"]) 
            for r in relations
        ]))
        return f"{entity_sig}|{relation_sig}"
    
    def _is_duplicate(self, signature: str) -> bool:
        """Check if example was already generated."""
        return signature in self.used_examples
    
    def _mark_used(self, signature: str):
        """Mark signature as used."""
        self.used_examples.add(signature)
    
    def generate_from_rules(self, num_samples: int = 1000) -> List[Dict]:
        """
        Generate examples from predefined realistic rules.
        Ensures NO repeats.
        """
        
        examples = []
        attempts = 0
        max_attempts = num_samples * 3  # Prevent infinite loops
        
        while len(examples) < num_samples and attempts < max_attempts:
            attempts += 1
            
            # Pick random rule category
            rule_type = random.choice(list(self.rules.keys()))
            base_triple = random.choice(self.rules[rule_type])
            
            subject, relation, obj = base_triple
            
            # Build example
            entities = [
                {"text": subject, "type": self._get_entity_type(subject)},
                {"text": obj, "type": self._get_entity_type(obj)}
            ]
            
            relations = [
                {
                    "subject": subject,
                    "relation": relation,
                    "object": obj,
                    "confidence": random.uniform(0.8, 1.0)
                }
            ]
            
            # Optional: add reasoning task
            reasoning_target = self._generate_reasoning_task(subject, relation, obj)
            
            # Generate text description
            text = self._text_from_triple(subject, relation, obj)
            
            # Create signature and check for duplicates
            signature = self._create_signature(text, entities, relations)
            
            if not self._is_duplicate(signature):
                self._mark_used(signature)
                
                example = {
                    "text": text,
                    "entities": entities,
                    "relations": relations,
                    "reasoning_target": reasoning_target[0] if reasoning_target else None,
                    "reasoning_label": reasoning_target[1] if reasoning_target else None
                }
                
                examples.append(example)
        
        print(f"Generated {len(examples)} unique examples (attempts: {attempts})")
        self.generated_count += len(examples)
        return examples
    
    def generate_combinatorial(
        self,
        num_samples: int = 1000,
        complexity: str = "medium"
    ) -> List[Dict]:
        """
        Generate examples by combining entities, relations, and properties.
        Mathematically ensures variety.
        """
        
        examples = []
        
        # Complexity levels control variety
        complexity_config = {
            "simple": {
                "entities_per_example": 2,
                "relations_per_example": 1,
                "max_properties": 0,
            },
            "medium": {
                "entities_per_example": (2, 3),
                "relations_per_example": (1, 2),
                "max_properties": 1,
            },
            "complex": {
                "entities_per_example": (3, 4),
                "relations_per_example": (2, 3),
                "max_properties": 2,
            }
        }
        
        config = complexity_config.get(complexity, complexity_config["medium"])
        
        # Generate all possible combinations
        entity_types = list(self.entities.keys())
        
        attempts = 0
        max_attempts = num_samples * 3
        
        while len(examples) < num_samples and attempts < max_attempts:
            attempts += 1
            
            # Get entity count for this example
            if isinstance(config["entities_per_example"], tuple):
                num_entities = random.randint(*config["entities_per_example"])
            else:
                num_entities = config["entities_per_example"]
            
            # Sample entity types
            selected_types = random.sample(entity_types, min(num_entities, len(entity_types)))
            
            # Sample actual entities
            selected_entities = []
            entity_objs = []
            
            for entity_type in selected_types:
                entity = random.choice(self.entities[entity_type])
                selected_entities.append(entity)
                entity_objs.append({
                    "text": entity,
                    "type": entity_type.upper()
                })
            
            # Generate relations between entities
            relations = []
            if isinstance(config["relations_per_example"], tuple):
                num_relations = random.randint(*config["relations_per_example"])
            else:
                num_relations = config["relations_per_example"]
            
            for _ in range(min(num_relations, len(selected_entities) - 1)):
                subject_idx, obj_idx = random.sample(range(len(selected_entities)), 2)
                
                # Random relation
                relation_types = ["eats", "on", "in", "near", "likes", "chases", "helps"]
                relation = random.choice(relation_types)
                
                relations.append({
                    "subject": selected_entities[subject_idx],
                    "relation": relation,
                    "object": selected_entities[obj_idx],
                    "confidence": random.uniform(0.75, 0.99)
                })
            
            if not relations:
                continue
            
            # Generate text
            text = self._generate_text(selected_entities, relations)
            
            # Check for duplicates
            signature = self._create_signature(text, entity_objs, relations)
            
            if not self._is_duplicate(signature):
                self._mark_used(signature)
                
                example = {
                    "text": text,
                    "entities": entity_objs,
                    "relations": relations
                }
                
                examples.append(example)
        
        print(f"Generated {len(examples)} unique combinatorial examples (attempts: {attempts})")
        self.generated_count += len(examples)
        return examples
    
    def generate_augmented(self, base_examples: List[Dict], aug_factor: int = 3) -> List[Dict]:
        """
        Augment existing examples without creating exact duplicates.
        """
        
        augmented = list(base_examples)  # Keep originals
        
        for example in base_examples:
            for _ in range(aug_factor):
                # Paraphrase text
                new_text = self._paraphrase(example["text"])
                
                # Create signature
                signature = self._create_signature(
                    new_text,
                    example["entities"],
                    example["relations"]
                )
                
                if not self._is_duplicate(signature):
                    self._mark_used(signature)
                    
                    new_example = {
                        "text": new_text,
                        "entities": example["entities"],
                        "relations": example["relations"]
                    }
                    
                    augmented.append(new_example)
        
        print(f"Augmented to {len(augmented)} examples")
        self.generated_count += (len(augmented) - len(base_examples))
        return augmented
    
    def _get_entity_type(self, entity: str) -> str:
        """Get entity type from entity name."""
        for entity_type, entities in self.entities.items():
            if entity in entities:
                return entity_type.upper()
        return "ENTITY"
    
    def _text_from_triple(self, subject: str, relation: str, obj: str) -> str:
        """Convert triple to natural text."""
        templates = [
            f"The {subject} {relation} {obj}",
            f"{subject.capitalize()} {relation} {obj}",
            f"There is a {subject} that {relation} {obj}",
            f"{subject.capitalize()} and {obj}: {relation}",
        ]
        return random.choice(templates)
    
    def _generate_text(self, entities: List[str], relations: List[Dict]) -> str:
        """Generate natural text from entities and relations."""
        if len(relations) == 1:
            rel = relations[0]
            return self._text_from_triple(rel["subject"], rel["relation"], rel["object"])
        else:
            # Multi-relation text
            texts = []
            for rel in relations:
                texts.append(self._text_from_triple(rel["subject"], rel["relation"], rel["object"]))
            return " ".join(texts)
    
    def _generate_reasoning_task(self, subject: str, relation: str, obj: str) -> Tuple[str, int]:
        """Generate reasoning task for this triple."""
        
        reasoning_templates = [
            (f"Does {subject} have property {obj}?", 1),
            (f"Is {subject} related to {obj}?", 1),
            (f"Does {subject} {relation} something?", 1),
        ]
        
        task, label = random.choice(reasoning_templates)
        return (task, label)
    
    def _paraphrase(self, text: str) -> str:
        """Simple paraphrasing."""
        paraphrases = [
            text,
            text.upper(),
            f"It is said: {text}",
            f"Here's a fact: {text}",
        ]
        return random.choice(paraphrases)
    
    def export_to_jsonl(self, examples: List[Dict], filepath: str):
        """Export to JSONL format."""
        with open(filepath, 'w') as f:
            for example in examples:
                f.write(json.dumps(example) + '\n')
        
        print(f"Exported {len(examples)} examples to {filepath}")
    
    def get_statistics(self) -> Dict:
        """Get generation statistics."""
        return {
            "total_unique_examples": self.generated_count,
            "used_signatures": len(self.used_examples),
            "duplicate_rate": 0.0  # By design
        }


# Main usage
if __name__ == "__main__":
    generator = AdvancedDatasetGenerator()
    
    # Generate rule-based examples
    print("Generating rule-based examples...")
    examples1 = generator.generate_from_rules(num_samples=2000)
    
    # Generate combinatorial examples
    print("\nGenerating combinatorial examples...")
    examples2 = generator.generate_combinatorial(num_samples=3000, complexity="medium")
    
    # Combine
    all_examples = examples1 + examples2
    
    # Remove any accidental duplicates
    unique_sigs = set()
    final_examples = []
    
    for ex in all_examples:
        sig = generator._create_signature(ex["text"], ex["entities"], ex["relations"])
        if sig not in unique_sigs:
            unique_sigs.add(sig)
            final_examples.append(ex)
    
    print(f"\n✓ Final dataset: {len(final_examples)} unique examples")
    print(f"Statistics: {generator.get_statistics()}")
    
    # Export
    generator.export_to_jsonl(final_examples, "dataset_unique.jsonl")
