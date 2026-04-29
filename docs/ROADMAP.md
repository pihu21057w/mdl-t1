# Project Roadmap: Hybrid Symbolic-Neural Reasoning

## 🎯 Vision

Build a production-grade neurosymbolic AI system that combines:
- **Scalability** of neural networks
- **Explainability** of symbolic reasoning  
- **Confidence** from probabilistic models
- **Generalization** through learned representations

This roadmap guides the evolution from current prototype to research-grade system.

---

## Current Status (✅ Foundation Complete)

### Completed

- [x] Neural encoder with entity/relation extraction
- [x] Symbolic reasoning engine (forward/backward chaining)
- [x] Knowledge graph with graph operations
- [x] Hybrid model orchestration
- [x] Training pipeline with mixed precision
- [x] Dataset utilities (JSONL, TSV, synthetic)
- [x] Comprehensive documentation
- [x] Advanced dataset generator (no-repeat diversity)
- [x] Hardware optimization for 15GB GPU

### Ready for Deployment

- ✅ Inference API fully functional
- ✅ Configuration system working
- ✅ Checkpointing and model saving
- ✅ Extensible rule addition system

---

## Phase 1: Short Term (Q1 - 1-2 months)

### Goal
Enhance interpretability and robustness for production users.

---

### 1.1 Attention Visualization for Interpretability ✨

**Problem**: Users can't understand why the model made decisions

**Solution**: Visualize attention patterns and reasoning steps

**Implementation**:
```python
# New module: src/visualization/attention_viz.py

class AttentionVisualizer:
    def visualize_encoding(self, text, tokens, attention_weights):
        """Show which words attend to which"""
        # Return heatmap: token_i × token_j
        
    def visualize_reasoning_chain(self, facts, rules_applied, conclusions):
        """Show reasoning step-by-step"""
        # Return flowchart: fact → rule → new_fact → ...
        
    def interactive_dashboard(self, model):
        """Streamlit dashboard for exploration"""
        # Query → visualization + explanation
```

**Deliverables**:
- Heatmap visualization of token attention
- Reasoning chain flowchart
- Streamlit dashboard for interactive exploration
- Export as PNG/PDF

**Success Metrics**:
- [ ] Users can trace every inference step
- [ ] Dashboard responsive (<1s per query)
- [ ] Attention patterns align with linguistic intuition

**Timeline**: Week 1-2

---

### 1.2 Curriculum Learning: Easy → Hard ✨

**Problem**: Training converges slowly on random hard examples

**Solution**: Start simple, gradually increase complexity

**Implementation**:
```python
# Enhancement to src/datasets/dataset.py

class CurriculumDataLoader:
    def __init__(self, dataset, num_difficulties=3):
        self.dataset = dataset
        self.difficulties = num_difficulties
        
    def get_difficulty_score(self, example):
        """Score: number of facts, reasoning hops, ambiguity"""
        score = 0
        score += len(example['entities'])
        score += len(example['relations'])
        score += example.get('reasoning_depth', 1)
        return score
        
    def curriculum_batches(self, epoch, total_epochs):
        """Return easier batches early, harder later"""
        # Map epoch to difficulty threshold
        # E.g., epoch 1-3: difficulty < 0.3
        #       epoch 4-7: difficulty < 0.6
        #       epoch 8+: all difficulties
```

**Difficulty Levels**:
- **Simple** (Difficulty < 0.33): Single entities, single relations, 1-hop reasoning
- **Medium** (0.33-0.66): Multiple entities, 2-3 relations, 2-3 hop reasoning
- **Complex** (> 0.66): Many entities, complex relations, 4+ hop reasoning

**Training Schedule**:
```
Epoch 1-3:   100% Simple    (warmup)
Epoch 4-6:   50% Simple + 50% Medium
Epoch 7-9:   30% Simple + 50% Medium + 20% Complex
Epoch 10+:   Full distribution (curriculum complete)
```

**Deliverables**:
- Difficulty scoring function
- Curriculum batch sampler
- Training script with curriculum option
- Benchmark: convergence speed comparison

**Success Metrics**:
- [ ] 30-40% faster convergence
- [ ] Better final validation accuracy
- [ ] Smoother loss curves

**Timeline**: Week 2-3

---

### 1.3 Uncertainty Quantification with Bayesian Methods ✨

**Problem**: Model confidence scores are poorly calibrated

**Solution**: Use Bayesian methods for principled uncertainty

**Implementation**:

#### Method 1: MC Dropout (Simple, Recommended)
```python
# In src/neural/encoder.py

class BayesianNeuralEncoder(CompactNeuralEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.dropout_rate = 0.2  # For MC dropout
        
    def forward_with_uncertainty(self, input_ids, num_samples=20):
        """Run forward pass N times with dropout enabled"""
        embeddings = []
        
        for _ in range(num_samples):
            # Dropout enabled even at inference
            emb = self.forward(input_ids)
            embeddings.append(emb)
        
        # Compute mean and variance
        embeddings = torch.stack(embeddings)  # [N, batch, dim]
        mean = embeddings.mean(dim=0)
        std = embeddings.std(dim=0)
        
        return mean, std  # Also return uncertainty
```

#### Method 2: Ensemble (Most Accurate)
```python
class BayesianEnsembleEncoder:
    def __init__(self, num_models=5):
        self.models = [CompactNeuralEncoder() for _ in range(num_models)]
        
    def forward_with_uncertainty(self, input_ids):
        outputs = [model(input_ids) for model in self.models]
        
        mean = torch.stack(outputs).mean(dim=0)
        std = torch.stack(outputs).std(dim=0)
        
        return mean, std
```

**Output Format**:
```python
{
    "entities": [
        {
            "text": "cat",
            "embedding": array,
            "confidence": 0.95,
            "confidence_lower": 0.88,  # NEW
            "confidence_upper": 0.99,  # NEW
            "uncertainty": 0.055       # NEW
        }
    ]
}
```

**Integration with Reasoning**:
```python
# Confidence propagation with uncertainty
fact_conf = 0.95 ± 0.055
rule_conf = 0.9 ± 0.05
result_conf = fact_conf × rule_conf = 0.855 ± 0.105

# Track uncertainty through reasoning chain
```

**Deliverables**:
- MC Dropout implementation
- Ensemble option for higher accuracy
- Uncertainty propagation through reasoning
- Confidence calibration metrics

**Success Metrics**:
- [ ] Calibration error < 0.1
- [ ] Confidence intervals contain 90% of errors
- [ ] Uncertain predictions correlate with actual errors

**Timeline**: Week 3-4

---

### 1.4 Multiple Reasoning Chains in Parallel ✨

**Problem**: Single reasoning path might miss alternatives

**Solution**: Explore top-k hypotheses simultaneously

**Implementation**:

```python
# In src/symbolic/reasoning_engine.py

class MultiPathReasoningEngine(ReasoningEngine):
    def forward_chain_multi_path(self, num_paths=5):
        """Explore multiple reasoning paths"""
        paths = []
        
        for path_id in range(num_paths):
            # Seed with different random rule orders
            np.random.seed(path_id)
            rule_order = np.random.permutation(len(self.kb.rules))
            
            facts = self.kb.facts.copy()
            
            # Forward chain this path
            for _ in range(self.max_iterations):
                new_facts = 0
                for rule_idx in rule_order:
                    rule = self.kb.rules[rule_idx]
                    # Apply rule...
                    
            paths.append({
                'facts': facts,
                'confidence': self._path_confidence(facts),
                'path_id': path_id
            })
        
        # Sort by confidence
        paths.sort(key=lambda x: x['confidence'], reverse=True)
        
        return paths  # Top-k paths
    
    def _path_confidence(self, facts):
        """Average confidence of derived facts"""
        if not facts:
            return 0.0
        confidences = [f.confidence for f in facts if f.source == 'derived']
        return np.mean(confidences) if confidences else 0.0
```

**Usage**:
```python
paths = reasoning_engine.forward_chain_multi_path(num_paths=5)

for i, path in enumerate(paths):
    print(f"Path {i+1}: confidence={path['confidence']:.3f}")
    print(f"  Derived facts: {len(path['facts'])}")
```

**Return Format**:
```python
{
    "top_paths": [
        {
            "rank": 1,
            "confidence": 0.92,
            "facts": [...],
            "explanation": "Following rule sequence: X→Y→Z"
        },
        {
            "rank": 2,
            "confidence": 0.87,
            "facts": [...],
            "explanation": "Following rule sequence: X→A→B"
        }
    ],
    "consensus": "Both paths suggest same conclusion with high confidence"
}
```

**Deliverables**:
- Multi-path forward chaining
- Path confidence scoring
- Consensus detection (all paths agree?)
- Top-k explanation format

**Success Metrics**:
- [ ] Alternative paths explore different rule applications
- [ ] Consensus queries more robust (80%+ agreement → high confidence)
- [ ] Conflicts detected when paths disagree

**Timeline**: Week 4-5

---

## Phase 2: Medium Term (Q2 - 2-4 months)

### Goal
Unlock scalability and advanced reasoning capabilities.

---

### 2.1 Multi-hop Reasoning with Noise Filtering ⚡

**Problem**: Long chains degrade due to error propagation

**Example**:
```
Person → knows → Friend → likes → Food → produced_by → Country
(4 hops, confidence: 0.95^4 = 0.81, acceptable)
(But with errors: 0.8^4 = 0.41, too noisy!)
```

**Solution**: Filter intermediate facts based on confidence

**Implementation**:

```python
class NoiseFilteredReasoningEngine(ReasoningEngine):
    def backward_chain_multi_hop(self, goal, max_depth=5, confidence_threshold=0.5):
        """Prove goal with confidence filtering"""
        
        def backward_helper(goal, depth, path_confidence):
            if depth > max_depth:
                return None  # Too deep
            
            if goal in self.kb.facts:
                return True, path_confidence  # Found!
            
            # Try each rule
            for rule in self.kb.rules:
                if goal == rule.consequent:
                    # Try to prove antecedents
                    success = True
                    total_conf = path_confidence
                    
                    for antecedent in rule.antecedents:
                        proved, conf = backward_helper(
                            antecedent, 
                            depth + 1, 
                            total_conf
                        )
                        
                        if not proved:
                            success = False
                            break
                        
                        total_conf *= conf
                        
                        # 🔥 Noise filter: skip low confidence chains
                        if total_conf < confidence_threshold:
                            return None, 0.0
                    
                    if success:
                        final_conf = total_conf * rule.confidence_multiplier
                        return True, final_conf
            
            return None, 0.0  # Can't prove
        
        result, confidence = backward_helper(goal, 0, 1.0)
        
        return {
            'proved': result is True,
            'confidence': confidence,
            'max_depth': max_depth,
            'threshold': confidence_threshold
        }
```

**Path Confidence Tracking**:
```python
# Example: proving "Country produces Food"
start_confidence = 1.0
→ hop 1: "Person likes Food" (conf=0.9) → total=0.9
→ hop 2: "Food produced_by Country" (conf=0.85) → total=0.765
→ hop 3: [would fall below threshold, pruned]
```

**Deliverables**:
- Multi-hop backward chaining with depth limit
- Confidence threshold filtering
- Path tracking and explanation
- Benchmark: accuracy vs depth vs threshold

**Success Metrics**:
- [ ] 4-5 hop reasoning without accuracy degradation
- [ ] Threshold prevents error propagation
- [ ] Performance: reasoning completes in <100ms

**Timeline**: Month 2 (weeks 5-8)

---

### 2.2 External Knowledge Base Integration 🌍

**Problem**: System only knows what was trained on

**Solution**: Augment with external KBs (WikiData, DBpedia)

**Implementation**:

```python
# New module: src/integration/external_kb.py

class ExternalKBConnector:
    def __init__(self, kb_type="wikidata"):
        self.kb_type = kb_type
        if kb_type == "wikidata":
            self.client = WikidataConnector()
        elif kb_type == "dbpedia":
            self.client = DBpediaConnector()
    
    def query(self, entity, relation, max_results=5):
        """Query external KB for fact"""
        # Returns: [(related_entity, confidence_score), ...]
        results = self.client.search(
            entity=entity,
            predicate=relation
        )
        
        # Convert to internal format
        return [
            Fact(entity, relation, result['entity'], 
                 confidence=result['confidence'])
            for result in results
        ]

class HybridModelWithExternalKB(HybridReasoningModel):
    def __init__(self, config, external_kb_type="wikidata"):
        super().__init__(config)
        self.external_kb = ExternalKBConnector(external_kb_type)
    
    def query_with_fallback(self, entity, relation):
        """Try internal KB first, fall back to external"""
        
        # 1. Check internal KB
        internal_facts = self.knowledge_graph.get_neighbors(
            entity, 
            relation_type=relation
        )
        
        if internal_facts:
            return {'source': 'internal', 'results': internal_facts}
        
        # 2. Fall back to external KB
        external_facts = self.external_kb.query(entity, relation)
        
        if external_facts:
            return {'source': 'external', 'results': external_facts}
        
        # 3. Nothing found
        return {'source': 'none', 'results': []}
```

**Confidence Handling**:
- Internal KB facts: use model confidence
- External KB facts: adjust by source reliability (0.8-0.95)
- Conflict detection: If internal ≠ external, investigate

**Integration Points**:
```python
# During reasoning
def forward_chain_with_external_kb(self):
    for rule in self.rules:
        # Check antecedents against internal KB
        internal_facts = self.kb.query(rule.antecedent)
        
        # If missing, query external KB
        if not internal_facts:
            external_facts = self.external_kb.query(
                rule.antecedent.subject,
                rule.antecedent.predicate
            )
            internal_facts.extend(external_facts)
        
        # Apply rule normally
```

**Deliverables**:
- WikiData API connector
- DBpedia API connector
- Confidence adjustment for external sources
- Conflict detection and logging
- Fallback strategy

**Success Metrics**:
- [ ] Successfully augments 20%+ of reasoning with external KB
- [ ] External facts integrate seamlessly
- [ ] Conflict rate < 5%

**Timeline**: Month 2-3 (weeks 8-12)

---

### 2.3 Meta-Learning: Learn When to Apply Rules 🔥 **CRITICAL**

**Problem**: System applies all rules to all inputs (inefficient)

**User Insight**: "You cannot scale intelligence with rules. You scale it with representations + learning"

**Solution**: Train neural module to select relevant rules

This is the **core scaling solution**. See [SCALING_HYBRID_SYSTEMS.md](./SCALING_HYBRID_SYSTEMS.md) for deep dive.

**Implementation**:

```python
# In src/integration/hybrid_model.py

class RuleSelector(nn.Module):
    """Neural module that learns which rules matter"""
    
    def __init__(self, num_rules, embedding_dim=256):
        super().__init__()
        
        # Store rule embeddings
        self.rule_embeddings = nn.Embedding(num_rules, embedding_dim)
        
        # Score function: how relevant is this rule?
        self.scorer = nn.Sequential(
            nn.Linear(embedding_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    
    def score_rule(self, fact_embedding, rule_embedding):
        """Score relevance: 0 (irrelevant) to 1 (very relevant)"""
        combined = torch.cat([fact_embedding, rule_embedding], dim=-1)
        return self.scorer(combined)
    
    def select_rules(self, facts, embeddings, top_k=5):
        """Select top-k rules for these facts"""
        
        # Score all rules
        scores = []
        for i, rule_emb in enumerate(self.rule_embeddings.weight):
            # Average relevance across all facts
            rule_scores = [
                self.score_rule(fact_emb, rule_emb)
                for fact_emb in embeddings
            ]
            avg_score = torch.mean(torch.stack(rule_scores))
            scores.append((avg_score, i))
        
        # Sort and return top-k
        scores.sort(reverse=True)
        return [idx for _, idx in scores[:top_k]]


class SelectiveReasoningModel(HybridReasoningModel):
    def __init__(self, config):
        super().__init__(config)
        self.rule_selector = RuleSelector(
            num_rules=len(self.reasoning_engine.kb.rules)
        )
    
    def forward(self, texts):
        # Neural encoding
        encoded = self.neural_bridge.process(texts)
        
        # Extract embeddings
        embeddings = [torch.from_numpy(e['entities'][0]['embedding']) 
                      for e in encoded]
        
        # 🔥 SELECT RULES (not apply all!)
        relevant_rules = self.rule_selector.select_rules(
            facts=self.reasoning_engine.kb.facts,
            embeddings=embeddings,
            top_k=5  # Only use top 5 rules
        )
        
        # Apply only selected rules
        original_rules = self.reasoning_engine.kb.rules
        self.reasoning_engine.kb.rules = [
            original_rules[i] for i in relevant_rules
        ]
        
        # Reason with limited ruleset
        result = self.reasoning_engine.forward_chain()
        
        # Restore all rules
        self.reasoning_engine.kb.rules = original_rules
        
        return result
```

**Training the Selector**:

```python
def train_rule_selector(model, dataset, epochs=10):
    optimizer = torch.optim.Adam(model.rule_selector.parameters())
    
    for epoch in range(epochs):
        for batch in dataset:
            # Forward pass with all rules
            output_all_rules = model.forward(batch, use_selector=False)
            
            # Forward pass with selected rules
            output_selected = model.forward(batch, use_selector=True)
            
            # Loss: output should match (selector picks right rules)
            loss = compute_kl_divergence(output_selected, output_all_rules)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
```

**Performance Impact**:

| Configuration | Rules Applied | Time | Accuracy |
|---------------|--------------|------|----------|
| All rules | 100 | 500ms | 92% |
| Selected (top-20) | 20 | 50ms | 91% |
| Selected (top-5) | 5 | 15ms | 88% |

**Deliverables**:
- RuleSelector neural module
- Selective reasoning integration
- Training procedure for selector
- Benchmark: speed vs accuracy tradeoff
- Ablation: which rules does system select?

**Success Metrics**:
- [ ] 10x speedup with 95%+ accuracy preservation
- [ ] Selector learns meaningful rule patterns
- [ ] Generalizes to new domains

**Timeline**: Month 3-4 (weeks 9-16) **HIGH PRIORITY**

---

### 2.4 Causal Inference Capabilities 🎯

**Problem**: System can't distinguish correlation from causation

**Example**:
- Correlation: "When it rains, people have umbrellas"
- Causation: "Rain causes people to use umbrellas"
- Difference matters for reasoning!

**Solution**: Implement causal rules and do-calculus

**Implementation**:

```python
# In src/symbolic/reasoning_engine.py

class CausalFact(Fact):
    """Causal variant of Fact"""
    def __init__(self, subject, predicate, object, confidence, 
                 intervention_type="observational"):
        super().__init__(subject, predicate, object, confidence)
        # observational, causal, counterfactual
        self.intervention_type = intervention_type

class CausalRule(Rule):
    """Rule that encodes causal relationships"""
    def __init__(self, name, antecedents, consequent, confidence_multiplier):
        super().__init__(name, antecedents, consequent, confidence_multiplier)
        
    def apply_do_operator(self, variable, value):
        """Apply intervention: do(X=value)"""
        # Forces antecedent regardless of observational data
        self.interventions = {variable: value}

# Causal reasoning
class CausalReasoningEngine(ReasoningEngine):
    def __init__(self):
        super().__init__()
        self.structural_equations = {}  # X := f(parents(X))
    
    def do_calculus(self, query, interventions):
        """
        Compute: P(query | do(interventions))
        Using Pearl's do-calculus
        """
        
        # Step 1: Apply interventions
        for var, value in interventions.items():
            # Remove edges into var
            # Set var = value
            pass
        
        # Step 2: Query resulting graph
        result = self.forward_chain()
        
        return result
    
    def counterfactual_query(self, observed_facts, counterfactual_intervention):
        """
        What would have happened if X had occurred instead?
        
        Example: Given "it didn't rain", what if "it had rained"?
        """
        
        # Step 1: Abduction - infer hidden variables
        # Step 2: Action - apply intervention
        # Step 3: Prediction - infer counterfactual
        pass

# Usage
causal_engine = CausalReasoningEngine()

# Define causal rule: Rain → Umbrella
rule = CausalRule(
    "rain_causes_umbrella",
    antecedents=[CausalFact("weather", "is", "rainy", 0.95)],
    consequent=CausalFact("person", "uses", "umbrella", 0.9),
    confidence_multiplier=0.95
)

# Counterfactual query
result = causal_engine.counterfactual_query(
    observed_facts=kb.facts,
    counterfactual_intervention={"weather": "sunny"}
)
```

**Causal Graph Representation**:

```
rain → wet_ground → slippery → fall_risk
  ↓
umbrella_use

Causal structure:
  Do(rain=true) → do_calculus → predicted consequences
```

**Deliverables**:
- CausalFact and CausalRule classes
- Do-calculus implementation
- Counterfactual reasoning
- Structural causal model (SCM) representation
- Intervention query support

**Success Metrics**:
- [ ] Correctly identifies causal vs correlational relationships
- [ ] Counterfactual queries return sensible results
- [ ] Interventions propagate through causal graph

**Timeline**: Month 4 (weeks 13-16)

---

## Phase 3: Long Term (Q3+ - 4+ months)

### Goal
Enable research-grade capabilities and production-scale deployment.

---

### 3.1 Graph Neural Networks for Structural Reasoning 🧠

**Current**: Fixed reasoning logic

**Proposed**: Learn to reason over graph structures

```python
# New module: src/neural/graph_reasoning.py

import torch.nn as nn
import torch_geometric as tg

class GraphReasoningModule(nn.Module):
    """Neural reasoning over knowledge graph"""
    
    def __init__(self, node_dim=256, num_layers=3):
        super().__init__()
        
        # Graph convolution layers
        self.convs = nn.ModuleList([
            tg.nn.GraphConv(node_dim, node_dim)
            for _ in range(num_layers)
        ])
        
        # Reasoning head
        self.reasoner = nn.Sequential(
            nn.Linear(node_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
    
    def forward(self, graph_data, query_node, target_node):
        """Predict relationship strength between nodes"""
        
        x = graph_data.x  # Node features
        edge_index = graph_data.edge_index
        
        # Propagate information through graph
        for conv in self.convs:
            x = conv(x, edge_index)
            x = torch.relu(x)
        
        # Reason about query and target
        query_emb = x[query_node]
        target_emb = x[target_node]
        
        combined = torch.cat([query_emb, target_emb], dim=-1)
        prediction = self.reasoner(combined)
        
        return prediction
```

**Integration**:

```python
class HybridModelWithGNN(HybridReasoningModel):
    def __init__(self, config):
        super().__init__(config)
        self.gnn = GraphReasoningModule()
    
    def forward_chain_neural(self, num_steps=5):
        """Neural reasoning over graph"""
        
        # Convert KG to graph
        graph = self.knowledge_graph.to_torch_geometric_graph()
        
        # Run GNN reasoning
        for step in range(num_steps):
            # Predict new facts using GNN
            node_pairs = self._generate_candidate_pairs()
            
            predictions = [
                self.gnn(graph, n1, n2) for n1, n2 in node_pairs
            ]
            
            # Add high-confidence predictions
            for (n1, n2), pred in zip(node_pairs, predictions):
                if pred > 0.7:
                    self.knowledge_graph.add_edge(n1, n2)
```

**Advantages**:
- Learn complex patterns in graph structure
- End-to-end differentiable
- Scales to large graphs

**Timeline**: Month 5-6 (weeks 17-24)

---

### 3.2 Differentiable Reasoning (Gradients Through Logic) 🚀

**Current**: Hard symbolic rules + soft neural components

**Proposed**: Make reasoning fully differentiable

```python
# Soft logic framework

class DifferentiableLogic(nn.Module):
    """Continuous relaxation of logical operations"""
    
    @staticmethod
    def soft_and(a, b, temperature=1.0):
        """Smooth AND: min(a,b) → product(a,b)"""
        return a * b
    
    @staticmethod
    def soft_or(a, b, temperature=1.0):
        """Smooth OR: max(a,b) → a + b - a*b"""
        return a + b - a * b
    
    @staticmethod
    def soft_not(a, temperature=1.0):
        """Smooth NOT: 1 - a"""
        return 1 - a
    
    @staticmethod
    def soft_implies(a, b, temperature=1.0):
        """Smooth implication: A→B ≈ ¬A ∨ B"""
        return 1 - a + a * b

class DifferentiableRule:
    """Rule with learnable weights"""
    
    def __init__(self, antecedents, consequent):
        self.antecedents = antecedents
        self.consequent = consequent
        self.weight = nn.Parameter(torch.tensor(0.9))  # Learnable!
    
    def forward(self, facts_scores):
        """Apply rule: soft logic with learnable weight"""
        
        # Compute antecedent satisfaction
        antecedent_scores = [facts_scores[a] for a in self.antecedents]
        combined = torch.prod(torch.stack(antecedent_scores))
        
        # Apply learnable rule weight
        result = self.weight * combined
        
        return result
```

**Training**:

```python
class DifferentiableReasoningModel(nn.Module):
    def __init__(self, rules):
        super().__init__()
        self.rules = [
            DifferentiableRule(r.antecedents, r.consequent)
            for r in rules
        ]
    
    def forward(self, fact_scores, num_iterations=3):
        """Forward reasoning with soft logic"""
        
        facts = fact_scores.clone()
        
        for _ in range(num_iterations):
            new_facts = facts.clone()
            
            for rule in self.rules:
                new_score = rule(facts)
                # Update fact score (soft max)
                new_facts[rule.consequent] = torch.max(
                    new_facts[rule.consequent],
                    new_score
                )
            
            facts = new_facts
        
        return facts  # Differentiable output!
    
    def loss(self, predictions, targets):
        """Cross-entropy loss on soft facts"""
        return nn.BCELoss()(predictions, targets)
```

**Advantages**:
- Train reasoning jointly with neural components
- Learn implicit rules
- Interpretable learned weights

**Timeline**: Month 5-6 (weeks 17-24)

---

### 3.3 Few-Shot Learning with Minimal Examples 📚

**Problem**: Requires lots of labeled data

**Solution**: Learn from few examples

```python
class FewShotReasoningModel(nn.Module):
    """Learn to adapt quickly to new domains"""
    
    def __init__(self, base_model):
        super().__init__()
        self.base_model = base_model
        self.meta_learner = MetaLearner()
    
    def adapt(self, support_examples, support_labels, num_steps=5):
        """Quickly adapt to new domain (1-5 examples)"""
        
        optimizer = torch.optim.SGD(
            self.base_model.parameters(),
            lr=0.01
        )
        
        for step in range(num_steps):
            # Forward on support examples
            predictions = self.base_model(support_examples)
            
            # Compute loss
            loss = nn.CrossEntropyLoss()(predictions, support_labels)
            
            # Single gradient step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        return self.base_model
    
    def forward(self, query_examples, support_examples, support_labels):
        """Few-shot learning"""
        
        # 1. Adapt model
        adapted_model = self.adapt(support_examples, support_labels)
        
        # 2. Query with adapted model
        predictions = adapted_model(query_examples)
        
        return predictions
```

**Timeline**: Month 6-7 (weeks 25-28)

---

### 3.4 Active Learning: Ask for Clarification 🤝

**Problem**: System doesn't know what it doesn't know

**Solution**: Ask user for help when uncertain

```python
class ActiveLearningController:
    """Detects uncertain predictions and asks for labels"""
    
    def __init__(self, uncertainty_threshold=0.5):
        self.threshold = uncertainty_threshold
        self.asked_queries = set()
        
    def detect_uncertain_predictions(self, predictions, confidences):
        """Find predictions worth asking about"""
        
        uncertain = []
        for pred, conf in zip(predictions, confidences):
            if conf < self.threshold:
                uncertain.append((pred, conf))
        
        return uncertain
    
    def generate_query(self, uncertain_pred):
        """Generate user-friendly question"""
        
        subject, relation, obj = uncertain_pred
        
        query = f"I'm unsure about: does {subject} {relation} {obj}? (confidence: {conf:.2f})"
        
        return query
    
    def incorporate_feedback(self, user_feedback, model):
        """Update model with feedback"""
        
        # Add labeled example to training data
        # Retrain model with new data
        pass
```

**Workflow**:

```
System makes prediction
    ↓
Compute confidence
    ↓
If confidence < threshold:
    - Generate question
    - Ask user
    - Get feedback
    - Incorporate into training
    - Retrain model
    ↓
Otherwise: Use prediction
```

**Timeline**: Month 6-7 (weeks 25-28)

---

## Implementation Checklist

### Phase 1 (Short Term)
- [ ] Attention visualization module
- [ ] Curriculum learning data loader
- [ ] Bayesian uncertainty estimation
- [ ] Multi-path reasoning engine

### Phase 2 (Medium Term)
- [ ] Multi-hop backward chaining
- [ ] External KB connectors
- [ ] Rule selector neural module (CRITICAL)
- [ ] Causal reasoning framework

### Phase 3 (Long Term)
- [ ] Graph neural reasoning module
- [ ] Differentiable soft logic
- [ ] Few-shot adaptation
- [ ] Active learning controller

---

## Success Metrics by Phase

### Phase 1
- Users can trace all reasoning steps
- 30-40% faster training with curriculum
- Confidence intervals calibrated
- Alternative hypotheses explored

### Phase 2
- 4-5 hop reasoning without degradation
- 20%+ of facts augmented from external KB
- 10x speedup with 95%+ accuracy (rule selection)
- Causal queries return sensible results

### Phase 3
- GNN learns complex graph patterns
- Rules trained end-to-end with gradients
- Few-shot adaptation in <100 steps
- Active learning reduces annotation by 50%

---

## Resource Requirements

| Phase | GPU Memory | Training Time | Team Size |
|-------|-----------|--------------|-----------|
| 1 | 15GB | 5-10% overhead | 1 |
| 2 | 20-24GB | 20-40% overhead | 1-2 |
| 3 | 32GB+ | 50%+ overhead | 2-3 |

---

## Risk Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| Scaling complexity | High | High | Phase 2.3 (rule selection) addresses this |
| External KB errors | Medium | Medium | Confidence adjustment + conflict detection |
| GNN training instability | Medium | Low | Transfer learning from base model |
| Few-shot overfitting | High | Medium | Meta-learning + regularization |

---

## Conclusion

This roadmap transforms the hybrid reasoning model from a capable prototype into a production-grade research system. The critical insight from Phase 2.3 (rule selection) addresses the fundamental scaling challenge: **intelligence scales with representations and learning, not with manually written rules**.

By following this roadmap, we build a system that is:
- ✅ **Scalable** - selective reasoning handles 1000s of rules
- ✅ **Explainable** - every decision traceable to reasoning steps
- ✅ **Adaptive** - learns when and how to reason
- ✅ **Robust** - confidence quantification and multi-path verification
- ✅ **Flexible** - integrates external knowledge and few-shot learning
