# Visual Guide: Hybrid Reasoning Model

## System Architecture Diagram

```
INPUT: "The cat is on the mat"
│
├─────────────────────────────────────────────────────┐
│                                                     │
│        🧠 NEURAL PERCEPTION LAYER                  │
│                                                     │
│  Tokenizer → MiniLM Encoder → Projector           │
│                                                     │
│  Output:                                           │
│  • Entities: [cat, mat]                           │
│  • Relations: [(cat, on, mat)]                     │
│  • Confidence: 0.92                                │
│                                                     │
└─────────────────────────┬───────────────────────────┘
                          │
                  ┌───────▼────────┐
                  │  STRUCTURED    │
                  │ REPRESENTATION │
                  └───────┬────────┘
                          │
├─────────────────────────────────────────────────────┐
│                                                     │
│        💾 KNOWLEDGE GRAPH LAYER                     │
│                                                     │
│  Nodes (Entities):           Edges (Relations):   │
│  ┌──────────┐               ┌──────────┐         │
│  │   cat    │──────on─────→ │   mat    │         │
│  │ embedding│               │ embedding│         │
│  │ conf:0.95│               │ conf:0.92│         │
│  └──────────┘               └──────────┘         │
│                                                     │
│  • Embeddings for similarity search               │
│  • Multi-hop path finding                          │
│  • Subgraph extraction                             │
│                                                     │
└─────────────────────────┬───────────────────────────┘
                          │
                  ┌───────▼────────┐
                  │  FACTS IN KB   │
                  │  (cat,on,mat)  │
                  └───────┬────────┘
                          │
├─────────────────────────────────────────────────────┐
│                                                     │
│        ⚙️  SYMBOLIC REASONING LAYER                │
│                                                     │
│  RULE: IF (X on Y)                                │
│        THEN (Y supports X)                        │
│        confidence = 0.9                            │
│                                                     │
│  Application:                                     │
│  • Match: (cat on mat) ✓                          │
│  • Derive: (mat supports cat)                     │
│  • Confidence: 0.92 × 0.9 = 0.828                │
│                                                     │
│  FORWARD CHAINING:                                │
│  Apply all rules until convergence                │
│                                                     │
│  NEW FACTS GENERATED ✓                            │
│                                                     │
└─────────────────────────┬───────────────────────────┘
                          │
                  ┌───────▼────────┐
                  │   FINAL KB     │
                  │  3 facts now   │
                  └───────┬────────┘
                          │
                  ┌───────▼─────────────────┐
                  │  QUERY: "Is cat alive?" │
                  │  (after more rules)     │
                  │  Answer: YES (0.83)     │
                  │  Explanation: cat eats  │
                  │  food → cat is alive    │
                  └─────────────────────────┘

OUTPUT: Answer + Confidence + Explanation
```

---

## Training Pipeline Flow

```
┌──────────────┐
│ Raw Dataset  │
└──────┬───────┘
       │
       ├─────────────────┬──────────────┬──────────────┐
       │                 │              │              │
    JSONL              TSV            CSV         SYNTHETIC
    (best)          (convert)       (convert)    (auto-gen)
       │                 │              │              │
       └─────────────────┴──────────────┴──────────────┘
                         │
                    ┌────▼─────┐
                    │ Validate  │
                    │  & Clean  │
                    └────┬─────┘
                         │
              ┌──────────┴──────────┐
              │                     │
         TRAIN SET            VAL SET
         (80%)                (20%)
              │                     │
         ┌────▼─────┐         ┌─────▼────┐
         │ BATCHING  │         │ BATCHING  │
         │ b=16      │         │ b=32      │
         └────┬─────┘         └─────┬────┘
              │                     │
              │                ┌────▼──────┐
              └───────┬────────→│VALIDATION │
                      │        │LOOP       │
                      │        └────┬──────┘
                  ┌───▼──────┐      │
                  │TRAINING  │      │
                  │LOOP      │◄─────┘ (check val_loss)
                  ├──────────┤
                  │ 1. Encode│
                  │ 2. Store │   If better:
                  │ 3. Reason│   save_checkpoint()
                  │ 4. Loss  │
                  │ 5. Back  │
                  └───┬──────┘
                      │
              ┌───────▼────────┐
              │ SAVE CHECKPOINTS│
              ├──────────────────┤
              │ best_model.pt   │
              │ checkpoint_*.pt │
              │ final_model.pt  │
              └──────────────────┘
```

---

## Component Interaction Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                  HYBRID REASONING MODEL                     │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐  │
│  │         NEURAL BRIDGE (NeuralSymbolicBridge)        │  │
│  │                                                       │  │
│  │  ┌──────────────────────────────────────────────┐   │  │
│  │  │   CompactNeuralEncoder                       │   │  │
│  │  │   - MiniLM-L12-H384                         │   │  │
│  │  │   - Projection layer                         │   │  │
│  │  │   - Entity extraction                        │   │  │
│  │  │   - Relation classification                  │   │  │
│  │  └──────────────────────────────────────────────┘   │  │
│  │                                                       │  │
│  │  ┌──────────────────────────────────────────────┐   │  │
│  │  │   StructuredRepresentationBuilder            │   │  │
│  │  │   - Extract entities from tokens             │   │  │
│  │  │   - Extract relations between entities       │   │  │
│  │  │   - Score confidence                         │   │  │
│  │  └──────────────────────────────────────────────┘   │  │
│  └─────────────────────────────────────────────────────┘  │
│                           ↓                                 │
│  ┌─────────────────────────────────────────────────────┐  │
│  │           KNOWLEDGE GRAPH (KnowledgeGraph)          │  │
│  │                                                       │  │
│  │  ┌──────────────┐        ┌──────────────┐           │  │
│  │  │  Nodes       │        │  Edges       │           │  │
│  │  │ (entities)   │◄──────→│(relations)   │           │  │
│  │  ├──────────────┤        ├──────────────┤           │  │
│  │  │ id, name     │        │ type, weight │           │  │
│  │  │ embedding    │        │ confidence   │           │  │
│  │  └──────────────┘        └──────────────┘           │  │
│  │                                                       │  │
│  │  Operations: path_find, neighbors, similarity       │  │
│  └─────────────────────────────────────────────────────┘  │
│                           ↓                                 │
│  ┌─────────────────────────────────────────────────────┐  │
│  │      REASONING ENGINE (ReasoningEngine)             │  │
│  │                                                       │  │
│  │  ┌──────────────────────────────────────────────┐   │  │
│  │  │   KNOWLEDGE BASE (KnowledgeBase)             │   │  │
│  │  │                                               │   │  │
│  │  │   ┌──────┐   ┌──────┐   ┌──────┐            │   │  │
│  │  │   │Facts │   │Rules │   │      │            │   │  │
│  │  │   │ Set  │   │ List │   │Const │            │   │  │
│  │  │   └──────┘   └──────┘   └──────┘            │   │  │
│  │  │                                               │   │  │
│  │  │   forward_chain()  → new facts              │   │  │
│  │  │   backward_chain() → goal proving           │   │  │
│  │  │   consistency check() → prevent conflicts   │   │  │
│  │  └──────────────────────────────────────────────┘   │  │
│  │                                                       │  │
│  │  Output: Derived facts, Explanations                │  │
│  └─────────────────────────────────────────────────────┘  │
│                           ↓                                 │
│                    FINAL ANSWER                            │
└─────────────────────────────────────────────────────────────┘
```

---

## Memory Usage Breakdown (batch_size=16)

```
GPU Memory: 15GB
│
├─ Model Weights: 540MB
│  ├─ Encoder (MiniLM): 440MB
│  ├─ Projection layer: 100KB
│  ├─ Relation head: 200KB
│  └─ Query head: 300KB
│
├─ Batch Processing: 7GB
│  ├─ Input embeddings: 1.2GB
│  ├─ Projected embeddings: 0.8GB
│  ├─ Attention activations: 2GB
│  ├─ Intermediate states: 1.5GB
│  └─ Gradients (training): 1.5GB
│
├─ Optimizer States: 2GB
│  ├─ Adam moments: 1.1GB
│  └─ Gradient buffers: 900MB
│
├─ Overhead: 1GB
│  ├─ Graph allocations
│  ├─ Temporary buffers
│  └─ System reserves
│
└─ Free Buffer: 4.5GB ✓

Total Used: ~10.5GB out of 15GB
```

---

## Data Format Flowchart

```
Your Data
│
├─ CSV File
│  └─ Convert script
│     └─ JSONL
│
├─ Excel/Spreadsheet
│  └─ Export → CSV
│     └─ Convert → JSONL
│
├─ Database
│  └─ Query → CSV
│     └─ Convert → JSONL
│
├─ Already JSONL ✓
│  └─ Use directly
│
├─ Plain text + manual labels
│  └─ Convert script
│     └─ JSONL
│
└─ No data yet?
   └─ Synthetic generator
      └─ Create examples
         └─ Train model

All paths lead to: JSONL Format
                   └─ Training Pipeline
```

---

## Reasoning Chain Example

```
Text: "Ram eats apple"
│
Step 1: Neural Encoding
├─ Extract entities: [Ram, apple]
├─ Extract relations: [(Ram, eats, apple)]
└─ Confidence: 0.92

Step 2: Add to Knowledge Base
├─ Fact("Ram", "eats", "apple", 0.92)

Step 3: Apply Rule 1
├─ Rule: IF (X eats Y) THEN (X alive)
├─ Match: X=Ram, Y=apple ✓
├─ Derive: Fact("Ram", "is", "alive", 0.92×0.95=0.874)

Step 4: Apply Rule 2
├─ Rule: IF (X alive) THEN (X survives)
├─ Match: X=Ram ✓
├─ Derive: Fact("Ram", "survives", "true", 0.874×0.9=0.786)

Step 5: Apply Rule 3
├─ Rule: IF (X eats Y) AND (Y food) THEN (X gets_energy)
├─ Match: X=Ram, (Ram eats apple) ✓, (apple food) ✓
├─ Derive: Fact("Ram", "gets_energy", "true", 0.92×0.85=0.782)

Step 6: No More Rules Apply
└─ Convergence!

Final Knowledge Base:
├─ Fact("Ram", "eats", "apple", 0.92)
├─ Fact("Ram", "is", "alive", 0.874)
├─ Fact("Ram", "survives", "true", 0.786)
└─ Fact("Ram", "gets_energy", "true", 0.782)

Query: "Is Ram alive?"
└─ Answer: YES (confidence: 0.874)
   └─ Chain: eats(apple) → alive → survives
```

---

## File Organization

```
hybrid-reasoning-model/
│
├── 📂 src/                    # Source code
│   ├── 📂 neural/             # Neural encoder
│   │   └── encoder.py
│   ├── 📂 symbolic/           # Symbolic reasoning
│   │   └── reasoning_engine.py
│   ├── 📂 integration/        # Integration layer
│   │   ├── hybrid_model.py
│   │   └── knowledge_graph.py
│   └── 📂 datasets/           # Data pipeline
│       └── dataset.py
│
├── 📂 docs/                   # Documentation
│   ├── README.md              # Main reference
│   ├── TRAINING.md            # Training guide
│   ├── DATASET.md             # Data preparation
│   └── ARCHITECTURE.md        # System design
│
├── 📂 examples/               # Usage examples
│   ├── 01_basic_usage.py
│   ├── 02_advanced_kg.py
│   └── 03_training_inference.py
│
├── 📂 configs/                # Configuration
│   └── default.yaml
│
├── 🐍 train.py               # Training script
├── 📄 README.md               # Project overview
├── 📄 QUICKSTART.md           # Quick start (10 min)
├── 📄 SYSTEM_SUMMARY.md       # Complete summary
├── 📄 requirements.txt        # Dependencies
└── 📄 .gitignore              # Version control

```

---

## Quick Reference Commands

```bash
# 📦 Setup
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# ▶️  Run Examples
python examples/01_basic_usage.py
python examples/02_advanced_kg.py
python examples/03_training_inference.py

# 🎓 Train Models
python train.py --dataset-type synthetic --num-samples 1000 --num-epochs 3
python train.py --dataset-type jsonl --data-path data.jsonl --num-epochs 20

# 📊 Monitor Training
tensorboard --logdir=./logs --port=6006

# 🔍 Check GPU
nvidia-smi

# 📚 View Documentation
cat docs/README.md
cat docs/TRAINING.md
cat QUICKSTART.md
```

---

**Legend**: 🧠 = Neural | ⚙️  = Symbolic | 💾 = Storage | 🎯 = Goal | ✓ = Success
