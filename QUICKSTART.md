# Quick Start Guide: Hybrid Reasoning Model

⏱️ **Expected time**: 10 minutes to first successful run

## 1️⃣ Installation (2 min)

```bash
# Navigate to project
cd ~/Documents/projects/ai/hybrid-reasoning-model

# Create environment
python -m venv venv
source venv/bin/activate

# Install
pip install -r requirements.txt
```

**Verify**:
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

## 2️⃣ Your First Run (3 min)

Run the basic example:
```bash
python examples/01_basic_usage.py
```

**Expected output**:
```
EXAMPLE 1: Basic Hybrid Reasoning
============================================================
Initializing model...
Adding domain rules...
Processing 3 texts...

RESULTS
============================================================
Text 1: The cat is on the mat
  Entities:
    - cat (conf: 0.95)
    - mat (conf: 0.92)
  Relations:
    - cat --on--> mat (conf: 0.88)
...
Example 1 complete!
```

## 3️⃣ Train on Synthetic Data (5 min)

```bash
# Quick test (1 epoch)
python train.py --dataset-type synthetic --num-samples 100 --num-epochs 1

# Proper training (10K examples, 20 epochs)
python train.py --dataset-type synthetic --num-samples 10000 --num-epochs 20
```

**What's happening**:
- Generates random training examples
- Trains neural encoder to extract entities/relations
- Applies symbolic reasoning rules
- Saves checkpoints to `checkpoints/`

**GPU Usage**: Should see ~7-10GB used

## 4️⃣ Using Your Data

### Prepare Data (JSONL Format)

Create `data/train.jsonl`:
```json
{"text": "The cat is on the mat", "entities": [{"text": "cat"}, {"text": "mat"}], "relations": [{"subject": "cat", "relation": "on", "object": "mat"}]}
{"text": "Ram eats apple", "entities": [{"text": "Ram"}, {"text": "apple"}], "relations": [{"subject": "Ram", "relation": "eats", "object": "apple"}]}
```

### Train
```bash
python train.py --dataset-type jsonl --data-path data/train.jsonl --num-epochs 20
```

## 5️⃣ Use Trained Model

```python
from src.integration.hybrid_model import HybridReasoningModel

# Load
model = HybridReasoningModel.load("checkpoints/best_model.pt")

# Inference
result = model.process_input(["The dog plays with ball"])

# Get answers
print(f"Entities: {[e['text'] for e in result['neural_output'][0]['entities']]}")
print(f"Relations: {[(r['subject'], r['relation'], r['object']) for r in result['neural_output'][0]['relations']]}")

# Query
answer = model.query("Does the dog play?", method="hybrid")
print(f"Answer confidence: {answer['confidence']:.2f}")
```

## 6️⃣ Monitor Training

In a new terminal:
```bash
tensorboard --logdir=./logs --port=6006
```

Open: http://localhost:6006

## Key Commands

| Task | Command |
|------|---------|
| Quick test | `python examples/01_basic_usage.py` |
| Train (synthetic) | `python train.py --dataset-type synthetic --num-samples 1000` |
| Train (your data) | `python train.py --dataset-type jsonl --data-path data.jsonl` |
| View examples | `ls examples/` |
| Check GPU | `nvidia-smi` |
| View docs | `cat docs/README.md` |

## Common Issues & Fixes

### ❌ "CUDA out of memory"
```bash
# Reduce batch size
python train.py --batch-size 8
```

### ❌ "Module not found"
```bash
# Make sure you're in the right directory
cd ~/Documents/projects/ai/hybrid-reasoning-model
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

### ❌ "Slow training"
```bash
# Check GPU is being used
nvidia-smi

# Enable mixed precision (default on)
python train.py --mixed-precision
```

## Architecture Overview

```
Text Input
    ↓
[Neural Encoder] - Extract entities & relations
    ↓
[Knowledge Graph] - Store in structured format
    ↓
[Symbolic Reasoning] - Apply logical rules
    ↓
[Answer with Explanation]
```

## Next Steps

1. ✅ **Run examples**: `python examples/*.py`
2. 📚 **Read docs**: Start with `docs/README.md`
3. 📊 **Prepare data**: Follow `docs/DATASET.md`
4. 🚀 **Train your model**: `python train.py --data-path your_data.jsonl`
5. 🔍 **Add custom rules**: See `examples/02_advanced_kg.py`

## 30-Second Summary

**What is this?**
A hybrid AI system that combines neural networks (understand text) with symbolic reasoning (logical inference).

**Why?**
- Transformers are powerful but can't reason logically
- Pure logic systems are inflexible
- Hybrid = best of both worlds

**What can it do?**
- Extract structured meaning from text
- Store knowledge in a graph
- Apply logical rules
- Answer questions with explanations
- Generate new knowledge

**How do I use it?**
1. Install: `pip install -r requirements.txt`
2. Run: `python examples/01_basic_usage.py`
3. Train: `python train.py --dataset-type synthetic --num-samples 1000`
4. Deploy: Load checkpoint and use in production

---

## Need Help?

📖 **Docs**: `docs/README.md`  
🚀 **Training Guide**: `docs/TRAINING.md`  
📊 **Dataset Guide**: `docs/DATASET.md`  
🏗️ **Architecture**: `docs/ARCHITECTURE.md`  
💡 **Examples**: `examples/*.py`  

**Happy building! 🧠⚙️**
