# Training Guide: Hybrid Reasoning Model

## Complete Training Walkthrough

This guide covers everything you need to train the hybrid model on your hardware (15GB GPU, 12GB RAM).

---

## Part 1: Environment Setup

### Step 1: Install Dependencies

```bash
# Navigate to project
cd hybrid-reasoning-model

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install --upgrade pip
pip install -r requirements.txt

# Verify installation
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import transformers; print(f'Transformers: {transformers.__version__}')"
```

### Step 2: Verify GPU

```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
python -c "import torch; print(f'CUDA Compute Capability: {torch.cuda.get_device_capability(0)}')"

# Check memory
nvidia-smi
```

Expected output:
```
CUDA available: True
GPU: NVIDIA GeForce RTX 4090 (or similar)
CUDA Compute Capability: (8, 9) or higher
```

---

## Part 2: Data Preparation

### Option A: Synthetic Data (for quick testing)

Best for: Prototyping, testing without real data

```bash
python train.py \
    --dataset-type synthetic \
    --num-samples 1000 \
    --batch-size 32 \
    --num-epochs 3 \
    --save-dir ./checkpoints \
    --log-dir ./logs
```

This generates random examples like:
- "The dog on ball"
- "The cat eats apple"
- "The person likes tree"

### Option B: Your Custom Data (JSONL)

Best for: Real-world datasets

#### Step 1: Prepare Data

Create `data/train.jsonl` with format:

```json
{"text": "The cat is on the mat", "entities": [{"text": "cat"}, {"text": "mat"}], "relations": [{"subject": "cat", "relation": "on", "object": "mat"}]}
{"text": "The dog eats food", "entities": [{"text": "dog"}, {"text": "food"}], "relations": [{"subject": "dog", "relation": "eats", "object": "food"}]}
{"text": "Ram likes apple", "entities": [{"text": "Ram"}, {"text": "apple"}], "relations": [{"subject": "Ram", "relation": "likes", "object": "apple"}]}
```

#### Step 2: Convert Your Data

If you have CSV:
```python
import json
import csv

# Read CSV
with open('data.csv', 'r') as f:
    reader = csv.DictReader(f)
    
    # Write JSONL
    with open('data/train.jsonl', 'w') as out:
        for row in reader:
            # Parse entities and relations
            entities = json.loads(row['entities'])
            relations = json.loads(row['relations'])
            
            entry = {
                "text": row['text'],
                "entities": entities,
                "relations": relations
            }
            out.write(json.dumps(entry) + '\n')
```

#### Step 3: Train

```bash
python train.py \
    --dataset-type jsonl \
    --data-path data/train.jsonl \
    --batch-size 16 \
    --num-epochs 10 \
    --learning-rate 1e-4
```

### Option C: TSV Format

```bash
python train.py \
    --dataset-type tsv \
    --data-path data/train.tsv
```

---

## Part 3: Configuration

### Minimal Config (for 15GB GPU)

```yaml
# configs/minimal.yaml

# Model
encoder_model: microsoft/MiniLM-L12-H384
encoder_dim: 256

# Reasoning
max_inference_iterations: 10

# Training - optimized for 15GB GPU
batch_size: 16
learning_rate: 1e-4
num_epochs: 10

# Optimizations
mixed_precision: true
gradient_checkpoint: true
```

Run with:
```bash
python train.py --config configs/minimal.yaml
```

### Balanced Config (for more resources)

```yaml
# configs/balanced.yaml

encoder_model: microsoft/MiniLM-L12-H384
encoder_dim: 256

max_inference_iterations: 15
entity_threshold: 0.45
relation_threshold: 0.35

batch_size: 32
learning_rate: 5e-5
num_epochs: 20

mixed_precision: true
gradient_checkpoint: true
```

### Large Config (for 24GB+ GPU)

```yaml
# configs/large.yaml

encoder_model: sentence-transformers/all-MiniLM-L6-v2  # Slightly larger
encoder_dim: 384

max_inference_iterations: 20

batch_size: 64
learning_rate: 1e-4
num_epochs: 30

mixed_precision: true
gradient_checkpoint: false  # Can disable with more memory
```

---

## Part 4: Training

### Quick Start (5 minutes)

```bash
# Test everything works
python train.py \
    --dataset-type synthetic \
    --num-samples 100 \
    --batch-size 32 \
    --num-epochs 1 \
    --save-dir ./test_checkpoint
```

Expected output:
```
INFO - Creating model...
INFO - Creating datasets...
Loaded 80 train examples, 20 validation examples
INFO - Setting up training...
Training: 100%|████████| 3/3 [00:15<00:00, 5.00s/batch]
Training completed successfully!
```

### Production Training (10K examples)

```bash
# Generate 10K synthetic examples
python -c "
from src.datasets.dataset import DatasetBuilder, HybridReasoningDataset
examples = DatasetBuilder.create_synthetic_dataset(num_samples=10000)
# Save if needed
"

# Train
python train.py \
    --dataset-type synthetic \
    --num-samples 10000 \
    --batch-size 16 \
    --num-epochs 20 \
    --learning-rate 1e-4 \
    --mixed-precision \
    --save-dir ./checkpoints_prod \
    --log-dir ./logs_prod
```

**Expected Training Time**: ~2-4 hours on RTX 4090

### Full Training (50K examples)

For best results:

```bash
python train.py \
    --dataset-type synthetic \
    --num-samples 50000 \
    --batch-size 16 \
    --num-epochs 30 \
    --learning-rate 1e-4 \
    --save-dir ./checkpoints_full
```

**Expected Training Time**: ~8-12 hours

---

## Part 5: Monitoring Training

### TensorBoard

```bash
# In separate terminal
tensorboard --logdir=./logs_prod --port=6006

# Open browser: http://localhost:6006
```

Shows:
- Training loss over time
- Validation loss
- Learning rate schedule
- Training speed

### Real-time Monitoring

```bash
# Watch GPU memory usage
watch -n 0.1 nvidia-smi

# Or use GPU monitoring
nvidia-smi dmon
```

**Expected Memory Usage**:
- Model weights: 600MB
- Batch 16: 4-5GB
- Optimizer + activations: 5-7GB
- **Total: 10-12GB** (under 15GB limit) ✅

---

## Part 6: Training Parameters Explained

### Learning Rate
- Default: `1e-4`
- For larger datasets (50K+): Use `5e-5`
- For smaller datasets (<5K): Use `2e-4`

```bash
python train.py --learning-rate 5e-5
```

### Batch Size
- Limited by GPU memory
- Minimum: 8 (for 15GB GPU)
- Recommended: 16-32
- Larger = better gradients but slower updates

```bash
python train.py --batch-size 16
```

### Number of Epochs
- 1 epoch = one pass through data
- Recommended: 10-30 epochs
- Watch for overfitting after epoch 10

```bash
python train.py --num-epochs 20
```

### Mixed Precision
- Reduces memory by 50% (ON by default)
- Minimal accuracy loss
- Always use on limited hardware

---

## Part 7: Custom Training Script

For advanced control, use this template:

```python
# train_custom.py
import torch
from pathlib import Path
import logging

from src.integration.hybrid_model import HybridReasoningModel, HybridModelConfig
from src.datasets.dataset import create_training_dataset, TrainingLoop
from src.symbolic.reasoning_engine import Rule, Fact

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration
config = HybridModelConfig(
    encoder_model="microsoft/MiniLM-L12-H384",
    encoder_dim=256,
    learning_rate=1e-4,
    mixed_precision=True,
    device="cuda" if torch.cuda.is_available() else "cpu"
)

# Create model
model = HybridReasoningModel(config)

# Add custom rules
custom_rules = [
    Rule(
        name="my_rule_1",
        antecedents=[Fact("X", "eats", "Y")],
        consequent=Fact("X", "is", "alive"),
        confidence_multiplier=0.95
    )
]
model.add_domain_rules(custom_rules)

# Create datasets
train_dataset, val_dataset = create_training_dataset(
    dataset_type="synthetic",
    num_samples=5000
)

# Training loop
training_loop = TrainingLoop(
    model=model,
    train_dataset=train_dataset,
    val_dataset=val_dataset,
    batch_size=16,
    num_epochs=20,
    learning_rate=1e-4,
    save_dir="./checkpoints_custom"
)

# Train
training_loop.train()

# Save
model.save("final_model.pt")
logger.info("Training complete!")
```

Run with:
```bash
python train_custom.py
```

---

## Part 8: Troubleshooting

### Error: "CUDA out of memory"

**Solution**: Reduce batch size
```bash
python train.py --batch-size 8
```

Or add mixed precision:
```python
config = HybridModelConfig(mixed_precision=True)
```

### Error: "Module not found"

**Solution**: Make sure project structure is correct
```bash
ls -la
# Should show: src/, train.py, docs/, configs/, requirements.txt
```

Add to PYTHONPATH if needed:
```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python train.py ...
```

### GPU not being used

**Check**:
1. Is CUDA available? `python -c "import torch; print(torch.cuda.is_available())"`
2. GPU usage: Run `nvidia-smi` - should show Python process
3. Move model to GPU: Already done automatically

### Very slow training

**Checks**:
1. GPU memory: `nvidia-smi` should show active memory
2. CPU usage: Should be low (~10-20%)
3. Data loading: Add profiling

```python
import time
start = time.time()
for batch in train_loader:
    print(f"Load time: {time.time() - start:.2f}s")
    break
```

### Model not learning (loss stuck)

**Causes**:
1. Learning rate too low: Try `5e-4`
2. Learning rate too high: Try `5e-5`
3. Bad data: Check data format
4. Model issues: Run on synthetic data first

---

## Part 9: Post-Training Evaluation

### Load and Test

```python
from src.integration.hybrid_model import HybridReasoningModel

# Load
model = HybridReasoningModel.load("checkpoints/best_model.pt")

# Evaluate
test_texts = [
    "The cat is on the mat",
    "Ram eats apple",
    "The dog plays with ball"
]

result = model.process_input(test_texts, perform_reasoning=True)

# Print results
for r in result['neural_output']:
    print(f"Text: {r['text']}")
    print(f"Entities: {[e['text'] for e in r['entities']]}")
    print(f"Relations: {[(rel['subject'], rel['relation'], rel['object']) for rel in r['relations']]}")
    print()
```

### Evaluation Metrics

```python
# Knowledge graph stats
kg_stats = model.knowledge_graph.to_dict()["stats"]
print(f"Nodes: {kg_stats['num_nodes']}")
print(f"Edges: {kg_stats['num_edges']}")
print(f"Avg confidence: {model.get_stats()['reasoning_stats']['avg_confidence']:.2f}")
```

---

## Part 10: Advanced Training Strategies

### Curriculum Learning

Start with simple examples, gradually increase difficulty:

```python
# Sort examples by text length (proxy for complexity)
examples_by_difficulty = sorted(
    examples,
    key=lambda x: len(x.text.split())
)

# Split into phases
phase1 = examples_by_difficulty[:len(examples)//3]  # Easy
phase2 = examples_by_difficulty[len(examples)//3:2*len(examples)//3]  # Medium
phase3 = examples_by_difficulty[2*len(examples)//3:]  # Hard

# Train sequentially
for phase, examples in enumerate([phase1, phase2, phase3]):
    logger.info(f"Training phase {phase+1}")
    dataset = HybridReasoningDataset(examples)
    training_loop = TrainingLoop(
        model=model,
        train_dataset=dataset,
        num_epochs=5
    )
    training_loop.train()
```

### Data Augmentation

```python
# Paraphrase examples
def augment_example(example: TrainingExample):
    variations = [
        example,
        # Reorder relations
        TrainingExample(
            text=example.text,
            entities=example.entities[::-1],  # Reverse
            relations=example.relations
        ),
        # Add noise
        TrainingExample(
            text=example.text + " [NOISE]",
            entities=example.entities,
            relations=example.relations
        )
    ]
    return variations

augmented = []
for ex in examples:
    augmented.extend(augment_example(ex))
```

---

## Summary: Quick Reference

| Task | Command |
|------|---------|
| Quick test | `python train.py --dataset-type synthetic --num-samples 100 --num-epochs 1` |
| Train 10K | `python train.py --dataset-type synthetic --num-samples 10000 --num-epochs 20` |
| Custom data | `python train.py --dataset-type jsonl --data-path data.jsonl` |
| Load model | See Part 9 example code |
| Monitor | `tensorboard --logdir=./logs --port=6006` |
| Check GPU | `nvidia-smi` |

---

## Next: Advanced Topics

- **Inference Optimization**: See `docs/INFERENCE.md`
- **Custom Rules**: See `docs/RULES.md`
- **Knowledge Graph Operations**: See `docs/KNOWLEDGE_GRAPH.md`
- **Extending Architecture**: See `docs/EXTENDING.md`

