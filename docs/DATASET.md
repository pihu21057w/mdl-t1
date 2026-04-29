# Dataset Guide: Preparing Data for Hybrid Reasoning Model

## Overview

This guide covers:
1. Dataset formats
2. Data preparation
3. Recommended datasets
4. Creating custom datasets
5. Best practices

---

## Part 1: Supported Formats

### Format 1: JSONL (Recommended)

One JSON object per line, newline-delimited.

**File**: `data/train.jsonl`

```json
{"text": "The cat is on the mat", "entities": [{"text": "cat", "type": "ANIMAL"}, {"text": "mat", "type": "OBJECT"}], "relations": [{"subject": "cat", "relation": "on", "object": "mat", "confidence": 0.95}], "reasoning_target": null, "reasoning_label": null}
{"text": "Ram eats apple", "entities": [{"text": "Ram", "type": "PERSON"}, {"text": "apple", "type": "FOOD"}], "relations": [{"subject": "Ram", "relation": "eats", "object": "apple", "confidence": 0.9}]}
```

**Schema**:
```
{
  "text": str,                    # Input text (required)
  "entities": [                  # Extracted entities (required)
    {
      "text": str,              # Entity mention
      "type": str,              # Entity type (optional: PERSON, LOCATION, etc)
      "start": int,             # Character offset (optional)
      "end": int                # Character offset (optional)
    }
  ],
  "relations": [                 # Relations between entities (required, can be [])
    {
      "subject": str,           # Subject entity text
      "relation": str,          # Relation type
      "object": str,            # Object entity text
      "confidence": float       # Confidence score 0-1 (optional, default 1.0)
    }
  ],
  "reasoning_target": str,       # Query for reasoning task (optional)
  "reasoning_label": int,        # Answer to query 0/1 (optional)
  "metadata": {}                 # Any additional info (optional)
}
```

**Validation Script**:
```python
import json

def validate_jsonl(filepath):
    errors = []
    with open(filepath, 'r') as f:
        for line_no, line in enumerate(f, 1):
            try:
                obj = json.loads(line)
                
                # Check required fields
                if "text" not in obj:
                    errors.append(f"Line {line_no}: Missing 'text'")
                if "entities" not in obj:
                    errors.append(f"Line {line_no}: Missing 'entities'")
                if "relations" not in obj:
                    errors.append(f"Line {line_no}: Missing 'relations'")
                
                # Validate entities
                for i, ent in enumerate(obj.get("entities", [])):
                    if "text" not in ent:
                        errors.append(f"Line {line_no}, Entity {i}: Missing 'text'")
                
                # Validate relations
                for i, rel in enumerate(obj.get("relations", [])):
                    if "subject" not in rel or "relation" not in rel or "object" not in rel:
                        errors.append(f"Line {line_no}, Relation {i}: Missing fields")
            
            except json.JSONDecodeError as e:
                errors.append(f"Line {line_no}: JSON decode error: {e}")
    
    if errors:
        for err in errors[:10]:  # Show first 10
            print(err)
        if len(errors) > 10:
            print(f"... and {len(errors) - 10} more errors")
        return False
    
    print(f"✓ Valid JSONL file with {line_no} lines")
    return True

validate_jsonl("data/train.jsonl")
```

### Format 2: TSV (Tab-Separated Values)

**File**: `data/train.tsv`

```
text    entities    relations
The cat is on the mat    [{"text":"cat"},{"text":"mat"}]    [{"subject":"cat","relation":"on","object":"mat"}]
Ram eats apple    [{"text":"Ram"},{"text":"apple"}]    [{"subject":"Ram","relation":"eats","object":"apple"}]
```

### Format 3: CSV

**File**: `data/train.csv`

```csv
text,entity1,entity2,relation_type
The cat is on the mat,cat,mat,on
Ram eats apple,Ram,apple,eats
```

**Convert CSV to JSONL**:
```python
import csv
import json

def csv_to_jsonl(csv_path, jsonl_path):
    with open(csv_path, 'r') as infile, open(jsonl_path, 'w') as outfile:
        reader = csv.DictReader(infile)
        for row in reader:
            obj = {
                "text": row["text"],
                "entities": [
                    {"text": row["entity1"]},
                    {"text": row["entity2"]}
                ],
                "relations": [
                    {
                        "subject": row["entity1"],
                        "relation": row["relation_type"],
                        "object": row["entity2"]
                    }
                ]
            }
            outfile.write(json.dumps(obj) + '\n')

csv_to_jsonl("data/train.csv", "data/train.jsonl")
```

### Format 4: Synthetic Data

Generate automatically for testing:

```python
from src.datasets.dataset import DatasetBuilder

# Generate examples
examples = DatasetBuilder.create_synthetic_dataset(
    num_samples=5000,
    vocab=["cat", "dog", "mouse", "person", "apple"],
    relations=["eats", "on", "near", "likes"]
)

# Convert to JSONL
import json
with open("data/synthetic.jsonl", 'w') as f:
    for ex in examples:
        obj = {
            "text": ex.text,
            "entities": ex.entities,
            "relations": ex.relations,
            "reasoning_target": ex.reasoning_target,
            "reasoning_label": ex.reasoning_label
        }
        f.write(json.dumps(obj) + '\n')
```

---

## Part 2: Data Preparation Checklist

### ✓ Text Quality

- [ ] Remove HTML tags
- [ ] Normalize whitespace (no tabs, multiple spaces)
- [ ] Fix encoding issues
- [ ] Remove control characters

```python
import re
import html

def clean_text(text):
    # Remove HTML
    text = html.unescape(text)
    
    # Fix whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Remove control characters
    text = ''.join(c for c in text if ord(c) >= 32 or c in '\n\t')
    
    return text

# Apply to data
with open("data/raw.jsonl") as f:
    for line in f:
        obj = json.loads(line)
        obj["text"] = clean_text(obj["text"])
```

### ✓ Entity Quality

- [ ] Entities must appear in text
- [ ] No empty entities
- [ ] Consistent capitalization

```python
def validate_entities(text, entities):
    errors = []
    
    # Check each entity appears in text
    for ent in entities:
        if ent["text"] not in text:
            errors.append(f"Entity '{ent['text']}' not in text")
    
    # Check not empty
    for i, ent in enumerate(entities):
        if not ent["text"].strip():
            errors.append(f"Entity {i} is empty")
    
    return errors
```

### ✓ Relation Quality

- [ ] Subject and object must be in entities
- [ ] Meaningful relation types
- [ ] Confidence scores 0-1

```python
def validate_relations(entities, relations):
    entity_texts = {e["text"] for e in entities}
    errors = []
    
    for i, rel in enumerate(relations):
        if rel["subject"] not in entity_texts:
            errors.append(f"Relation {i}: subject '{rel['subject']}' not in entities")
        
        if rel["object"] not in entity_texts:
            errors.append(f"Relation {i}: object '{rel['object']}' not in entities")
        
        conf = rel.get("confidence", 1.0)
        if not (0 <= conf <= 1):
            errors.append(f"Relation {i}: confidence {conf} not in [0,1]")
    
    return errors
```

### ✓ Dataset Statistics

Generate stats for your dataset:

```python
import json
from collections import defaultdict

def analyze_dataset(jsonl_path):
    stats = {
        "total_samples": 0,
        "avg_text_length": 0,
        "avg_entities_per_sample": 0,
        "avg_relations_per_sample": 0,
        "entity_types": defaultdict(int),
        "relation_types": defaultdict(int),
        "samples_with_relations": 0
    }
    
    texts = []
    
    with open(jsonl_path, 'r') as f:
        for line in f:
            obj = json.loads(line)
            
            stats["total_samples"] += 1
            texts.append(len(obj["text"].split()))
            
            entities = obj.get("entities", [])
            relations = obj.get("relations", [])
            
            stats["avg_entities_per_sample"] += len(entities)
            stats["avg_relations_per_sample"] += len(relations)
            
            if len(relations) > 0:
                stats["samples_with_relations"] += 1
            
            for ent in entities:
                stats["entity_types"][ent.get("type", "UNKNOWN")] += 1
            
            for rel in relations:
                stats["relation_types"][rel.get("relation", "UNKNOWN")] += 1
    
    # Average
    n = stats["total_samples"]
    if n > 0:
        stats["avg_text_length"] = sum(texts) / n
        stats["avg_entities_per_sample"] /= n
        stats["avg_relations_per_sample"] /= n
    
    # Print
    print(f"Dataset Statistics")
    print(f"==================")
    print(f"Total samples: {stats['total_samples']}")
    print(f"Avg text length: {stats['avg_text_length']:.1f} words")
    print(f"Avg entities: {stats['avg_entities_per_sample']:.1f}")
    print(f"Avg relations: {stats['avg_relations_per_sample']:.1f}")
    print(f"Samples with relations: {stats['samples_with_relations']} ({100*stats['samples_with_relations']/n:.1f}%)")
    print(f"\nEntity types: {dict(stats['entity_types'])}")
    print(f"Relation types: {dict(stats['relation_types'])}")
    
    return stats

analyze_dataset("data/train.jsonl")
```

---

## Part 3: Recommended Public Datasets

### Dataset 1: SQuAD (Stanford Question Answering Dataset)
- **Size**: 100K+ examples
- **Format**: Questions with context
- **Usage**: Reasoning questions
- **Download**: https://rajpurkar.github.io/SQuAD-explorer/

```python
# Convert to hybrid format
# Select (context, question, answer) triplets
# context → text
# entities → named entities in context
# relations → derived from answer
```

### Dataset 2: TACL / DependencyParsed Data
- **Size**: 50K+ sentences
- **Format**: Sentences with dependency trees
- **Usage**: Relations are typed dependencies
- **Download**: Universal Dependencies (UD)

```python
# UD format: CoNLL-U
# Convert dependency structure to relations
# head→dependent becomes subject→relation→object
```

### Dataset 3: News/Wikipedia Relations
- **Size**: 1M+ articles
- **Source**: Wikipedia dump
- **Usage**: Real-world fact extraction
- **Download**: Wikipedia snapshot

```python
# Extract links as entities
# Extract text patterns as relations
# Example: "Napoleon [subject] was_born_in [relation] France [object]"
```

### Dataset 4: Frame Semantics (FrameNet)
- **Size**: 180K+ sentences
- **Format**: Semantic frames
- **Usage**: Structured semantics
- **Download**: https://framenet.icsi.berkeley.edu/

---

## Part 4: Splitting Your Dataset

### Train / Validation / Test Split

```python
import random

def split_dataset(jsonl_path, train_ratio=0.8, val_ratio=0.1):
    """Split dataset into train/val/test."""
    
    with open(jsonl_path, 'r') as f:
        lines = f.readlines()
    
    random.shuffle(lines)
    n = len(lines)
    
    train_idx = int(n * train_ratio)
    val_idx = int(n * (train_ratio + val_ratio))
    
    # Write splits
    with open("data/train.jsonl", 'w') as f:
        f.writelines(lines[:train_idx])
    
    with open("data/val.jsonl", 'w') as f:
        f.writelines(lines[train_idx:val_idx])
    
    with open("data/test.jsonl", 'w') as f:
        f.writelines(lines[val_idx:])
    
    print(f"Train: {train_idx} ({100*train_idx/n:.1f}%)")
    print(f"Val: {val_idx-train_idx} ({100*(val_idx-train_idx)/n:.1f}%)")
    print(f"Test: {n-val_idx} ({100*(n-val_idx)/n:.1f}%)")

split_dataset("data/raw.jsonl")
```

### Stratified Split (by relation type)

```python
from collections import defaultdict

def stratified_split(jsonl_path, val_ratio=0.2):
    """Split while preserving relation type distribution."""
    
    by_relation = defaultdict(list)
    
    # Group by primary relation type
    with open(jsonl_path, 'r') as f:
        for line in f:
            obj = json.loads(line)
            rel_type = obj["relations"][0]["relation"] if obj["relations"] else "NONE"
            by_relation[rel_type].append(line)
    
    # Split each group
    train_lines = []
    val_lines = []
    
    for rel_type, lines in by_relation.items():
        random.shuffle(lines)
        split_idx = int(len(lines) * (1 - val_ratio))
        train_lines.extend(lines[:split_idx])
        val_lines.extend(lines[split_idx:])
    
    # Shuffle
    random.shuffle(train_lines)
    random.shuffle(val_lines)
    
    # Write
    with open("data/train_stratified.jsonl", 'w') as f:
        f.writelines(train_lines)
    
    with open("data/val_stratified.jsonl", 'w') as f:
        f.writelines(val_lines)
    
    print(f"Train: {len(train_lines)}, Val: {len(val_lines)}")

stratified_split("data/raw.jsonl")
```

---

## Part 5: Data Augmentation

### Simple Augmentation

```python
import random

def augment_example(text, entities, relations):
    """Simple augmentation strategies."""
    
    augmentations = []
    
    # 1. Original
    augmentations.append((text, entities, relations))
    
    # 2. Add synonyms
    synonyms = {
        "cat": ["feline", "kitten"],
        "dog": ["canine", "puppy"],
        "eats": ["consumes", "devours"]
    }
    
    for orig, syns in synonyms.items():
        if orig in text:
            aug_text = text.replace(orig, random.choice(syns + [orig]))
            augmentations.append((aug_text, entities, relations))
    
    # 3. Shuffle word order (for some relations)
    words = text.split()
    if len(words) > 3:
        random.shuffle(words)
        aug_text = ' '.join(words)
        augmentations.append((aug_text, entities, relations))
    
    return augmentations

# Apply to dataset
augmented_examples = []
with open("data/train.jsonl") as f:
    for line in f:
        obj = json.loads(line)
        augs = augment_example(obj["text"], obj["entities"], obj["relations"])
        
        for text, ents, rels in augs:
            augmented_examples.append({
                "text": text,
                "entities": ents,
                "relations": rels
            })

# Save
with open("data/train_augmented.jsonl", 'w') as f:
    for ex in augmented_examples:
        f.write(json.dumps(ex) + '\n')
```

### Advanced: Paraphrasing

```python
# Using pre-trained paraphrase model
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

tokenizer = AutoTokenizer.from_pretrained("t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")

def paraphrase(text):
    input_ids = tokenizer.encode(f"paraphrase: {text}", return_tensors="pt")
    outputs = model.generate(input_ids, max_length=256, num_beams=5)
    return tokenizer.decode(outputs[0])

# Apply
paraphrased = paraphrase("The cat is on the mat")
```

---

## Part 6: Data Requirements Summary

### Minimum Dataset Sizes

| Task | Min Examples | Recommended | Ideal |
|------|--------------|-------------|-------|
| Testing | 100 | 500 | 1K |
| Fine-tuning | 1K | 5K | 10K |
| Production | 5K | 50K | 100K |

### For Your Hardware (15GB GPU, 12GB RAM)

**Recommended**: Start with 5K-10K examples

```bash
# Good starting point
python train.py --dataset-type synthetic --num-samples 10000 --num-epochs 20
```

### Dataset Size vs Training Time

| Size | Batch 16 | Training Time |
|------|----------|---------------|
| 1K | 50 batches/epoch | ~5 min |
| 5K | 312 batches/epoch | ~30 min |
| 10K | 625 batches/epoch | 1-2 hours |
| 50K | 3125 batches/epoch | 5-8 hours |
| 100K | 6250 batches/epoch | 10-16 hours |

---

## Part 7: Quick Reference

### Create JSONL Template

```bash
cat > data/template.jsonl << 'EOF'
{"text": "Your sentence here", "entities": [{"text": "entity1"}, {"text": "entity2"}], "relations": [{"subject": "entity1", "relation": "relation_type", "object": "entity2"}]}
EOF
```

### Validate & Analyze

```bash
python -c "from docs.dataset_validation import validate_jsonl, analyze_dataset; validate_jsonl('data/train.jsonl'); analyze_dataset('data/train.jsonl')"
```

### Convert Formats

```bash
# CSV to JSONL
python -c "from dataset import csv_to_jsonl; csv_to_jsonl('data/raw.csv', 'data/train.jsonl')"

# Split dataset
python -c "from dataset import split_dataset; split_dataset('data/raw.jsonl')"
```

---

## Part 8: Common Issues

### Issue: "Entities not found in text"

**Fix**:
```python
# Ensure entity text exactly matches
for rel in relations:
    if rel["subject"] not in text:
        # Fix: exact match
        rel["subject"] = [e["text"] for e in entities if e["text"] in text][0]
```

### Issue: Empty relations

**Fix**:
```python
# Remove samples with no relations
filtered = [obj for obj in data if len(obj.get("relations", [])) > 0]
```

### Issue: Duplicate samples

**Fix**:
```python
# Deduplicate by text
seen = set()
unique = []
for obj in data:
    if obj["text"] not in seen:
        seen.add(obj["text"])
        unique.append(obj)
```

---

## Next Steps

1. **Prepare your data**: Follow Part 2 checklist
2. **Convert format**: Use JSONL format
3. **Validate**: Run validation script from Part 1
4. **Analyze**: Use stats script from Part 2
5. **Start training**: See `TRAINING.md`

