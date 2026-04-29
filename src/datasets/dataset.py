"""
Dataset Builder and Training Pipeline

Utilities for preparing data and training the hybrid model.
"""

from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from tqdm import tqdm

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """Single training example."""
    text: str
    entities: List[Dict]  # [{"text": str, "type": str}]
    relations: List[Dict]  # [{"subject": str, "relation": str, "object": str}]
    reasoning_target: Optional[str] = None
    reasoning_label: Optional[int] = None


class HybridReasoningDataset(Dataset):
    """
    Dataset for hybrid reasoning model training.
    """
    
    def __init__(
        self,
        examples: List[TrainingExample],
        tokenizer=None,
        max_length: int = 512
    ):
        self.examples = examples
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        
        return {
            "text": example.text,
            "entities": example.entities,
            "relations": example.relations,
            "reasoning_target": example.reasoning_target,
            "reasoning_label": example.reasoning_label
        }


class DatasetBuilder:
    """
    Builds training datasets from various sources.
    """
    
    @staticmethod
    def from_json_lines(file_path: str) -> List[TrainingExample]:
        """
        Load dataset from JSONL format.
        
        Expected format per line:
        {
            "text": "...",
            "entities": [...],
            "relations": [...],
            "reasoning_target": "...",
            "reasoning_label": 0/1
        }
        """
        
        examples = []
        
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line)
                    
                    example = TrainingExample(
                        text=data["text"],
                        entities=data.get("entities", []),
                        relations=data.get("relations", []),
                        reasoning_target=data.get("reasoning_target"),
                        reasoning_label=data.get("reasoning_label")
                    )
                    
                    examples.append(example)
                
                except json.JSONDecodeError as e:
                    logger.warning(f"Error parsing line {line_num}: {e}")
                    continue
        
        logger.info(f"Loaded {len(examples)} examples from {file_path}")
        return examples
    
    @staticmethod
    def from_tsv(file_path: str) -> List[TrainingExample]:
        """
        Load from TSV format:
        text \t entities_json \t relations_json
        """
        
        examples = []
        
        with open(file_path, 'r') as f:
            for line_num, line in enumerate(f, 1):
                parts = line.strip().split('\t')
                
                if len(parts) < 2:
                    continue
                
                try:
                    text = parts[0]
                    entities = json.loads(parts[1]) if len(parts) > 1 else []
                    relations = json.loads(parts[2]) if len(parts) > 2 else []
                    
                    example = TrainingExample(
                        text=text,
                        entities=entities,
                        relations=relations
                    )
                    
                    examples.append(example)
                
                except (json.JSONDecodeError, IndexError) as e:
                    logger.warning(f"Error parsing line {line_num}: {e}")
                    continue
        
        logger.info(f"Loaded {len(examples)} examples from {file_path}")
        return examples
    
    @staticmethod
    def create_synthetic_dataset(
        num_samples: int = 1000,
        vocab: List[str] = None,
        relations: List[str] = None
    ) -> List[TrainingExample]:
        """
        Generate synthetic training data.
        
        Useful for quick testing and prototyping.
        """
        
        if vocab is None:
            vocab = ["cat", "dog", "mat", "ball", "person", "apple", "tree"]
        
        if relations is None:
            relations = ["on", "eats", "plays_with", "likes", "is"]
        
        examples = []
        np.random.seed(42)
        
        for _ in range(num_samples):
            # Random entities
            num_entities = np.random.randint(2, 5)
            entities_text = [np.random.choice(vocab) for _ in range(num_entities)]
            
            # Create text
            text = f"The {entities_text[0]} "
            text += f"{np.random.choice(relations)} "
            text += f"the {entities_text[1]}."
            
            # Create entity annotations
            entities = [
                {"text": ent, "type": "NOUN"}
                for ent in entities_text
            ]
            
            # Create relation annotations
            relations_list = [
                {
                    "subject": entities_text[0],
                    "relation": np.random.choice(relations),
                    "object": entities_text[1]
                }
            ]
            
            example = TrainingExample(
                text=text,
                entities=entities,
                relations=relations_list,
                reasoning_target=np.random.choice([None, "inference"]),
                reasoning_label=np.random.randint(0, 2)
            )
            
            examples.append(example)
        
        logger.info(f"Generated {len(examples)} synthetic examples")
        return examples


class DataCollator:
    """
    Batching utility for training.
    """
    
    def __init__(self, tokenizer=None, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __call__(self, batch: List[Dict]) -> Dict:
        """
        Collate batch for training.
        """
        
        texts = [ex["text"] for ex in batch]
        
        if self.tokenizer:
            encoded = self.tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            return {
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "entities": [ex["entities"] for ex in batch],
                "relations": [ex["relations"] for ex in batch],
            }
        else:
            return {
                "texts": texts,
                "entities": [ex["entities"] for ex in batch],
                "relations": [ex["relations"] for ex in batch],
            }


class TrainingLoop:
    """
    Main training loop handler.
    """
    
    def __init__(
        self,
        model,
        train_dataset: HybridReasoningDataset,
        val_dataset: Optional[HybridReasoningDataset] = None,
        batch_size: int = 32,
        num_epochs: int = 3,
        learning_rate: float = 1e-4,
        save_dir: str = "./checkpoints",
        eval_steps: int = 100
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.num_epochs = num_epochs
        self.learning_rate = learning_rate
        self.save_dir = Path(save_dir)
        self.eval_steps = eval_steps
        
        # Create checkpoint directory
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Data loaders
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=DataCollator(tokenizer=None)
        )
        
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                collate_fn=DataCollator(tokenizer=None)
            )
        else:
            self.val_loader = None
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate
        )
        
        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=num_epochs
        )
        
        self.global_step = 0
        self.best_val_loss = float('inf')
        
        logger.info(f"Training loop configured: {num_epochs} epochs, "
                   f"batch size {batch_size}, {len(train_dataset)} train examples")
    
    def train(self):
        """Run full training loop."""
        
        logger.info("Starting training...")
        
        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            
            # Training
            train_loss = self._train_epoch()
            logger.info(f"Train loss: {train_loss:.4f}")
            
            # Validation
            if self.val_loader:
                val_loss = self._validate()
                logger.info(f"Val loss: {val_loss:.4f}")
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self._save_checkpoint(epoch, is_best=True)
            
            # Save periodic checkpoint
            if (epoch + 1) % 5 == 0:
                self._save_checkpoint(epoch)
            
            # Step scheduler
            self.scheduler.step()
    
    def _train_epoch(self) -> float:
        """Train for one epoch."""
        
        self.model.train_mode()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc="Training")
        
        for batch_idx, batch in enumerate(pbar):
            texts = batch["texts"]
            
            # Forward pass
            output = self.model.process_input(
                texts,
                update_kg=True,
                perform_reasoning=True
            )
            
            # Compute loss (simplified)
            loss = torch.tensor(0.0, device=self.model.device, requires_grad=True)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            self.global_step += 1
            
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                pbar.set_postfix({"loss": avg_loss})
        
        return total_loss / len(self.train_loader)
    
    def _validate(self) -> float:
        """Validation loop."""
        
        if not self.val_loader:
            return 0.0
        
        self.model.eval_mode()
        total_loss = 0.0
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validating"):
                texts = batch["texts"]
                
                output = self.model.process_input(
                    texts,
                    update_kg=False,  # Don't update during validation
                    perform_reasoning=True
                )
                
                loss = torch.tensor(0.0, device=self.model.device)
                total_loss += loss.item()
        
        return total_loss / len(self.val_loader) if len(self.val_loader) > 0 else 0.0
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        
        checkpoint_name = "best_model.pt" if is_best else f"checkpoint_epoch_{epoch}.pt"
        path = self.save_dir / checkpoint_name
        
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "global_step": self.global_step,
            "config": self.model.config.__dict__
        }
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")


# Utility functions

def create_training_dataset(
    dataset_type: str = "synthetic",
    num_samples: int = 1000,
    data_path: str = None,
    split_ratio: float = 0.8
) -> Tuple[HybridReasoningDataset, HybridReasoningDataset]:
    """
    Create train/val datasets.
    """
    
    if dataset_type == "synthetic":
        all_examples = DatasetBuilder.create_synthetic_dataset(num_samples)
    
    elif dataset_type == "jsonl":
        all_examples = DatasetBuilder.from_json_lines(data_path)
    
    elif dataset_type == "tsv":
        all_examples = DatasetBuilder.from_tsv(data_path)
    
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")
    
    # Split
    split_idx = int(len(all_examples) * split_ratio)
    train_examples = all_examples[:split_idx]
    val_examples = all_examples[split_idx:]
    
    train_dataset = HybridReasoningDataset(train_examples)
    val_dataset = HybridReasoningDataset(val_examples)
    
    return train_dataset, val_dataset
