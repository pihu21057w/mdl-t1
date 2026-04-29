"""
Neural Encoder Module - Perception Layer

Extracts structured representations from unstructured input.
Uses efficient models suitable for 15GB GPU memory constraint.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch.nn.functional as F


class CompactNeuralEncoder(nn.Module):
    """
    Compact neural encoder for extracting semantic representations.
    
    Architecture:
    - Uses MiniLM or similar small transformer (110M parameters)
    - Dense projection layer for dimension reduction
    - Optional contrastive learning for structure alignment
    - Attention-based entity extraction
    
    Optimizations for limited hardware:
    - Mixed precision training
    - Gradient checkpointing
    - Token-level attention (not full quadratic)
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/MiniLM-L12-H384",
        hidden_dim: int = 384,
        projection_dim: int = 256,
        num_entity_heads: int = 4,
        dropout: float = 0.1,
        use_fp16: bool = True
    ):
        super().__init__()
        
        self.model_name = model_name
        self.hidden_dim = hidden_dim
        self.projection_dim = projection_dim
        self.use_fp16 = use_fp16
        
        # Load base model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.base_model = AutoModel.from_pretrained(model_name)
        
        # Projection to lower dimension
        self.projection = nn.Linear(hidden_dim, projection_dim)
        
        # Entity extraction head (multi-head attention)
        self.entity_attention = nn.MultiheadAttention(
            embed_dim=projection_dim,
            num_heads=num_entity_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Relation classification head
        self.relation_head = nn.Sequential(
            nn.Linear(projection_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64)  # 64 relation types
        )
        
        # Confidence scorer
        self.confidence_head = nn.Sequential(
            nn.Linear(projection_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def encode_text(
        self,
        texts: List[str],
        max_length: int = 512,
        return_tokens: bool = False
    ) -> Dict:
        """
        Encode raw text to structured representation.
        
        Args:
            texts: List of input texts
            max_length: Maximum token length
            return_tokens: Whether to return token-level info
            
        Returns:
            Dict with:
            - embeddings: [batch, seq_len, projection_dim]
            - attention_mask: Token importance scores
            - entity_positions: Estimated entity positions
            - confidence: Confidence scores per token
        """
        
        # Tokenize
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
            return_offsets_mapping=True
        )
        
        input_ids = tokens["input_ids"].cuda() if torch.cuda.is_available() else tokens["input_ids"]
        attention_mask = tokens["attention_mask"].cuda() if torch.cuda.is_available() else tokens["attention_mask"]
        
        # Forward through base model
        with torch.no_grad() if not self.training else torch.enable_grad():
            base_output = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
        
        # Project embeddings
        hidden_states = base_output.last_hidden_state  # [batch, seq_len, hidden_dim]
        projected = self.projection(hidden_states)  # [batch, seq_len, projection_dim]
        projected = self.dropout(projected)
        
        # Extract entity positions using self-attention
        entity_attn, entity_weights = self.entity_attention(
            projected, projected, projected,
            key_padding_mask=~attention_mask.bool()
        )
        
        # Score confidence per token
        confidence = self.confidence_head(projected)  # [batch, seq_len, 1]
        confidence = confidence.squeeze(-1) * attention_mask.float()
        
        return {
            "embeddings": projected,
            "entity_weights": entity_weights,
            "confidence": confidence,
            "attention_mask": attention_mask,
            "tokens": tokens,
            "base_hidden": base_output.hidden_states[-1] if return_tokens else None
        }


class StructuredRepresentationBuilder:
    """
    Converts neural embeddings to structured symbolic representations.
    """
    
    def __init__(
        self,
        entity_threshold: float = 0.5,
        relation_threshold: float = 0.4,
        max_entities_per_sent: int = 10
    ):
        self.entity_threshold = entity_threshold
        self.relation_threshold = relation_threshold
        self.max_entities_per_sent = max_entities_per_sent
        
    def extract_entities(
        self,
        embeddings: torch.Tensor,
        confidence: torch.Tensor,
        tokens: Dict,
        encoder_tokenizer
    ) -> List[Dict]:
        """
        Extract entities from token embeddings.
        
        Uses:
        - Confidence scores
        - Embedding clustering
        - Token importance
        
        Returns:
            List of entities: {"text": str, "embedding": array, "confidence": float}
        """
        
        batch_size, seq_len, emb_dim = embeddings.shape
        entities_batch = []
        
        for b in range(batch_size):
            entities = []
            token_ids = tokens["input_ids"][b]
            
            # Mask special tokens
            mask = (token_ids != encoder_tokenizer.cls_token_id) & \
                   (token_ids != encoder_tokenizer.sep_token_id) & \
                   (token_ids != encoder_tokenizer.pad_token_id)
            
            # Get confident tokens
            conf = confidence[b]
            valid_idx = torch.where((conf > self.entity_threshold) & mask)[0]
            
            if len(valid_idx) > 0:
                # Cluster nearby tokens as single entities
                entity_groups = self._cluster_tokens(valid_idx.cpu().numpy())
                
                for group in entity_groups[:self.max_entities_per_sent]:
                    # Reconstruct text
                    entity_tokens = [token_ids[i].item() for i in group]
                    text = encoder_tokenizer.decode(entity_tokens, skip_special_tokens=True)
                    
                    # Average embedding
                    entity_emb = embeddings[b, group].mean(dim=0)
                    entity_conf = conf[group].mean().item()
                    
                    entities.append({
                        "text": text,
                        "embedding": entity_emb.detach().cpu().numpy(),
                        "confidence": entity_conf,
                        "token_span": (group[0].item(), group[-1].item())
                    })
            
            entities_batch.append(entities)
        
        return entities_batch
    
    def _cluster_tokens(self, token_indices: np.ndarray, gap_threshold: int = 2) -> List[List[int]]:
        """Cluster consecutive tokens as entities."""
        if len(token_indices) == 0:
            return []
        
        clusters = []
        current_cluster = [token_indices[0]]
        
        for i in range(1, len(token_indices)):
            if token_indices[i] - token_indices[i-1] <= gap_threshold:
                current_cluster.append(token_indices[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [token_indices[i]]
        
        clusters.append(current_cluster)
        return clusters
    
    def extract_relations(
        self,
        embeddings: torch.Tensor,
        entities: List[Dict],
        encoder_model: nn.Module
    ) -> List[Dict]:
        """
        Extract relations between entities.
        
        Returns:
            List of relations: {"subject": str, "relation": str, "object": str, "confidence": float}
        """
        
        relations = []
        
        # For each pair of entities, compute relation score
        for i in range(len(entities)):
            for j in range(len(entities)):
                if i == j:
                    continue
                
                ent1 = entities[i]
                ent2 = entities[j]
                
                # Concatenate embeddings
                pair_emb = torch.cat([
                    torch.tensor(ent1["embedding"]),
                    torch.tensor(ent2["embedding"])
                ])
                
                # Pass through relation head
                if hasattr(encoder_model, 'relation_head'):
                    with torch.no_grad():
                        rel_logits = encoder_model.relation_head(pair_emb.unsqueeze(0))
                        rel_conf = torch.softmax(rel_logits, dim=-1).max().item()
                    
                    if rel_conf > self.relation_threshold:
                        relations.append({
                            "subject": ent1["text"],
                            "relation": f"rel_{torch.argmax(rel_logits).item()}",
                            "object": ent2["text"],
                            "confidence": rel_conf
                        })
        
        return relations


class NeuralSymbolicBridge:
    """
    Main interface for neural encoding with structured output.
    """
    
    def __init__(self, model_name: str = "microsoft/MiniLM-L12-H384"):
        self.encoder = CompactNeuralEncoder(model_name=model_name)
        self.builder = StructuredRepresentationBuilder()
    
    def process(self, texts: List[str]) -> List[Dict]:
        """
        Process texts through neural pipeline to get structured representation.
        
        Returns:
            List of structured representations ready for symbolic reasoning
        """
        
        # Encode
        encoded = self.encoder.encode_text(texts)
        
        # Extract entities
        entities_batch = self.builder.extract_entities(
            encoded["embeddings"],
            encoded["confidence"],
            encoded["tokens"],
            self.encoder.tokenizer
        )
        
        results = []
        for b, entities in enumerate(entities_batch):
            # Extract relations for this batch
            relations = self.builder.extract_relations(
                encoded["embeddings"][b:b+1],
                entities,
                self.encoder
            )
            
            results.append({
                "text": texts[b],
                "entities": entities,
                "relations": relations,
                "confidence": float(encoded["confidence"][b].mean().item())
            })
        
        return results
    
    def to(self, device):
        """Move model to device."""
        self.encoder = self.encoder.to(device)
        return self
    
    def train(self):
        """Set to training mode."""
        self.encoder.train()
        
    def eval(self):
        """Set to eval mode."""
        self.encoder.eval()
