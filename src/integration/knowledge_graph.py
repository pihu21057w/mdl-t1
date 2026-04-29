"""
Knowledge Graph Module - Structured Memory

Manages entity relationships in a graph structure with:
- Node embeddings
- Edge types and weights
- Graph traversal and reasoning
- Memory updates
"""

from typing import Dict, List, Set, Tuple, Optional, Any
from dataclasses import dataclass, field
import numpy as np
import json
from collections import defaultdict
import heapq


@dataclass
class Node:
    """Graph node representing an entity."""
    id: str
    name: str
    embedding: np.ndarray
    attributes: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other):
        return isinstance(other, Node) and self.id == other.id


@dataclass
class Edge:
    """Graph edge representing a relationship."""
    source_id: str
    target_id: str
    relation_type: str
    weight: float = 1.0
    properties: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0
    
    def __hash__(self):
        return hash((self.source_id, self.target_id, self.relation_type))
    
    def __eq__(self, other):
        return (isinstance(other, Edge) and 
                self.source_id == other.source_id and 
                self.target_id == other.target_id and
                self.relation_type == other.relation_type)


class KnowledgeGraph:
    """
    Dynamic knowledge graph for storing and reasoning over entities.
    """
    
    def __init__(self, embedding_dim: int = 256):
        self.nodes: Dict[str, Node] = {}
        self.edges: Set[Edge] = set()
        self.edge_index: Dict[str, List[Edge]] = defaultdict(list)  # source -> edges
        self.embedding_dim = embedding_dim
        
        # Relation types registry
        self.relation_types: Set[str] = set()
        
        # Statistics
        self.update_history: List[Dict] = []
    
    def add_node(
        self,
        node_id: str,
        name: str,
        embedding: Optional[np.ndarray] = None,
        confidence: float = 1.0,
        **attributes
    ) -> Node:
        """Add or update a node."""
        
        if embedding is None:
            embedding = np.random.randn(self.embedding_dim).astype(np.float32)
        
        node = Node(
            id=node_id,
            name=name,
            embedding=embedding,
            attributes=attributes,
            confidence=confidence
        )
        
        self.nodes[node_id] = node
        self.update_history.append({
            "type": "add_node",
            "node_id": node_id,
            "name": name
        })
        
        return node
    
    def add_edge(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
        confidence: float = 1.0,
        **properties
    ) -> Edge:
        """Add or update an edge."""
        
        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError(f"Node not found: {source_id} or {target_id}")
        
        edge = Edge(
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            weight=weight,
            properties=properties,
            confidence=confidence
        )
        
        # Remove old edge if exists
        for old_edge in list(self.edges):
            if (old_edge.source_id == source_id and 
                old_edge.target_id == target_id and 
                old_edge.relation_type == relation_type):
                self.edges.remove(old_edge)
                self.edge_index[source_id].remove(old_edge)
        
        self.edges.add(edge)
        self.edge_index[source_id].append(edge)
        self.relation_types.add(relation_type)
        
        self.update_history.append({
            "type": "add_edge",
            "source": source_id,
            "target": target_id,
            "relation": relation_type
        })
        
        return edge
    
    def get_node(self, node_id: str) -> Optional[Node]:
        """Retrieve a node."""
        return self.nodes.get(node_id)
    
    def get_neighbors(self, node_id: str, relation_type: str = None) -> List[Tuple[Node, Edge]]:
        """
        Get all neighbors of a node.
        
        Args:
            node_id: Source node
            relation_type: Optional filter by relation type
            
        Returns:
            List of (neighbor_node, edge) tuples
        """
        
        neighbors = []
        
        for edge in self.edge_index.get(node_id, []):
            if relation_type is None or edge.relation_type == relation_type:
                target_node = self.nodes.get(edge.target_id)
                if target_node:
                    neighbors.append((target_node, edge))
        
        return neighbors
    
    def find_paths(
        self,
        start_id: str,
        end_id: str,
        max_depth: int = 3,
        relation_filter: Optional[List[str]] = None
    ) -> List[List[Tuple[Node, Edge]]]:
        """
        Find paths between two nodes using BFS.
        
        Returns:
            List of paths, each path is list of (node, edge) tuples
        """
        
        if start_id not in self.nodes or end_id not in self.nodes:
            return []
        
        paths = []
        queue = [(start_id, [])]
        visited = set()
        
        while queue:
            current_id, path = queue.pop(0)
            
            if len(path) > max_depth:
                continue
            
            if current_id == end_id and len(path) > 0:
                paths.append(path)
                continue
            
            if current_id in visited and len(path) > 0:
                continue
            
            visited.add(current_id)
            
            # Get neighbors
            for neighbor, edge in self.get_neighbors(current_id):
                if relation_filter and edge.relation_type not in relation_filter:
                    continue
                
                new_path = path + [(neighbor, edge)]
                queue.append((neighbor.id, new_path))
        
        return paths
    
    def get_relation_counts(self) -> Dict[str, int]:
        """Get count of each relation type."""
        counts = defaultdict(int)
        for edge in self.edges:
            counts[edge.relation_type] += 1
        return dict(counts)
    
    def get_node_degree(self, node_id: str) -> Dict[str, int]:
        """Get in-degree and out-degree for a node."""
        
        out_degree = len(self.edge_index.get(node_id, []))
        
        in_degree = 0
        for edge in self.edges:
            if edge.target_id == node_id:
                in_degree += 1
        
        return {"out_degree": out_degree, "in_degree": in_degree}
    
    def find_similar_nodes(
        self,
        node_id: str,
        top_k: int = 5,
        similarity_threshold: float = 0.5
    ) -> List[Tuple[Node, float]]:
        """
        Find similar nodes using embedding similarity (cosine).
        """
        
        if node_id not in self.nodes:
            return []
        
        source_node = self.nodes[node_id]
        source_emb = source_node.embedding
        
        similarities = []
        
        for other_id, other_node in self.nodes.items():
            if other_id == node_id:
                continue
            
            # Cosine similarity
            sim = np.dot(source_emb, other_node.embedding) / (
                np.linalg.norm(source_emb) * np.linalg.norm(other_node.embedding) + 1e-8
            )
            
            if sim >= similarity_threshold:
                similarities.append((other_node, sim))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def get_subgraph(self, center_id: str, hop_distance: int = 1) -> 'KnowledgeGraph':
        """
        Extract subgraph within hop_distance from center node.
        """
        
        sub_graph = KnowledgeGraph(embedding_dim=self.embedding_dim)
        
        # BFS to find all nodes within distance
        queue = [(center_id, 0)]
        visited = set()
        nodes_in_subgraph = set()
        
        while queue:
            node_id, distance = queue.pop(0)
            
            if node_id in visited:
                continue
            
            visited.add(node_id)
            nodes_in_subgraph.add(node_id)
            
            if distance < hop_distance:
                for neighbor, _ in self.get_neighbors(node_id):
                    if neighbor.id not in visited:
                        queue.append((neighbor.id, distance + 1))
        
        # Copy nodes
        for node_id in nodes_in_subgraph:
            node = self.nodes[node_id]
            sub_graph.add_node(
                node.id, node.name, 
                embedding=node.embedding.copy(),
                confidence=node.confidence,
                **node.attributes
            )
        
        # Copy edges
        for edge in self.edges:
            if edge.source_id in nodes_in_subgraph and edge.target_id in nodes_in_subgraph:
                sub_graph.add_edge(
                    edge.source_id,
                    edge.target_id,
                    edge.relation_type,
                    weight=edge.weight,
                    confidence=edge.confidence,
                    **edge.properties
                )
        
        return sub_graph
    
    def to_dict(self) -> Dict:
        """Serialize graph to dict."""
        
        return {
            "nodes": [
                {
                    "id": node.id,
                    "name": node.name,
                    "confidence": node.confidence,
                    "attributes": node.attributes
                }
                for node in self.nodes.values()
            ],
            "edges": [
                {
                    "source": edge.source_id,
                    "target": edge.target_id,
                    "relation": edge.relation_type,
                    "weight": edge.weight,
                    "confidence": edge.confidence
                }
                for edge in self.edges
            ],
            "stats": {
                "num_nodes": len(self.nodes),
                "num_edges": len(self.edges),
                "num_relation_types": len(self.relation_types),
                "relation_counts": self.get_relation_counts()
            }
        }
    
    def from_dict(self, data: Dict) -> None:
        """Load graph from dict."""
        
        # Load nodes
        for node_data in data.get("nodes", []):
            self.add_node(
                node_data["id"],
                node_data["name"],
                confidence=node_data.get("confidence", 1.0),
                **node_data.get("attributes", {})
            )
        
        # Load edges
        for edge_data in data.get("edges", []):
            self.add_edge(
                edge_data["source"],
                edge_data["target"],
                edge_data["relation"],
                weight=edge_data.get("weight", 1.0),
                confidence=edge_data.get("confidence", 1.0)
            )
