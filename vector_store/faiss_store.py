"""
FAISS-based vector store with metadata persistence.

This module implements a vector database using FAISS IndexFlatIP for cosine
similarity search. Metadata is persisted alongside the index using pickle.

The store expects normalized vectors (L2 norm = 1.0) so that inner product
equals cosine similarity.
"""

import os
import pickle
import logging
from typing import List, Dict, Tuple, Optional
import numpy as np
import faiss

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """
    Vector store using FAISS IndexFlatIP for cosine similarity search.
    
    This class manages a FAISS index and associated metadata, providing
    methods for adding vectors and searching for similar items.
    
    Attributes:
        dimension: Dimension of the embedding vectors
        index: FAISS IndexFlatIP instance
        metadata: List of metadata dictionaries, one per vector
        index_path: Path to save/load the FAISS index
        metadata_path: Path to save/load metadata
    """
    
    def __init__(
        self,
        dimension: int = 768,
        index_path: str = "vector_store/faiss_index.bin",
        metadata_path: str = "vector_store/metadata.pkl"
    ):
        """
        Initialize the FAISS vector store.
        
        Args:
            dimension: Dimension of embedding vectors
            index_path: Path to FAISS index file
            metadata_path: Path to metadata pickle file
        """
        self.dimension = dimension
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.metadata: List[Dict] = []
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(index_path), exist_ok=True)
        
        # Load existing index or create new one
        if os.path.exists(index_path) and os.path.exists(metadata_path):
            self.load()
            logger.info(f"Loaded existing index with {self.index.ntotal} vectors")
        else:
            self.index = faiss.IndexFlatIP(dimension)
            logger.info(f"Created new FAISS index with dimension {dimension}")
    
    def add(
        self,
        embeddings: np.ndarray,
        metadata_list: List[Dict]
    ) -> None:
        """
        Add vectors and their metadata to the store.
        
        Args:
            embeddings: Numpy array of shape (n, dimension) with normalized vectors
            metadata_list: List of n metadata dictionaries, one per vector.
                          Each dict should contain relevant information like:
                          - doc_id: Document identifier
                          - chunk_id: Chunk identifier within document
                          - text: Original text content
                          - source: Source file/URL
                          - Any other relevant metadata
        
        Raises:
            ValueError: If embeddings and metadata_list have different lengths
                       or if embeddings dimension doesn't match
        """
        if len(embeddings) != len(metadata_list):
            raise ValueError(
                f"Number of embeddings ({len(embeddings)}) must match "
                f"metadata list length ({len(metadata_list)})"
            )
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) doesn't match "
                f"index dimension ({self.dimension})"
            )
        
        # Ensure embeddings are float32 and C-contiguous for FAISS
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        
        # Verify normalization (optional but recommended for debugging)
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            logger.warning(
                f"Embeddings may not be properly normalized. "
                f"Norm range: [{norms.min():.4f}, {norms.max():.4f}]"
            )
        
        # Add to FAISS index
        self.index.add(embeddings)
        
        # Add metadata
        self.metadata.extend(metadata_list)
        
        logger.info(f"Added {len(embeddings)} vectors. Total vectors: {self.index.ntotal}")
        
        # Auto-save after adding
        self.save()
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[Dict, float]]:
        """
        Search for the top-k most similar vectors.
        
        Args:
            query_embedding: Normalized query vector of shape (dimension,) or (1, dimension)
            top_k: Number of results to return
        
        Returns:
            List of (metadata, score) tuples, sorted by score (descending).
            Score represents cosine similarity (range: -1 to 1, higher is better).
        
        Raises:
            ValueError: If query_embedding dimension doesn't match index
            RuntimeError: If index is empty
        """
        if self.index.ntotal == 0:
            raise RuntimeError("Cannot search in empty index")
        
        # Reshape query if needed
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        if query_embedding.shape[1] != self.dimension:
            raise ValueError(
                f"Query embedding dimension ({query_embedding.shape[1]}) doesn't match "
                f"index dimension ({self.dimension})"
            )
        
        # Ensure query is float32 and C-contiguous
        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        
        # Ensure top_k doesn't exceed number of vectors
        top_k = min(top_k, self.index.ntotal)
        
        # Search
        scores, indices = self.index.search(query_embedding, top_k)
        
        # Build results
        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.metadata):
                results.append((self.metadata[idx], float(score)))
            else:
                logger.warning(f"Index {idx} out of range for metadata (len={len(self.metadata)})")
        
        logger.info(f"Search returned {len(results)} results")
        return results
    
    def save(self) -> None:
        """
        Save the FAISS index and metadata to disk.
        """
        try:
            # Save FAISS index
            faiss.write_index(self.index, self.index_path)
            
            # Save metadata
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.metadata, f)
            
            logger.info(f"Saved index ({self.index.ntotal} vectors) and metadata to disk")
        except Exception as e:
            logger.error(f"Error saving index: {e}")
            raise
    
    def load(self) -> None:
        """
        Load the FAISS index and metadata from disk.
        
        Raises:
            FileNotFoundError: If index or metadata files don't exist
        """
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"Index file not found: {self.index_path}")
        
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {self.metadata_path}")
        
        try:
            # Load FAISS index
            self.index = faiss.read_index(self.index_path)
            
            # Load metadata
            with open(self.metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            
            # Verify consistency
            if self.index.ntotal != len(self.metadata):
                logger.warning(
                    f"Inconsistency detected: index has {self.index.ntotal} vectors "
                    f"but metadata has {len(self.metadata)} entries"
                )
            
            logger.info(f"Loaded index with {self.index.ntotal} vectors and {len(self.metadata)} metadata entries")
        except Exception as e:
            logger.error(f"Error loading index: {e}")
            raise
    
    def clear(self) -> None:
        """
        Clear all vectors and metadata from the store.
        """
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata = []
        logger.info("Cleared all vectors and metadata")
        self.save()
    
    def get_stats(self) -> Dict:
        """
        Get statistics about the vector store.
        
        Returns:
            Dictionary with statistics (num_vectors, dimension, etc.)
        """
        return {
            "num_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "num_metadata": len(self.metadata),
            "index_path": self.index_path,
            "metadata_path": self.metadata_path
        }


if __name__ == "__main__":
    # Test the vector store
    print("Testing FAISSVectorStore...")
    
    # Create a test store
    store = FAISSVectorStore(dimension=768, index_path="test_index.bin", metadata_path="test_metadata.pkl")
    
    # Generate test data
    num_vectors = 100
    test_embeddings = np.random.randn(num_vectors, 768).astype(np.float32)
    
    # Normalize embeddings
    norms = np.linalg.norm(test_embeddings, axis=1, keepdims=True)
    test_embeddings = test_embeddings / norms
    
    test_metadata = [
        {
            "doc_id": f"doc_{i//10}",
            "chunk_id": i % 10,
            "text": f"This is test chunk {i}",
            "source": f"test_doc_{i//10}.txt"
        }
        for i in range(num_vectors)
    ]
    
    # Add to store
    store.add(test_embeddings, test_metadata)
    print(f"Added {num_vectors} vectors")
    
    # Test search
    query = test_embeddings[0].reshape(1, -1)
    results = store.search(query, top_k=5)
    
    print(f"\nTop 5 results for first vector:")
    for meta, score in results:
        print(f"  {meta['doc_id']}:{meta['chunk_id']} - Score: {score:.4f}")
    
    # Test persistence
    print("\nTesting persistence...")
    del store
    
    # Load from disk
    store2 = FAISSVectorStore(dimension=768, index_path="test_index.bin", metadata_path="test_metadata.pkl")
    stats = store2.get_stats()
    print(f"Loaded store: {stats['num_vectors']} vectors")
    
    # Clean up test files
    import os
    if os.path.exists("test_index.bin"):
        os.remove("test_index.bin")
    if os.path.exists("test_metadata.pkl"):
        os.remove("test_metadata.pkl")
    
    print("All tests passed!")
