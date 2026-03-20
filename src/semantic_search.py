from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import pickle
import os
from tqdm import tqdm

class SemanticSearchEngine:
    """
    Semantic Search Engine using Sentence Transformers and FAISS
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the semantic search engine
        
        Args:
            model_name: Sentence transformer model name
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.documents = []
        self.document_embeddings = None
        self.metadata = []
        
    def encode_documents(self, documents: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode documents into embeddings
        
        Args:
            documents: List of document texts
            batch_size: Batch size for encoding
            
        Returns:
            Array of document embeddings
        """
        embeddings = []
        for i in tqdm(range(0, len(documents), batch_size), desc="Encoding documents"):
            batch = documents[i:i+batch_size]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def build_index(self, documents: List[Dict[str, Any]], index_path: Optional[str] = None):
        """
        Build FAISS index from documents
        
        Args:
            documents: List of document dicts with 'text' and 'metadata'
            index_path: Optional path to save index
        """
        self.documents = [doc['text'] for doc in documents]
        self.metadata = [doc.get('metadata', {}) for doc in documents]
        
        # Encode documents
        print("Encoding documents...")
        self.document_embeddings = self.encode_documents(self.documents)
        
        # Build FAISS index
        dimension = self.document_embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        self.index.add(self.document_embeddings.astype('float32'))
        
        print(f"Index built with {len(self.documents)} documents")
        
        # Save index if path provided
        if index_path:
            self.save_index(index_path)
    
    def search(self, query: str, intent_info: Optional[Dict] = None, k: int = 10) -> List[Dict]:
        """
        Perform semantic search
        
        Args:
            query: Search query
            intent_info: Intent classification results
            k: Number of results to return
            
        Returns:
            List of search results with scores and metadata
        """
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Search in FAISS
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Format results
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx >= 0 and idx < len(self.documents):
                result = {
                    "rank": i + 1,
                    "score": float(score),
                    "text": self.documents[idx],
                    "metadata": self.metadata[idx] if idx < len(self.metadata) else {}
                }
                
                # Apply intent-based re-ranking if intent info provided
                if intent_info:
                    result = self.apply_intent_ranking(result, intent_info, query)
                    
                results.append(result)
        
        return results
    
    def apply_intent_ranking(self, result: Dict, intent_info: Dict, query: str) -> Dict:
        """
        Apply intent-based re-ranking to results
        
        Args:
            result: Original search result
            intent_info: Intent classification results
            query: Original query
            
        Returns:
            Re-ranked result with adjusted score
        """
        intent = intent_info.get('primary_intent', 'unknown')
        boost_factor = 1.0
        
        # Boost based on intent type
        if intent == "location_based" and result['metadata'].get('location'):
            if result['metadata']['location'].lower() in query.lower():
                boost_factor = 1.5
                
        elif intent == "temporal" and result['metadata'].get('date'):
            boost_factor = 1.3
            
        elif intent == "how_to" and 'steps' in result['metadata']:
            boost_factor = 1.4
            
        elif intent == "comparison":
            # Check if result contains compared entities
            entities = intent_info.get('entities', [])
            result_text = result['text'].lower()
            if all(entity.lower() in result_text for entity in entities):
                boost_factor = 2.0
        
        # Apply boost
        result['original_score'] = result['score']
        result['score'] = result['score'] * boost_factor
        result['intent_boost'] = boost_factor
        
        return result
    
    def save_index(self, path: str):
        """Save FAISS index and documents"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}.faiss")
        
        # Save documents and metadata
        with open(f"{path}.pkl", 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'metadata': self.metadata,
                'embeddings': self.document_embeddings
            }, f)
            
        print(f"Index saved to {path}")
    
    def load_index(self, path: str):
        """Load FAISS index and documents"""
        # Load FAISS index
        self.index = faiss.read_index(f"{path}.faiss")
        
        # Load documents and metadata
        with open(f"{path}.pkl", 'rb') as f:
            data = pickle.load(f)
            self.documents = data['documents']
            self.metadata = data['metadata']
            self.document_embeddings = data['embeddings']
            
        print(f"Index loaded from {path}")
    
    def hybrid_search(self, query: str, keyword_weight: float = 0.3, k: int = 10) -> List[Dict]:
        """
        Perform hybrid search combining semantic and keyword matching
        
        Args:
            query: Search query
            keyword_weight: Weight for keyword matching (vs semantic)
            k: Number of results
            
        Returns:
            Combined search results
        """
        # Semantic search
        semantic_results = self.search(query, k=k*2)
        
        # Keyword search (simple TF-IDF approach)
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        vectorizer = TfidfVectorizer(stop_words='english')
        tfidf_matrix = vectorizer.fit_transform(self.documents)
        query_vector = vectorizer.transform([query])
        
        # Calculate cosine similarity
        from sklearn.metrics.pairwise import cosine_similarity
        keyword_scores = cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        # Get top keyword matches
        keyword_indices = np.argsort(keyword_scores)[::-1][:k]
        
        # Combine scores
        combined_results = []
        semantic_dict = {r['text']: r for r in semantic_results}
        
        for idx in keyword_indices:
            doc_text = self.documents[idx]
            keyword_score = keyword_scores[idx]
            
            if doc_text in semantic_dict:
                semantic_score = semantic_dict[doc_text]['score']
                combined_score = (1 - keyword_weight) * semantic_score + keyword_weight * keyword_score
                
                result = semantic_dict[doc_text].copy()
                result['score'] = combined_score
                result['keyword_score'] = keyword_score
                result['semantic_score'] = semantic_score
                combined_results.append(result)
        
        # Sort by combined score
        combined_results.sort(key=lambda x: x['score'], reverse=True)
        
        return combined_results[:k]