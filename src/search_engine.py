from src.intent_classifier import IntentClassifier
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import pickle
import os
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
        print(f"Loading sentence transformer model: {model_name}")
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
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.document_embeddings.astype('float32'))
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
        if self.index is None or len(self.documents) == 0:
            return []
        
        # Encode query
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # Normalize query embedding
        faiss.normalize_L2(query_embedding.astype('float32'))
        
        # Search in FAISS
        scores, indices = self.index.search(query_embedding.astype('float32'), min(k, len(self.documents)))
        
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
                if intent_info and intent_info.get('primary_intent') != 'ambiguous':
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
        query_lower = query.lower()
        result_text = result['text'].lower()
        metadata = result['metadata']
        
        # Boost based on intent type
        if intent == "location_based":
            # Check if result has location info
            location = metadata.get('location', '').lower() if metadata.get('location') else ''
            if location and location in query_lower:
                boost_factor = 1.5
            elif 'near' in query_lower and metadata.get('location'):
                boost_factor = 1.3
                
        elif intent == "how_to":
            # Check if result is a how-to guide
            if metadata.get('type') == 'how_to' or 'how to' in result_text:
                boost_factor = 1.4
            elif 'steps' in metadata or 'instructions' in result_text:
                boost_factor = 1.3
                
        elif intent == "comparison":
            # Check if result contains compared entities
            entities = intent_info.get('entities', [])
            if entities:
                if all(entity.lower() in result_text for entity in entities):
                    boost_factor = 2.0
                elif any(entity.lower() in result_text for entity in entities):
                    boost_factor = 1.3
            elif 'vs' in result_text or 'versus' in result_text or 'compared' in result_text:
                boost_factor = 1.5
                
        elif intent == "recommendation":
            # Check if result is a recommendation
            if metadata.get('type') == 'recommendation':
                boost_factor = 1.5
            elif 'best' in result_text or 'top' in result_text or 'recommended' in result_text:
                boost_factor = 1.3
                
        elif intent == "definition":
            # Check if result provides definition
            if metadata.get('type') == 'definition':
                boost_factor = 1.5
            elif 'is defined as' in result_text or 'refers to' in result_text or 'means' in result_text:
                boost_factor = 1.3
        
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
        if self.index is None or len(self.documents) == 0:
            return []
        
        # Semantic search
        semantic_results = self.search(query, k=k*2)
        
        # Simple keyword matching
        query_words = set(query.lower().split())
        keyword_results = []
        
        for idx, doc in enumerate(self.documents):
            doc_words = set(doc.lower().split())
            common_words = query_words.intersection(doc_words)
            if common_words:
                keyword_score = len(common_words) / len(query_words)
                keyword_results.append({
                    'idx': idx,
                    'score': keyword_score,
                    'text': doc,
                    'metadata': self.metadata[idx]
                })
        
        # Sort keyword results
        keyword_results.sort(key=lambda x: x['score'], reverse=True)
        keyword_results = keyword_results[:k]
        
        # Combine scores
        combined_dict = {}
        
        # Add semantic results
        for i, r in enumerate(semantic_results):
            combined_dict[i] = {
                'result': r,
                'semantic_score': r['score'],
                'keyword_score': 0,
                'text': r['text']
            }
        
        # Add keyword results
        for kr in keyword_results:
            found = False
            for key, value in combined_dict.items():
                if value['text'] == kr['text']:
                    value['keyword_score'] = kr['score']
                    found = True
                    break
            if not found:
                # Add new result
                new_idx = len(combined_dict)
                combined_dict[new_idx] = {
                    'result': {
                        'rank': 0,
                        'score': 0,
                        'text': kr['text'],
                        'metadata': kr['metadata']
                    },
                    'semantic_score': 0,
                    'keyword_score': kr['score'],
                    'text': kr['text']
                }
        
        # Calculate combined scores
        combined_results = []
        for value in combined_dict.values():
            semantic = value['semantic_score']
            keyword = value['keyword_score']
            combined_score = (1 - keyword_weight) * semantic + keyword_weight * keyword
            
            result = value['result'].copy()
            result['score'] = combined_score
            result['semantic_score'] = semantic
            result['keyword_score'] = keyword
            combined_results.append(result)
        
        # Sort by combined score
        combined_results.sort(key=lambda x: x['score'], reverse=True)
        
        return combined_results[:k]


class IntentSemanticSearchEngine:
    """
    Main orchestrator for intent-based semantic search
    """
    
    def __init__(self, 
                 intent_model_path: Optional[str] = None,
                 search_index_path: Optional[str] = None):
        """
        Initialize the complete search engine
        
        Args:
            intent_model_path: Path to trained intent classifier
            search_index_path: Path to semantic search index
        """
        logger.info("Initializing Intent-Based Semantic Search Engine")
        
        # Initialize components
        self.intent_classifier = IntentClassifier(model_path=intent_model_path)
        self.search_engine = SemanticSearchEngine()
        
        # Load search index if path provided
        if search_index_path and os.path.exists(f"{search_index_path}.faiss"):
            self.load_search_index(search_index_path)
            
        logger.info("Search engine initialized successfully")
    
    def load_search_index(self, path: str):
        """Load semantic search index"""
        self.search_engine.load_index(path)
    
    def search(self, 
               query: str, 
               top_k: int = 10,
               use_intent: bool = True,
               use_hybrid: bool = False) -> Dict:
        """
        Perform intent-based semantic search
        
        Args:
            query: User search query
            top_k: Number of results
            use_intent: Whether to use intent classification
            use_hybrid: Whether to use hybrid search
            
        Returns:
            Complete search response with intent and results
        """
        logger.info(f"Processing query: {query}")
        
        response = {
            "query": query,
            "intent": None,
            "results": [],
            "metadata": {
                "result_count": 0,
                "search_type": "semantic"
            }
        }
        
        # Step 1: Classify intent (if enabled)
        if use_intent:
            intent_info = self.intent_classifier.classify_intent(query)
            intent_params = self.intent_classifier.extract_intent_parameters(
                query, intent_info['primary_intent']
            )
            
            response['intent'] = {
                "primary": intent_info['primary_intent'],
                "confidence": intent_info['confidence'],
                "parameters": intent_params,
                "alternatives": intent_info.get('alternative_intents', [])
            }
            
            logger.info(f"Intent classified: {intent_info['primary_intent']} "
                       f"(confidence: {intent_info['confidence']:.2f})")
        else:
            intent_info = None
        
        # Step 2: Perform search
        try:
            if use_hybrid:
                results = self.search_engine.hybrid_search(
                    query, 
                    keyword_weight=0.3,
                    k=top_k
                )
                response['metadata']['search_type'] = 'hybrid'
            else:
                results = self.search_engine.search(
                    query,
                    intent_info=intent_info if use_intent else None,
                    k=top_k
                )
                response['metadata']['search_type'] = 'semantic'
            
            response['results'] = results
            response['metadata']['result_count'] = len(results)
            
        except Exception as e:
            logger.error(f"Search error: {e}")
            response['metadata']['error'] = str(e)
        
        return response
    
    def add_documents(self, documents: List[Dict], index_path: Optional[str] = None):
        """
        Add documents to the search index
        
        Args:
            documents: List of document dicts with 'text' and 'metadata'
            index_path: Path to save index
        """
        self.search_engine.build_index(documents, index_path)
        logger.info(f"Added {len(documents)} documents to index")
    
    def get_search_suggestions(self, query: str, limit: int = 5) -> List[str]:
        """
        Get search suggestions based on partial query
        
        Args:
            query: Partial query
            limit: Number of suggestions
            
        Returns:
            List of suggestions
        """
        if not self.search_engine.documents:
            return []
        
        # Simple prefix-based suggestions from documents
        suggestions = []
        query_lower = query.lower()
        
        for doc in self.search_engine.documents:
            # Get first few words of each document
            words = doc.lower().split()[:10]
            for word in words:
                if word.startswith(query_lower) and len(word) > 2 and word not in suggestions:
                    suggestions.append(word)
                    if len(suggestions) >= limit:
                        break
            if len(suggestions) >= limit:
                break
        
        return suggestions
    
    def explain_search(self, query: str, result_index: int = 0) -> Dict:
        """
        Explain why a particular result was returned
        
        Args:
            query: Search query
            result_index: Index of result to explain
            
        Returns:
            Explanation of the search result
        """
        response = self.search(query, top_k=result_index+1)
        
        if result_index >= len(response['results']):
            return {"error": "Result index out of range"}
        
        result = response['results'][result_index]
        
        explanation = {
            "query": query,
            "result_text": result['text'][:200] + "..." if len(result['text']) > 200 else result['text'],
            "score": result['score'],
            "factors": []
        }
        
        # Explain semantic similarity
        query_embedding = self.search_engine.model.encode([query])
        result_embedding = self.search_engine.model.encode([result['text']])
        
        from sklearn.metrics.pairwise import cosine_similarity
        semantic_similarity = cosine_similarity(query_embedding, result_embedding)[0][0]
        
        explanation['factors'].append({
            "factor": "semantic_similarity",
            "score": float(semantic_similarity),
            "description": "How similar the meaning is to your query"
        })
        
        # Explain keyword matches
        query_words = set(query.lower().split())
        result_words = set(result['text'].lower().split())
        common_words = query_words.intersection(result_words)
        
        if common_words:
            explanation['factors'].append({
                "factor": "keyword_match",
                "matched_words": list(common_words),
                "description": f"Matches keywords: {', '.join(common_words)}"
            })
        
        # Explain intent boost if applied
        if 'intent_boost' in result:
            explanation['factors'].append({
                "factor": "intent_boost",
                "boost": result['intent_boost'],
                "description": f"Boosted because it matches your intent"
            })
        
        return explanation