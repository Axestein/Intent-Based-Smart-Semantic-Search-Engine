import unittest
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.search_engine import IntentSemanticSearchEngine
import json

class TestIntentSemanticSearch(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        """Set up test fixtures"""
        cls.search_engine = IntentSemanticSearchEngine()
        
        # Load test documents
        with open('data/sample_documents.json', 'r') as f:
            documents = json.load(f)
        
        cls.search_engine.add_documents(documents)
    
    def test_intent_classification(self):
        """Test intent classification"""
        test_cases = [
            {
                "query": "What is the capital of France?",
                "expected_intent": "factual_query"
            },
            {
                "query": "How to make pasta",
                "expected_intent": "how_to"
            },
            {
                "query": "iPhone vs Samsung",
                "expected_intent": "comparison"
            },
            {
                "query": "Best restaurants in New York",
                "expected_intent": "recommendation"
            }
        ]
        
        for case in test_cases:
            with self.subTest(query=case["query"]):
                result = self.search_engine.intent_classifier.classify_intent(
                    case["query"]
                )
                self.assertEqual(
                    result["primary_intent"],
                    case["expected_intent"]
                )
                self.assertGreater(result["confidence"], 0.5)
    
    def test_semantic_search(self):
        """Test semantic search functionality"""
        query = "Eiffel Tower location"
        results = self.search_engine.search(query, use_intent=False)
        
        self.assertGreater(len(results["results"]), 0)
        self.assertIn("paris", results["results"][0]["text"].lower())
    
    def test_intent_based_search(self):
        """Test intent-based search"""
        query = "How to make pasta"
        results = self.search_engine.search(query, use_intent=True)
        
        self.assertEqual(results["intent"]["primary"], "how_to")
        self.assertGreater(len(results["results"]), 0)
        
        # Check if results have intent-specific summaries
        if "summary" in results["results"][0]:
            self.assertIn("steps", results["results"][0]["summary"].lower())
    
    def test_hybrid_search(self):
        """Test hybrid search"""
        query = "technology comparison"
        semantic_results = self.search_engine.search(
            query, use_hybrid=False
        )
        hybrid_results = self.search_engine.search(
            query, use_hybrid=True
        )
        
        # Hybrid search should return results
        self.assertGreater(len(hybrid_results["results"]), 0)
    
    def test_search_suggestions(self):
        """Test search suggestions"""
        suggestions = self.search_engine.get_search_suggestions("paris")
        self.assertGreater(len(suggestions), 0)
        self.assertTrue(any("paris" in s.lower() for s in suggestions))
    
    def test_search_explanation(self):
        """Test search explanation"""
        query = "Eiffel Tower"
        explanation = self.search_engine.explain_search(query, 0)
        
        self.assertIn("query", explanation)
        self.assertIn("factors", explanation)
        self.assertGreater(len(explanation["factors"]), 0)

if __name__ == "__main__":
    unittest.main()