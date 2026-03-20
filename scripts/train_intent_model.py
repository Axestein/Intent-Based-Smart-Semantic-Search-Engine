import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.intent_classifier import train_intent_classifier
import json
import argparse

def prepare_training_data():
    """Prepare training data for intent classification"""
    
    # Sample training data
    training_data = [
        # Factual queries
        {"query": "What is the capital of France?", "intent": "factual_query"},
        {"query": "Who invented the telephone?", "intent": "factual_query"},
        {"query": "How tall is Mount Everest?", "intent": "factual_query"},
        {"query": "What is the population of Tokyo?", "intent": "factual_query"},
        {"query": "When was the first iPhone released?", "intent": "factual_query"},
        
        # How-to queries
        {"query": "How to bake a cake", "intent": "how_to"},
        {"query": "How to learn programming", "intent": "how_to"},
        {"query": "Steps to change a tire", "intent": "how_to"},
        {"query": "How to make coffee", "intent": "how_to"},
        {"query": "Guide to meditation", "intent": "how_to"},
        
        # Comparison queries
        {"query": "iPhone vs Samsung", "intent": "comparison"},
        {"query": "Compare Python and Java", "intent": "comparison"},
        {"query": "Windows vs Mac", "intent": "comparison"},
        {"query": "Tesla vs Toyota", "intent": "comparison"},
        {"query": "Netflix vs Hulu", "intent": "comparison"},
        
        # Recommendation queries
        {"query": "Best restaurants in NYC", "intent": "recommendation"},
        {"query": "Top movies 2024", "intent": "recommendation"},
        {"query": "Good books to read", "intent": "recommendation"},
        {"query": "Recommended laptops for students", "intent": "recommendation"},
        {"query": "Best coffee shops near me", "intent": "recommendation"},
        
        # Definition queries
        {"query": "What does API mean?", "intent": "definition"},
        {"query": "Define machine learning", "intent": "definition"},
        {"query": "What is blockchain?", "intent": "definition"},
        {"query": "Meaning of life", "intent": "definition"},
        {"query": "Explain quantum physics", "intent": "definition"},
        
        # Location-based queries
        {"query": "Coffee shops near me", "intent": "location_based"},
        {"query": "Restaurants in Paris", "intent": "location_based"},
        {"query": "Hotels around Times Square", "intent": "location_based"},
        {"query": "Gas stations nearby", "intent": "location_based"},
        {"query": "Museums in London", "intent": "location_based"},
        
        # Temporal queries
        {"query": "News today", "intent": "temporal"},
        {"query": "Weather tomorrow", "intent": "temporal"},
        {"query": "Events this weekend", "intent": "temporal"},
        {"query": "Stock price yesterday", "intent": "temporal"},
        {"query": "Appointments next week", "intent": "temporal"},
    ]
    
    return training_data

def main():
    parser = argparse.ArgumentParser(description='Train intent classifier')
    parser.add_argument('--data', type=str, help='Path to training data JSON')
    parser.add_argument('--output', type=str, default='models/intent_classifier',
                       help='Output path for trained model')
    
    args = parser.parse_args()
    
    # Load or prepare training data
    if args.data:
        with open(args.data, 'r') as f:
            training_data = json.load(f)
    else:
        training_data = prepare_training_data()
    
    print(f"Training with {len(training_data)} examples")
    
    # Train classifier
    classifier = train_intent_classifier(training_data, args.output)
    
    print(f"Model saved to {args.output}")
    
    # Test the model
    test_queries = [
        "How to cook pasta",
        "What is the capital of Italy?",
        "iPhone vs Android",
        "Best pizza in Chicago",
        "News from yesterday"
    ]
    
    print("\nTesting trained model:")
    for query in test_queries:
        result = classifier.classify_intent(query)
        print(f"Query: '{query}'")
        print(f"Intent: {result['primary_intent']} "
              f"(confidence: {result['confidence']:.2f})")
        print("-" * 50)

if __name__ == "__main__":
    main()