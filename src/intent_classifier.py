import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple
import numpy as np
from sklearn.preprocessing import LabelEncoder
import json
import os

class IntentClassifier:
    """
    Intent Classification Module
    Identifies user intent from search queries
    """
    
    def __init__(self, model_name: str = "bert-base-uncased", model_path: str = None):
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Define intent categories
        self.intents = [
            "factual_query",      # "What is the capital of France?"
            "comparison",         # "Compare iPhone 14 vs Samsung S23"
            "recommendation",     # "Best restaurants in New York"
            "definition",         # "What does API mean?"
            "how_to",            # "How to cook pasta"
            "location_based",     # "Coffee shops near me"
            "temporal",           # "News from yesterday"
            "sentiment",          # "Reviews of Inception movie"
            "transactional",      # "Buy iPhone online"
            "navigational"        # "Facebook login page"
        ]
        
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(self.intents)
        
        # Initialize tokenizer
        print(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load model - either from path or pretrained
        try:
            if model_path and os.path.exists(model_path):
                print(f"Loading trained model from {model_path}")
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path
                ).to(self.device)
            else:
                print(f"Loading pretrained model: {model_name}")
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=len(self.intents)
                ).to(self.device)
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
        
    def preprocess_query(self, query: str) -> Dict:
        """Preprocess the query for intent classification"""
        return self.tokenizer(
            query,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
    
    def classify_intent(self, query: str, confidence_threshold: float = 0.3) -> Dict:
        """
        Classify the intent of a given query
        
        Args:
            query: User search query
            confidence_threshold: Minimum confidence for classification
            
        Returns:
            Dictionary with intent, confidence, and alternatives
        """
        try:
            # Preprocess
            inputs = self.preprocess_query(query)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Predict
            self.model.eval()
            with torch.no_grad():
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                
            # Get top intents
            top_probs, top_indices = torch.topk(probabilities, k=min(3, len(self.intents)))
            
            results = []
            for prob, idx in zip(top_probs[0], top_indices[0]):
                intent = self.label_encoder.inverse_transform([idx.cpu().numpy()])[0]
                confidence = prob.item()
                results.append({
                    "intent": intent,
                    "confidence": confidence
                })
            
            # Check if primary intent meets threshold
            primary_intent = results[0]
            if primary_intent["confidence"] >= confidence_threshold:
                return {
                    "primary_intent": primary_intent["intent"],
                    "confidence": primary_intent["confidence"],
                    "alternative_intents": results[1:],
                    "query": query
                }
            else:
                return {
                    "primary_intent": "ambiguous",
                    "confidence": primary_intent["confidence"],
                    "alternative_intents": results,
                    "query": query
                }
        except Exception as e:
            print(f"Error in intent classification: {e}")
            return {
                "primary_intent": "unknown",
                "confidence": 0.0,
                "alternative_intents": [],
                "query": query,
                "error": str(e)
            }
    
    def extract_intent_parameters(self, query: str, intent: str) -> Dict:
        """
        Extract relevant parameters based on intent type
        """
        params = {
            "entities": [],
            "keywords": [],
            "filters": {}
        }
        
        query_lower = query.lower()
        
        # Rule-based parameter extraction
        if intent == "location_based":
            # Extract location using simple heuristics
            location_keywords = ["near me", "in", "at", "around", "close to"]
            for keyword in location_keywords:
                if keyword in query_lower:
                    parts = query_lower.split(keyword)
                    if len(parts) > 1:
                        location = parts[-1].strip()
                        if location:
                            params["filters"]["location"] = location
                            break
            
            # If no specific location found, set to "nearby"
            if "location" not in params["filters"] and "near me" in query_lower:
                params["filters"]["location"] = "current_location"
                    
        elif intent == "temporal":
            # Extract time references
            time_keywords = ["today", "yesterday", "tomorrow", "this week", 
                           "this month", "this year", "last week", "last month"]
            for time_ref in time_keywords:
                if time_ref in query_lower:
                    params["filters"]["time"] = time_ref
                    break
                    
        elif intent == "comparison":
            # Extract comparison entities
            comparators = ["vs", "versus", "or", "compared to", "compare"]
            for comp in comparators:
                if comp in query_lower:
                    entities = query_lower.split(comp)
                    if len(entities) > 1:
                        params["entities"] = [e.strip() for e in entities if e.strip()]
                        break
        
        elif intent == "how_to":
            # Extract task from how-to query
            if "how to" in query_lower:
                task = query_lower.split("how to")[-1].strip()
                if task:
                    params["task"] = task
        
        elif intent == "recommendation":
            # Extract category for recommendation
            recommendation_keywords = ["best", "top", "recommended", "good"]
            for keyword in recommendation_keywords:
                if keyword in query_lower:
                    parts = query_lower.split(keyword)
                    if len(parts) > 1:
                        category = parts[-1].strip()
                        if category:
                            params["category"] = category
                            break
        
        return params

def train_intent_classifier(training_data: List[Dict], model_save_path: str = "models/intent_classifier"):
    """
    Train the intent classifier on custom data
    
    Args:
        training_data: List of dicts with 'query' and 'intent'
        model_save_path: Path to save trained model
    """
    from torch.utils.data import Dataset, DataLoader
    
    classifier = IntentClassifier()
    
    # Prepare training data
    queries = [item['query'] for item in training_data]
    intents = [item['intent'] for item in training_data]
    
    # Encode labels
    intent_ids = classifier.label_encoder.transform(intents)
    intent_ids = torch.tensor(intent_ids, dtype=torch.long)
    
    # Tokenize
    encodings = classifier.tokenizer(
        queries,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )
    
    # Create dataset
    class IntentDataset(Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
            
        def __getitem__(self, idx):
            item = {key: val[idx] for key, val in self.encodings.items()}
            item['labels'] = self.labels[idx]
            return item
            
        def __len__(self):
            return len(self.labels)
    
    dataset = IntentDataset(encodings, intent_ids)
    train_loader = DataLoader(dataset, batch_size=8, shuffle=True)
    
    # Train
    classifier.model.train()
    optimizer = torch.optim.AdamW(classifier.model.parameters(), lr=2e-5)
    
    print("Starting training...")
    for epoch in range(5):
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch['input_ids'].to(classifier.device)
            attention_mask = batch['attention_mask'].to(classifier.device)
            labels = batch['labels'].to(classifier.device)
            
            outputs = classifier.model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            total_loss += loss.item()
            
            loss.backward()
            optimizer.step()
            
        avg_loss = total_loss/len(train_loader)
        print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
    
    # Save model
    os.makedirs(model_save_path, exist_ok=True)
    classifier.model.save_pretrained(model_save_path)
    classifier.tokenizer.save_pretrained(model_save_path)
    
    # Save label encoder
    with open(os.path.join(model_save_path, 'label_encoder.pkl'), 'wb') as f:
        import pickle
        pickle.dump(classifier.label_encoder, f)
    
    print(f"Model saved to {model_save_path}")
    
    return classifier