# train_intent_improved.py
from src.intent_classifier import IntentClassifier
import torch
from torch.utils.data import Dataset, DataLoader
import os
import numpy as np

print("Training intent classifier with enhanced data...")

# Expanded training data with more examples
training_data = [
    # Factual queries (15 examples)
    {"query": "What is the capital of France?", "intent": "factual_query"},
    {"query": "Who invented the telephone?", "intent": "factual_query"},
    {"query": "How tall is Mount Everest?", "intent": "factual_query"},
    {"query": "What is the population of Tokyo?", "intent": "factual_query"},
    {"query": "When was the first iPhone released?", "intent": "factual_query"},
    {"query": "Where is the Eiffel Tower located?", "intent": "factual_query"},
    {"query": "Tell me about the Great Wall of China", "intent": "factual_query"},
    {"query": "What year did World War 2 end?", "intent": "factual_query"},
    {"query": "Who wrote Romeo and Juliet?", "intent": "factual_query"},
    {"query": "What is the speed of light?", "intent": "factual_query"},
    {"query": "How many planets are in the solar system?", "intent": "factual_query"},
    {"query": "What is the largest ocean?", "intent": "factual_query"},
    {"query": "Who is the president of the USA?", "intent": "factual_query"},
    {"query": "What is the square root of 144?", "intent": "factual_query"},
    {"query": "When was the internet invented?", "intent": "factual_query"},
    
    # How-to queries (15 examples)
    {"query": "How to make pasta", "intent": "how_to"},
    {"query": "How to learn programming", "intent": "how_to"},
    {"query": "Steps to change a tire", "intent": "how_to"},
    {"query": "How to make coffee", "intent": "how_to"},
    {"query": "Guide to meditation", "intent": "how_to"},
    {"query": "How to learn Python", "intent": "how_to"},
    {"query": "How to bake a cake", "intent": "how_to"},
    {"query": "Instructions for assembling furniture", "intent": "how_to"},
    {"query": "How to lose weight", "intent": "how_to"},
    {"query": "How to tie a tie", "intent": "how_to"},
    {"query": "How to swim", "intent": "how_to"},
    {"query": "How to write a resume", "intent": "how_to"},
    {"query": "How to start a blog", "intent": "how_to"},
    {"query": "How to meditate", "intent": "how_to"},
    {"query": "How to boil eggs", "intent": "how_to"},
    
    # Comparison queries (12 examples)
    {"query": "iPhone vs Samsung", "intent": "comparison"},
    {"query": "Compare Python and Java", "intent": "comparison"},
    {"query": "Windows vs Mac", "intent": "comparison"},
    {"query": "Tesla vs Toyota", "intent": "comparison"},
    {"query": "Android vs iOS", "intent": "comparison"},
    {"query": "Coke vs Pepsi", "intent": "comparison"},
    {"query": "Netflix vs Hulu", "intent": "comparison"},
    {"query": "Compare DSLR and mirrorless cameras", "intent": "comparison"},
    {"query": "Electric cars vs gas cars", "intent": "comparison"},
    {"query": "Online shopping vs in-store shopping", "intent": "comparison"},
    {"query": "Android vs iPhone", "intent": "comparison"},
    {"query": "Compare AMD and Intel", "intent": "comparison"},
    
    # Recommendation queries (12 examples)
    {"query": "Best restaurants in New York", "intent": "recommendation"},
    {"query": "Top movies 2024", "intent": "recommendation"},
    {"query": "Good books to read", "intent": "recommendation"},
    {"query": "Best coffee shops", "intent": "recommendation"},
    {"query": "Recommended laptops for students", "intent": "recommendation"},
    {"query": "What are the best smartphones?", "intent": "recommendation"},
    {"query": "Top 10 vacation spots", "intent": "recommendation"},
    {"query": "Best TV shows to watch", "intent": "recommendation"},
    {"query": "Which headphones should I buy?", "intent": "recommendation"},
    {"query": "Best pizza places", "intent": "recommendation"},
    {"query": "Top rated movies", "intent": "recommendation"},
    {"query": "Recommended programming books", "intent": "recommendation"},
    
    # Definition queries (10 examples)
    {"query": "What does API mean?", "intent": "definition"},
    {"query": "Define machine learning", "intent": "definition"},
    {"query": "What is climate change?", "intent": "definition"},
    {"query": "Explain quantum physics", "intent": "definition"},
    {"query": "Meaning of life", "intent": "definition"},
    {"query": "What is artificial intelligence?", "intent": "definition"},
    {"query": "Define democracy", "intent": "definition"},
    {"query": "What is blockchain?", "intent": "definition"},
    {"query": "Explain photosynthesis", "intent": "definition"},
    {"query": "What is economics?", "intent": "definition"},
    
    # Location-based queries (10 examples)
    {"query": "Coffee shops near me", "intent": "location_based"},
    {"query": "Restaurants in Paris", "intent": "location_based"},
    {"query": "Hotels around Times Square", "intent": "location_based"},
    {"query": "Gas stations nearby", "intent": "location_based"},
    {"query": "Museums in London", "intent": "location_based"},
    {"query": "Pizza places close to me", "intent": "location_based"},
    {"query": "Hospitals near my location", "intent": "location_based"},
    {"query": "Banks in downtown", "intent": "location_based"},
    {"query": "Supermarkets near me", "intent": "location_based"},
    {"query": "Parks in Chicago", "intent": "location_based"},
]

print(f"Training with {len(training_data)} examples...")

# Initialize classifier
classifier = IntentClassifier()

# Prepare data
queries = [item['query'] for item in training_data]
intents = [item['intent'] for item in training_data]

# Encode labels
intent_ids = classifier.label_encoder.transform(intents)
# Convert to Long tensor (int64) explicitly
intent_ids = torch.tensor(intent_ids, dtype=torch.long)

# Tokenize
encodings = classifier.tokenizer(
    queries,
    truncation=True,
    padding=True,
    max_length=128,
    return_tensors="pt"
)

# Create dataset class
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

# Create dataset and dataloader
dataset = IntentDataset(encodings, intent_ids)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)

# Move model to device
classifier.model.to(classifier.device)
classifier.model.train()

# Setup optimizer with weight decay
optimizer = torch.optim.AdamW(
    classifier.model.parameters(), 
    lr=2e-5,
    weight_decay=0.01
)

# Training loop with more epochs
print("Starting training...")
num_epochs = 10

for epoch in range(num_epochs):
    total_loss = 0
    for batch_idx, batch in enumerate(train_loader):
        optimizer.zero_grad()
        
        # Move batch to device
        input_ids = batch['input_ids'].to(classifier.device)
        attention_mask = batch['attention_mask'].to(classifier.device)
        labels = batch['labels'].to(classifier.device)
        
        # Forward pass
        outputs = classifier.model(
            input_ids=input_ids, 
            attention_mask=attention_mask, 
            labels=labels
        )
        
        loss = outputs.loss
        total_loss += loss.item()
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(classifier.model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        if batch_idx % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
    
    avg_loss = total_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{num_epochs} completed, Average Loss: {avg_loss:.4f}")

# Save model
os.makedirs('models/intent_classifier', exist_ok=True)
classifier.model.save_pretrained('models/intent_classifier')
classifier.tokenizer.save_pretrained('models/intent_classifier')
print("Model saved to models/intent_classifier")

# Test the trained model
print("\n" + "="*50)
print("Testing trained model:")
print("="*50)

test_queries = [
    "How to cook pasta",
    "What is the capital of Italy?",
    "iPhone vs Android",
    "Best pizza in Chicago",
    "Eiffel Tower location",
    "Define democracy",
    "Restaurants near me"
]

classifier.model.eval()
with torch.no_grad():
    for query in test_queries:
        result = classifier.classify_intent(query)
        print(f"\nQuery: '{query}'")
        print(f"Intent: {result['primary_intent']} (confidence: {result['confidence']:.2f})")
        if result['primary_intent'] == 'ambiguous' and len(result.get('alternative_intents', [])) > 0:
            alts = [f"{alt['intent']}({alt['confidence']:.2f})" for alt in result['alternative_intents']]
            print(f"Alternatives: {alts}")

print("\nTraining complete!")