# Intent-Based Semantic Search Engine

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/flask-3.0-green.svg)](https://flask.palletsprojects.com/)
[![Transformers](https://img.shields.io/badge/transformers-4.44-yellow.svg)](https://huggingface.co/docs/transformers/index)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](https://opensource.org/licenses/MIT)

A powerful semantic search engine that understands user intent and delivers context-aware results using state-of-the-art NLP models.

![Search Demo](screenshots/search_demo.png) <!-- You'll add this later -->

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Installation](#installation)
- [Usage](#usage)
- [Screenshots](#screenshots)
- [API Documentation](#api-documentation)
- [Model Training](#model-training)
- [Project Structure](#project-structure)
- [Contributing](#contributing)
- [License](#license)

## 🎯 Overview

This project implements an intelligent search engine that goes beyond traditional keyword matching. It understands the **intent** behind user queries and performs **semantic search** to find meaningfully relevant results.

### The Problem it Solves
Traditional search engines rely on keyword matching, which fails when:
- Users use different words to describe the same concept
- Queries are ambiguous ("Apple" - fruit or company?)
- Users need recommendations vs factual answers vs how-to guides

### Our Solution
1. **Intent Classification** - Identifies what the user really wants
2. **Semantic Search** - Finds meaning, not just keywords
3. **Intent-Based Reranking** - Boosts results based on query intent

## ✨ Features

### Core Capabilities
- **Intent Detection** - 10+ intent categories with confidence scoring
- **Semantic Search** - Using sentence transformers for meaning-based matching
- **Hybrid Search** - Combines semantic + keyword search for best results
- **Intent-Based Reranking** - Dynamically boosts results based on query intent
- **Real-time Suggestions** - Auto-complete as you type
- **Search Explanations** - Understand why results were returned

### Intent Categories
| Intent | Description | Example |
|--------|-------------|---------|
| `factual_query` | Seeking facts/information | "What is the capital of France?" |
| `how_to` | Instructional queries | "How to make pasta" |
| `comparison` | Comparing items | "iPhone vs Samsung" |
| `recommendation` | Seeking suggestions | "Best restaurants in NYC" |
| `definition` | Defining terms | "What does API mean?" |
| `location_based` | Location-specific | "Coffee shops near me" |
| `temporal` | Time-based queries | "News from yesterday" |
| `sentiment` | Opinion seeking | "Reviews of Inception" |
| `transactional` | Purchase intent | "Buy iPhone online" |
| `navigational` | Site navigation | "Facebook login" |

## 🏗 Architecture

![Arch Diag](image.png)

## 🛠 Tech Stack

### Core Technologies
| Component | Technology | Purpose |
|-----------|------------|---------|
| **Intent Classification** | `BERT-base-uncased` (Hugging Face Transformers) | Understand query intent |
| **Semantic Search** | `all-MiniLM-L6-v2` (Sentence Transformers) | Generate meaning embeddings |
| **Vector Search** | `FAISS` (Facebook AI Similarity Search) | Fast similarity matching |
| **Web Framework** | `Flask` + `Flask-CORS` | REST API and web interface |
| **Frontend** | HTML5, CSS3, JavaScript, Bootstrap | User interface |
| **ML Framework** | `PyTorch` | Deep learning backend |
| **Data Processing** | `Pandas`, `NumPy`, `scikit-learn` | Data handling |

### Key Libraries & Versions
```txt
transformers==4.44.0      # BERT model for intent
torch==2.5.1              # Deep learning framework
sentence-transformers==3.0.1  # Semantic embeddings
faiss-cpu==1.8.0          # Vector similarity search
flask==3.0.3              # Web server
scikit-learn==1.3.2       # Label encoding & utilities

📦 Installation
Prerequisites
Python 3.9 or higher

pip package manager

Git

4GB+ RAM (8GB recommended)

Step-by-Step Setup
Clone the repository

bash
git clone https://github.com/yourusername/intent-semantic-search.git
cd intent-semantic-search
Create virtual environment

bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
Install dependencies

bash
pip install --upgrade pip
pip install -r requirements.txt
python -m spacy download en_core_web_sm
Train the intent classifier (optional - pre-trained model included)

bash
python train_intent_improved.py
Run the application

bash
# Option 1: Full version with all features
python app_integrate.py

# Option 2: Minimal version for testing
python app_minimal.py

# Option 3: Using the start script
python start.py
Open your browser

text
http://localhost:5000
🚀 Usage
Web Interface
Type your query in the search box

Toggle "Use Intent" to enable/disable intent-based ranking

Toggle "Hybrid Search" to combine semantic + keyword search

View results with intent badges and confidence scores

Example Queries to Try
text
🔍 "How to make pasta"           → Shows how_to intent, cooking results
🔍 "iPhone vs Samsung"            → Shows comparison intent, tech results
🔍 "Best restaurants in New York" → Shows recommendation + location
🔍 "Eiffel Tower location"        → Shows factual/location intent
🔍 "What is climate change?"      → Shows definition intent
API Usage
Search Endpoint
bash
curl -X POST http://localhost:5000/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how to make pasta", "use_intent": true}'
Intent Classification Only
bash
curl -X POST http://localhost:5000/api/intent \
  -H "Content-Type: application/json" \
  -d '{"query": "best pizza near me"}'
Health Check
bash
curl http://localhost:5000/api/health
📸 Screenshots
<!-- Add your screenshots here -->
Search Interface
https://screenshots/search_interface.png
Main search interface with intent toggle

Intent Classification
https://screenshots/intent_detection.png
Intent detected with confidence score

Search Results
https://screenshots/search_results.png
Semantic search results with metadata

Comparison Query
https://screenshots/comparison.png
Comparison intent with boosted results

📚 API Documentation
Endpoints
Method	Endpoint	Description	Parameters
GET	/	Web interface	-
POST	/api/search	Perform search	query, top_k, use_intent, use_hybrid
GET	/api/suggest	Get suggestions	q (query), limit
POST	/api/intent	Classify intent only	query
GET	/api/health	Health check	-
Response Format
json
{
  "query": "how to make pasta",
  "intent": {
    "primary": "how_to",
    "confidence": 0.82,
    "parameters": {"task": "make pasta"}
  },
  "results": [
    {
      "rank": 1,
      "score": 0.89,
      "text": "How to make pasta: Boil water...",
      "metadata": {
        "title": "Pasta Recipe",
        "category": "cooking",
        "type": "how_to"
      }
    }
  ],
  "metadata": {
    "result_count": 5,
    "search_type": "semantic"
  }
}
🧠 Model Training
Intent Classifier
The intent classifier is fine-tuned from bert-base-uncased on ~80 examples across 10 intent categories.

python
# Training command
python train_intent_improved.py
Training Data Structure
json
[
  {"query": "How to make pasta", "intent": "how_to"},
  {"query": "iPhone vs Samsung", "intent": "comparison"},
  {"query": "What is AI?", "intent": "definition"}
]
Model Performance
After 10 epochs of training:

Training loss: ~1.5

Intent detection accuracy: ~85% on test queries

Confidence scores >0.7 for clear intents

📁 Project Structure
text
intent-semantic-search/
├── api/
│   └── app.py                 # Flask application
├── src/
│   ├── intent_classifier.py    # Intent classification module
│   ├── search_engine.py        # Main orchestrator
│   └── semantic_search.py      # FAISS search engine
├── templates/
│   └── index.html              # Web interface
├── data/
│   └── sample_documents.json    # 10 sample documents
├── models/
│   ├── intent_classifier/       # Trained model configs
│   └── README.md
├── scripts/
│   └── train_intent_model.py
├── tests/
│   └── test_search_engine.py
├── .gitignore
├── .gitattributes
├── requirements.txt
├── app_integrate.py            # Integrated version
├── app_minimal.py              # Minimal version
├── train_intent_improved.py    # Training script
├── start.py                     # Launcher
└── README.md

🤝 Contributing
Contributions are welcome! Please feel free to submit a Pull Request.

Fork the repository

Create your feature branch (git checkout -b feature/AmazingFeature)

Commit your changes (git commit -m 'Add some AmazingFeature')

Push to the branch (git push origin feature/AmazingFeature)

Open a Pull Request

📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments

Hugging Face for Transformers library

Sentence-Transformers team

Facebook AI for FAISS

Flask community

📧 Contact
Your Name - @Axestein - adityandmb@gmail.com

Project Link: https://github.com/Axestein/intent-semantic-search

first activate venv 
python train_intent_improved.py (already model is their so no need to train again also file name is train_intent.py)
python app_integrate.py
