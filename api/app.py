from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.search_engine import IntentSemanticSearchEngine
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, 
            template_folder='../templates',
            static_folder='../static')
CORS(app)

# Initialize search engine with trained model
# Get the absolute path to the project root
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
model_path = os.path.join(project_root, 'models', 'intent_classifier')

# Check if model exists
if os.path.exists(model_path):
    logger.info(f"Loading trained intent model from {model_path}")
    search_engine = IntentSemanticSearchEngine(intent_model_path=model_path)
else:
    logger.warning("Trained model not found. Using untrained model.")
    search_engine = IntentSemanticSearchEngine()

# Load sample documents
def load_sample_data():
    """Load sample documents into search engine"""
    try:
        # Try multiple possible locations for the JSON file
        possible_paths = [
            os.path.join(project_root, 'data', 'sample_documents.json'),
            os.path.join(project_root, 'sample_documents.json'),
            'data/sample_documents.json',
            '../data/sample_documents.json'
        ]
        
        json_path = None
        for path in possible_paths:
            if os.path.exists(path):
                json_path = path
                break
        
        if json_path:
            logger.info(f"Loading documents from: {json_path}")
            with open(json_path, 'r', encoding='utf-8') as f:
                documents = json.load(f)
            
            logger.info(f"Found {len(documents)} documents")
            search_engine.add_documents(
                documents, 
                index_path=os.path.join(project_root, 'models', 'search_index')
            )
            logger.info(f"Loaded {len(documents)} sample documents")
        else:
            # Fallback documents if JSON not found
            logger.warning("Sample documents JSON not found. Using fallback documents.")
            documents = [
                {
                    "text": "The Eiffel Tower is located in Paris, France. It was built in 1889 and stands 330 meters tall. It's one of the most famous landmarks in the world.",
                    "metadata": {"title": "Eiffel Tower Facts", "category": "landmarks", "location": "Paris, France"}
                },
                {
                    "text": "How to make authentic Italian pasta: 1. Bring a large pot of water to boil. 2. Add salt generously. 3. Add pasta and cook for 10-12 minutes. 4. Save some pasta water. 5. Toss with sauce.",
                    "metadata": {"title": "Pasta Cooking Guide", "category": "recipes", "type": "how_to"}
                },
                {
                    "text": "iPhone 15 Pro vs Samsung S24 Ultra comparison: Both are flagship phones. iPhone has better video recording and ecosystem. Samsung has better zoom and display customization.",
                    "metadata": {"title": "iPhone vs Samsung", "category": "technology", "type": "comparison"}
                },
                {
                    "text": "Best restaurants in New York City: 1. Eleven Madison Park, 2. Katz's Delicatessen, 3. Levain Bakery, 4. Peter Luger, 5. Momofuku Ko.",
                    "metadata": {"title": "NYC Restaurant Guide", "category": "food", "location": "New York City", "type": "recommendation"}
                }
            ]
            search_engine.add_documents(documents)
            logger.info(f"Loaded {len(documents)} fallback documents")
            
    except Exception as e:
        logger.error(f"Error loading documents: {str(e)}")
        # Create minimal documents
        documents = [
            {"text": "Sample document about searches.", "metadata": {"title": "Sample 1"}},
            {"text": "Another sample document.", "metadata": {"title": "Sample 2"}}
        ]
        search_engine.add_documents(documents)

# Load data on startup
load_sample_data()

@app.route('/')
def index():
    """Render search interface"""
    return render_template('index.html')

@app.route('/api/search', methods=['POST'])
def search():
    """Search endpoint"""
    try:
        data = request.json
        query = data.get('query', '')
        top_k = data.get('top_k', 10)
        use_intent = data.get('use_intent', True)
        use_hybrid = data.get('use_hybrid', False)
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        logger.info(f"Search request: '{query}' (intent={use_intent}, hybrid={use_hybrid})")
        
        # Perform search
        results = search_engine.search(
            query=query,
            top_k=top_k,
            use_intent=use_intent,
            use_hybrid=use_hybrid
        )
        
        # Log intent classification if available
        if results.get('intent'):
            logger.info(f"Intent: {results['intent']['primary']} (confidence: {results['intent']['confidence']:.2f})")
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/suggest', methods=['GET'])
def suggest():
    """Get search suggestions"""
    try:
        query = request.args.get('q', '')
        limit = int(request.args.get('limit', 5))
        
        if not query or len(query) < 2:
            return jsonify({"suggestions": []})
        
        suggestions = search_engine.get_search_suggestions(query, limit)
        return jsonify({"suggestions": suggestions})
        
    except Exception as e:
        logger.error(f"Suggestion error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/explain/<int:result_index>', methods=['POST'])
def explain(result_index):
    """Explain search result"""
    try:
        data = request.json
        query = data.get('query', '')
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        explanation = search_engine.explain_search(query, result_index)
        return jsonify(explanation)
        
    except Exception as e:
        logger.error(f"Explanation error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/intent', methods=['POST'])
def classify_intent_only():
    """Classify intent without search"""
    try:
        data = request.json
        query = data.get('query', '')
        
        if not query:
            return jsonify({"error": "Query is required"}), 400
        
        intent_info = search_engine.intent_classifier.classify_intent(query)
        params = search_engine.intent_classifier.extract_intent_parameters(
            query, intent_info['primary_intent']
        )
        
        return jsonify({
            "query": query,
            "intent": intent_info,
            "parameters": params
        })
        
    except Exception as e:
        logger.error(f"Intent classification error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/documents', methods=['POST'])
def add_documents():
    """Add documents to index"""
    try:
        data = request.json
        documents = data.get('documents', [])
        
        if not documents:
            return jsonify({"error": "Documents are required"}), 400
        
        search_engine.add_documents(documents)
        
        return jsonify({
            "message": f"Added {len(documents)} documents",
            "total_documents": len(search_engine.search_engine.documents)
        })
        
    except Exception as e:
        logger.error(f"Add documents error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "documents_indexed": len(search_engine.search_engine.documents),
        "intent_classes": search_engine.intent_classifier.intents,
        "model_loaded": os.path.exists(os.path.join(project_root, 'models', 'intent_classifier'))
    })
    
if __name__ == '__main__':
    print("="*50)
    print("Starting Intent-Based Semantic Search Engine")
    print("="*50)
    print("Server will be available at:")
    print("  → http://127.0.0.1:5000")
    print("  → http://localhost:5000")
    print("="*50)
    print("Press Ctrl+C to stop the server")
    print("="*50)
    
    # Disable debug mode to prevent auto-restart
    app.run(debug=False, host='0.0.0.0', port=5000)