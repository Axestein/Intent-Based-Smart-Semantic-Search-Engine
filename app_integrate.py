# app_integrate.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__, 
            template_folder='templates',
            static_folder='static')
CORS(app)

# Try to import the real components
try:
    from src.intent_classifier import IntentClassifier
    from src.search_engine import SemanticSearchEngine, IntentSemanticSearchEngine
    FULL_VERSION = True
    logger.info("✓ Full version components loaded successfully")
except Exception as e:
    logger.warning(f"Full version not available: {e}")
    FULL_VERSION = False

# Initialize based on what's available
if FULL_VERSION:
    try:
        # Try to load trained model
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                  'models', 'intent_classifier')
        if os.path.exists(model_path):
            search_engine = IntentSemanticSearchEngine(intent_model_path=model_path)
            logger.info(f"✓ Loaded trained model from {model_path}")
        else:
            search_engine = IntentSemanticSearchEngine()
            logger.info("✓ Using untrained model")
        
        # Load documents
        documents_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 
                                      'data', 'sample_documents.json')
        if os.path.exists(documents_path):
            with open(documents_path, 'r', encoding='utf-8') as f:
                documents = json.load(f)
            search_engine.add_documents(documents)
            logger.info(f"✓ Loaded {len(documents)} documents")
        else:
            logger.warning("No documents found")
            
    except Exception as e:
        logger.error(f"Error initializing full version: {e}")
        FULL_VERSION = False

# Fallback to simple version if full version failed
if not FULL_VERSION:
    logger.info("Using simple fallback version")
    
    # Simple in-memory documents
    documents = [
        {
            "text": "The Eiffel Tower is located in Paris, France. It was built in 1889 and stands 330 meters tall.",
            "metadata": {"title": "Eiffel Tower Facts", "category": "landmarks", "location": "Paris"}
        },
        {
            "text": "How to make pasta: Boil water, add salt, cook pasta for 10-12 minutes, drain and serve with sauce.",
            "metadata": {"title": "Pasta Recipe", "category": "cooking", "type": "how_to"}
        },
        {
            "text": "iPhone vs Samsung comparison: iPhone has better camera, Samsung has better display.",
            "metadata": {"title": "Phone Comparison", "category": "technology", "type": "comparison"}
        },
        {
            "text": "Best restaurants in New York: Katz's Delicatessen, Levain Bakery, Peter Luger.",
            "metadata": {"title": "NYC Restaurants", "category": "food", "location": "New York", "type": "recommendation"}
        },
        {
            "text": "Climate change refers to long-term shifts in temperatures and weather patterns.",
            "metadata": {"title": "Climate Change", "category": "environment", "type": "definition"}
        }
    ]

@app.route('/')
def index():
    """Render search interface"""
    try:
        return render_template('index.html')
    except Exception as e:
        return f"Template error: {e}. Make sure templates/index.html exists."

@app.route('/api/search', methods=['POST'])
def search():
    """Search endpoint"""
    try:
        data = request.json
        query = data.get('query', '')
        top_k = data.get('top_k', 10)
        use_intent = data.get('use_intent', True)
        use_hybrid = data.get('use_hybrid', False)
        
        logger.info(f"Search request: '{query}' (intent={use_intent}, hybrid={use_hybrid})")
        
        if FULL_VERSION:
            # Use full search engine
            results = search_engine.search(
                query=query,
                top_k=top_k,
                use_intent=use_intent,
                use_hybrid=use_hybrid
            )
        else:
            # Use simple fallback
            results = simple_search(query)
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        return jsonify({"error": str(e)}), 500

def simple_search(query):
    """Simple fallback search"""
    query_lower = query.lower()
    results_list = []
    
    for i, doc in enumerate(documents):
        # Calculate score based on word overlap
        query_words = set(query_lower.split())
        doc_words = set(doc['text'].lower().split())
        common_words = query_words.intersection(doc_words)
        
        if common_words:
            score = len(common_words) / max(len(query_words), 1)
        else:
            score = 0.1
        
        # Simple intent simulation
        intent_info = None
        if 'how to' in query_lower:
            intent = 'how_to'
        elif 'vs' in query_lower or 'versus' in query_lower:
            intent = 'comparison'
        elif 'best' in query_lower or 'top' in query_lower:
            intent = 'recommendation'
        elif 'what is' in query_lower or 'define' in query_lower:
            intent = 'definition'
        elif 'near me' in query_lower or 'in' in query_lower:
            intent = 'location_based'
        else:
            intent = 'factual_query'
        
        results_list.append({
            "rank": i + 1,
            "score": score,
            "text": doc['text'],
            "metadata": doc['metadata']
        })
    
    # Sort by score
    results_list.sort(key=lambda x: x['score'], reverse=True)
    
    # Update ranks
    for i, r in enumerate(results_list):
        r['rank'] = i + 1
    
    return {
        "query": query,
        "intent": {
            "primary": intent,
            "confidence": 0.7
        } if use_intent else None,
        "results": results_list[:10],
        "metadata": {
            "result_count": len(results_list),
            "search_type": "simple",
            "full_version": False
        }
    }

@app.route('/api/suggest', methods=['GET'])
def suggest():
    """Get search suggestions"""
    try:
        query = request.args.get('q', '').lower()
        limit = int(request.args.get('limit', 5))
        
        if not query or len(query) < 2:
            return jsonify({"suggestions": []})
        
        if FULL_VERSION:
            suggestions = search_engine.get_search_suggestions(query, limit)
        else:
            # Simple suggestions
            suggestions = set()
            for doc in documents:
                words = doc['text'].lower().split()
                for word in words:
                    if word.startswith(query) and len(word) > 2:
                        suggestions.add(word)
                    if len(suggestions) >= limit:
                        break
        
        return jsonify({"suggestions": list(suggestions)[:limit]})
        
    except Exception as e:
        logger.error(f"Suggestion error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    status = {
        "status": "healthy",
        "full_version": FULL_VERSION
    }
    
    if FULL_VERSION:
        try:
            status["documents_indexed"] = len(search_engine.search_engine.documents)
            status["intent_classes"] = search_engine.intent_classifier.intents
        except:
            pass
    else:
        status["documents"] = len(documents)
    
    return jsonify(status)

@app.route('/api/intent', methods=['POST'])
def classify_intent_only():
    """Classify intent without search"""
    try:
        data = request.json
        query = data.get('query', '')
        
        if FULL_VERSION:
            intent_info = search_engine.intent_classifier.classify_intent(query)
            params = search_engine.intent_classifier.extract_intent_parameters(
                query, intent_info['primary_intent']
            )
            return jsonify({
                "query": query,
                "intent": intent_info,
                "parameters": params,
                "full_version": True
            })
        else:
            # Simple rule-based intent
            query_lower = query.lower()
            if 'how to' in query_lower:
                intent = 'how_to'
                confidence = 0.8
            elif 'vs' in query_lower or 'versus' in query_lower:
                intent = 'comparison'
                confidence = 0.75
            elif 'best' in query_lower or 'top' in query_lower:
                intent = 'recommendation'
                confidence = 0.7
            elif 'what is' in query_lower or 'define' in query_lower:
                intent = 'definition'
                confidence = 0.8
            elif 'near me' in query_lower or 'in' in query_lower:
                intent = 'location_based'
                confidence = 0.7
            else:
                intent = 'factual_query'
                confidence = 0.6
            
            return jsonify({
                "query": query,
                "intent": {
                    "primary_intent": intent,
                    "confidence": confidence
                },
                "full_version": False
            })
        
    except Exception as e:
        logger.error(f"Intent classification error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("INTENT-BASED SEMANTIC SEARCH ENGINE")
    print("="*60)
    print(f"\nVersion: {'FULL' if FULL_VERSION else 'SIMPLE (fallback)'}")
    print("\nServer starting...")
    print("  → http://127.0.0.1:5000")
    print("  → http://localhost:5000")
    print("\nEndpoints:")
    print("  → GET  /              - Web interface")
    print("  → GET  /api/health    - Health check")
    print("  → POST /api/search    - Search")
    print("  → GET  /api/suggest   - Suggestions")
    print("  → POST /api/intent    - Intent classification")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)