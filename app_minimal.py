# app_minimal.py
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, request, jsonify, render_template, send_from_directory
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

# Simple in-memory search for testing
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
        query = data.get('query', '').lower()
        use_intent = data.get('use_intent', True)
        use_hybrid = data.get('use_hybrid', False)
        
        logger.info(f"Search request: '{query}' (intent={use_intent}, hybrid={use_hybrid})")
        
        # Simple search implementation
        results = []
        for i, doc in enumerate(documents):
            # Calculate a simple score based on word overlap
            query_words = set(query.split())
            doc_words = set(doc['text'].lower().split())
            common_words = query_words.intersection(doc_words)
            
            if common_words:
                score = len(common_words) / max(len(query_words), 1)
            else:
                score = 0.1  # Low score for non-matching
            
            results.append({
                "rank": len(results) + 1,
                "score": score,
                "text": doc['text'],
                "metadata": doc['metadata']
            })
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        # Add rank
        for i, r in enumerate(results):
            r['rank'] = i + 1
        
        # Simple intent simulation
        intent_info = None
        if use_intent:
            if 'how to' in query:
                intent = 'how_to'
                confidence = 0.8
            elif 'vs' in query or 'versus' in query or 'compare' in query:
                intent = 'comparison'
                confidence = 0.75
            elif 'best' in query or 'top' in query:
                intent = 'recommendation'
                confidence = 0.7
            elif 'what is' in query or 'define' in query or 'meaning' in query:
                intent = 'definition'
                confidence = 0.8
            elif 'near me' in query or 'in' in query:
                intent = 'location_based'
                confidence = 0.7
            else:
                intent = 'factual_query'
                confidence = 0.6
            
            intent_info = {
                "primary": intent,
                "confidence": confidence,
                "parameters": {}
            }
        
        return jsonify({
            "query": query,
            "intent": intent_info,
            "results": results[:10],  # Limit to top 10
            "metadata": {
                "result_count": len(results),
                "search_type": "simple"
            }
        })
        
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/suggest', methods=['GET'])
def suggest():
    """Get search suggestions"""
    try:
        query = request.args.get('q', '').lower()
        limit = int(request.args.get('limit', 5))
        
        if not query or len(query) < 2:
            return jsonify({"suggestions": []})
        
        # Generate suggestions from documents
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
    return jsonify({
        "status": "healthy",
        "documents": len(documents)
    })

@app.route('/api/intent', methods=['POST'])
def classify_intent_only():
    """Classify intent without search"""
    try:
        data = request.json
        query = data.get('query', '').lower()
        
        # Simple rule-based intent classification
        if 'how to' in query:
            intent = 'how_to'
            confidence = 0.8
        elif 'vs' in query or 'versus' in query or 'compare' in query:
            intent = 'comparison'
            confidence = 0.75
        elif 'best' in query or 'top' in query:
            intent = 'recommendation'
            confidence = 0.7
        elif 'what is' in query or 'define' in query or 'meaning' in query:
            intent = 'definition'
            confidence = 0.8
        elif 'near me' in query or 'in' in query:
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
            }
        })
        
    except Exception as e:
        logger.error(f"Intent classification error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    print("\n" + "="*60)
    print("INTENT-BASED SEMANTIC SEARCH ENGINE")
    print("="*60)
    print("\nServer starting...")
    print("  → http://127.0.0.1:5000")
    print("  → http://localhost:5000")
    print("\nEndpoints available:")
    print("  → GET  /              - Web interface")
    print("  → GET  /api/health    - Health check")
    print("  → POST /api/search    - Search")
    print("  → GET  /api/suggest   - Suggestions")
    print("  → POST /api/intent    - Intent classification only")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5000)