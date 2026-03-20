# Models Directory

This directory contains trained models for the Intent-Based Semantic Search Engine.

## Structure

- `intent_classifier/` - Trained BERT-based intent classification model
- `search_index.faiss` - FAISS index for semantic search
- `search_index.pkl` - Document metadata and embeddings

## Notes

- Large model files (`.safetensors`, `.bin`, `.pt`) are ignored by git
- Configuration files (`.json`, `.txt`) are tracked
- To retrain models, run: `python train_intent_improved.py`