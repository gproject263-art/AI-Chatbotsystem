"""
NLP Service - nlp_service.py
Uses NLTK for Natural Language Processing: tokenization, lemmatization,
stopword removal, and intent classification from training data.
"""

import json
import os
import re
import logging
import pickle
import numpy as np
import nltk

# Ensure NLTK data is available before importing specialized modules
for pkg in ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']:
    try:
        if pkg == 'punkt':
            nltk.data.find('tokenizers/punkt')
        else:
            nltk.data.find(f'corpora/{pkg}')
    except LookupError:
        nltk.download(pkg, quiet=True)

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

lemmatizer = WordNetLemmatizer()
try:
    stop_words = set(stopwords.words('english')) - {'not', 'no', "can't", "won't", 'where', 'when', 'how', 'what'}
except Exception:
    stop_words = set()

TRAINING_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "training_data.json")

_intents_cache = None
_bow_data_cache = None

def load_intents():
    global _intents_cache
    if _intents_cache is None:
        with open(TRAINING_DATA_PATH, 'r') as f:
            _intents_cache = json.load(f)
    return _intents_cache

def preprocess_text(text: str) -> list:
    """Tokenize, lowercase, remove punctuation, lemmatize, remove stopwords."""
    text = text.lower().strip()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    try:
        tokens = word_tokenize(text)
    except Exception:
        tokens = text.split()
    lemmatized = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]
    return lemmatized

def build_vocabulary():
    """Build vocabulary from all training patterns."""
    intents = load_intents()
    words = []
    tags = []
    docs = []

    for intent in intents['intents']:
        tag = intent['tag']
        if tag not in tags:
            tags.append(tag)
        for pattern in intent['patterns']:
            tokens = preprocess_text(pattern)
            words.extend(tokens)
            docs.append((tokens, tag))

    words = sorted(set(words))
    return words, tags, docs

def bag_of_words(tokens: list, vocabulary: list) -> np.ndarray:
    """Convert token list to bag-of-words vector."""
    bow = np.zeros(len(vocabulary), dtype=np.float32)
    for token in tokens:
        if token in vocabulary:
            bow[vocabulary.index(token)] = 1.0
    return bow

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))

def classify_intent(user_input: str) -> dict:
    """
    Classify user input intent using NLTK preprocessing + bag-of-words similarity.
    Returns dict with: tag, confidence, matched_pattern
    """
    intents = load_intents()
    vocabulary, tags, docs = build_vocabulary()

    user_tokens = preprocess_text(user_input)
    user_bow = bag_of_words(user_tokens, vocabulary)

    best_tag = "unknown"
    best_score = 0.0
    best_pattern = ""

    for intent in intents['intents']:
        tag = intent['tag']
        for pattern in intent['patterns']:
            pattern_tokens = preprocess_text(pattern)
            pattern_bow = bag_of_words(pattern_tokens, vocabulary)
            score = cosine_similarity(user_bow, pattern_bow)
            if score > best_score:
                best_score = score
                best_tag = tag
                best_pattern = pattern

    # Keyword fallback boost - check direct keyword presence
    user_lower = user_input.lower()
    keyword_boosts = {
        'order_status': ['order', 'track', 'package', 'where is', 'delivery'],
        'return_policy': ['return', 'refund', 'send back'],
        'payment': ['pay', 'payment', 'mpesa', 'card', 'transaction'],
        'shipping': ['ship', 'deliver', 'arrival', 'when will'],
        'cancel_order': ['cancel'],
        'complaint': ['unhappy', 'broken', 'wrong', 'defect', 'angry', 'bad', 'terrible'],
        'account': ['password', 'login', 'account', 'register', 'sign up'],
        'human_agent': ['human', 'agent', 'person', 'speak to', 'talk to'],
        'discount_promo': ['discount', 'promo', 'coupon', 'sale', 'offer', 'code'],
        'product_catalog_query': ['availability', 'stock', 'specs', 'price of', 'details for', 'do you have'],
    }
    for tag, keywords in keyword_boosts.items():
        if any(kw in user_lower for kw in keywords):
            if best_tag != tag:
                best_score = max(best_score, 0.45) # Increased boost
                if best_score >= 0.45:
                    best_tag = tag

    confidence = min(best_score, 1.0)

    return {
        "tag": best_tag if confidence > 0.15 else "unknown",
        "confidence": round(confidence, 3),
        "matched_pattern": best_pattern,
        "tokens": user_tokens
    }

def extract_entities(text: str) -> dict:
    """Extract simple entities: order numbers, emails, phone numbers, and product names."""
    entities = {}
    
    # Order/Email/Phone regex
    order_match = re.search(r'\bORD[-#]?\d{4,8}\b', text, re.IGNORECASE)
    if order_match:
        entities['order_id'] = order_match.group()
    
    email_match = re.search(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text)
    if email_match:
        entities['email'] = email_match.group()
    
    phone_match = re.search(r'\b(07\d{8}|254\d{9}|\+254\d{9})\b', text)
    if phone_match:
        entities['phone'] = phone_match.group()
        
    # Product Name Extraction (Experimental Entity Extraction)
    # Looking for quoted text or capitalized sequences after "for", "of", "about", "have"
    product_patterns = [
        r"(?:for|of|about|have|price of|specs for)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)",
        r"['\"]([^'\"]+)['\"]" # Things in quotes
    ]
    for pattern in product_patterns:
        match = re.search(pattern, text)
        if match:
            entities['product_name'] = match.group(1)
            break
            
    # Fallback: if "drone" or "watch" or "backpack" or "lamp" is present
    keywords = ["drone", "watch", "backpack", "lamp"]
    if 'product_name' not in entities:
        for kw in keywords:
            if kw in text.lower():
                entities['product_name'] = kw
                break
                
    return entities

logging.info("NLP Service initialized with NLTK backend.")
