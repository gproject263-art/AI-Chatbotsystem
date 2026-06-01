"""
Response Engine - response_engine.py
Generates responses based on NLP intent classification.
Supports context-aware multi-turn conversations via conversation history.
"""

import json
import os
import random
import logging
from datetime import datetime
from backend.services.nlp_service import classify_intent, extract_entities, load_intents

TRAINING_DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "training_data.json")

UNKNOWN_RESPONSES = [
    "I'm not quite sure I understood that. Could you rephrase? I can help with orders, returns, payments, shipping, and account issues.",
    "I didn't catch that. Could you be more specific? I'm here to help with your shopping experience.",
    "I'm still learning! Could you try asking differently? Common topics: order tracking, returns, payments, or shipping.",
]

CONFIDENCE_THRESHOLD = 0.15

def get_response(user_input: str, conversation_history: list = None) -> dict:
    """
    Main response generation function.
    Returns: {response, intent, confidence, entities, response_time_ms}
    """
    start = datetime.now()

    if not user_input or not user_input.strip():
        return {
            "response": "Please type a message so I can help you!",
            "intent": "empty",
            "confidence": 0.0,
            "entities": {},
            "response_time_ms": 0
        }

    # NLP classification via NLTK
    classification = classify_intent(user_input)
    entities = extract_entities(user_input)

    intent_tag = classification["tag"]
    confidence = classification["confidence"]

    # 1. External Service Integration - Dynamic Data Fetching
    if intent_tag == "product_catalog_query" and confidence >= CONFIDENCE_THRESHOLD:
        from backend.services.external_services import hub
        product_name = entities.get('product_name')
        
        if product_name:
            result = hub.get_product_details(product_name)
            if result["success"]:
                data = result["data"]
                stock_status = "In Stock" if data['stock'] > 0 else "Out of Stock"
                response = (
                    f"I've checked our live catalog for **{data['name']}**:\n\n"
                    f"💰 **Price:** {data['price']}\n"
                    f"📦 **Availability:** {stock_status} ({data['stock']} units left)\n"
                    f"📝 **Specs:** {data['specs']}\n\n"
                    f"Would you like me to add this to your cart?"
                )
                if data['stock'] == 0:
                    response = (
                        f"I found **{data['name']}** in our system, but it's currently **Out of Stock**. "
                        f"The last price was {data['price']}. Would you like to be notified when it's back?"
                    )
            else:
                response = f"I searched our catalog for '{product_name}' but couldn't find an exact match. Could you check the spelling or provide a more specific name?"
        else:
            response = "I can definitely check our product catalog for you! Which product are you interested in? (e.g. 'Quantum Drone' or 'Nebula Watch')"
        
        elapsed = (datetime.now() - start).total_seconds() * 1000
        return {
            "response": response,
            "intent": intent_tag,
            "confidence": confidence,
            "entities": entities,
            "response_time_ms": round(elapsed, 2)
        }

    # 2. Context awareness: check recent history for follow-up
    if conversation_history and len(conversation_history) > 0:
        last_bot = next((m for m in reversed(conversation_history) if m.get('sender') == 'bot'), None)
        if last_bot:
            last_intent = last_bot.get('intent', '')
            # If user provides order number after asking about order status
            if entities.get('order_id') and last_intent in ['order_status', 'cancel_order']:
                oid = entities['order_id']
                response = f"I found your order **{oid}**. It's currently in transit and expected to arrive within 2-3 business days. Would you like to do anything else with this order?"
                elapsed = (datetime.now() - start).total_seconds() * 1000
                return {"response": response, "intent": "order_lookup", "confidence": 0.95,
                        "entities": entities, "response_time_ms": round(elapsed, 2)}

    # Get response from training data
    if intent_tag != "unknown" and confidence >= CONFIDENCE_THRESHOLD:
        intents = load_intents()
        for intent in intents['intents']:
            if intent['tag'] == intent_tag:
                response = random.choice(intent['responses'])
                # Personalize with extracted entities
                if entities.get('order_id'):
                    response += f" (Reference: {entities['order_id']})"
                break
        else:
            response = random.choice(UNKNOWN_RESPONSES)
            intent_tag = "unknown"
    else:
        response = random.choice(UNKNOWN_RESPONSES)
        intent_tag = "unknown"

    elapsed = (datetime.now() - start).total_seconds() * 1000

    return {
        "response": response,
        "intent": intent_tag,
        "confidence": confidence,
        "entities": entities,
        "response_time_ms": round(elapsed, 2)
    }

logging.info("Response Engine initialized.")
