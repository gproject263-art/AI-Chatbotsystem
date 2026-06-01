"""
External Services - external_services.py
Provides a bridge between the chatbot and external web services/APIs.
Includes a Mock Catalog for demonstration of dynamic data fetching.
"""

import logging
import random
import time

# Mock Database for Product Catalog
MOCK_PRODUCT_CATALOG = {
    "quantum drone": {"price": "KSh 45,000", "stock": 5, "specs": "4K Camera, 30min flight time", "category": "Electronics"},
    "nebula watch": {"price": "KSh 12,500", "stock": 12, "specs": "AMOLED display, 14-day battery", "category": "Wearables"},
    "titan backpack": {"price": "KSh 3,800", "stock": 0, "specs": "Waterproof, 15-inch laptop compartment", "category": "Accessories"},
    "aurora lamp": {"price": "KSh 5,200", "stock": 25, "specs": "Smart RGB, Voice control", "category": "Home Decor"}
}

class WebServiceHub:
    """
    Registry for external API integrations.
    In a real-world scenario, these methods would use httpx/requests.
    """

    @staticmethod
    def get_product_details(product_name: str) -> dict:
        """
        Simulates an API call to a Product Information Management (PIM) system.
        """
        logging.info(f"Fetching data for product: {product_name}")
        # Simulate network latency
        time.sleep(0.1)
        
        # Normalize name for lookup
        name_lower = product_name.lower().strip()
        
        # Exact match or partial match
        product_data = None
        for key in MOCK_PRODUCT_CATALOG:
            if key in name_lower or name_lower in key:
                product_data = MOCK_PRODUCT_CATALOG[key]
                product_data["name"] = key.title()
                break
        
        if product_data:
            return {
                "success": True,
                "data": product_data
            }
        else:
            return {
                "success": False,
                "error": "Product not found in catalog"
            }

    @staticmethod
    def check_shipping_live(order_id: str) -> dict:
        """
        Simulates an API call to a logistics provider (e.g., DHL, FedEx).
        """
        locations = ["Nairobi Sorting Center", "Mombasa Port", "Transit to Nakuru", "Out for Delivery in Eldoret"]
        status = random.choice(["In Transit", "Processing", "Shipped"])
        
        return {
            "success": True,
            "order_id": order_id,
            "current_location": random.choice(locations),
            "status": status,
            "estimated_arrival": "2026-06-01"
        }

hub = WebServiceHub()
