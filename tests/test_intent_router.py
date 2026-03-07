"""
Unit tests for intent router.
"""
import unittest
from nlp.intent_router import route_intent


class TestIntentRouter(unittest.TestCase):
    
    def test_price_keywords_english(self):
        """Test English price keywords route to POS_LIVE"""
        test_cases = [
            "What is the price of milk?",
            "How much does this cost?",
            "What's the pricing?",
            "It costs $10",
            "Price please"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "POS_LIVE")
    
    def test_price_keywords_arabic(self):
        """Test Arabic price keywords route to POS_LIVE"""
        test_cases = [
            "ما هو سعر الحليب؟",
            "بكم هذا؟",
            "كم سعر",
            "التكلفة"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "POS_LIVE")
    
    def test_availability_keywords_english(self):
        """Test English availability keywords route to POS_LIVE"""
        test_cases = [
            "Is this available?",
            "Do you have milk?",
            "In stock?",
            "Out of stock"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "POS_LIVE")
    
    def test_availability_keywords_arabic(self):
        """Test Arabic availability keywords route to POS_LIVE"""
        test_cases = [
            "هل هذا متوفر؟",
            "عندكم حليب؟",
            "موجود",
            "غير متوفر"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "POS_LIVE")
    
    def test_product_lookup_patterns(self):
        """Test product lookup patterns route to POS_LIVE"""
        test_cases = [
            "Do you have ABC123?",
            "12345678",  # Barcode-like
            "عندكم منتج X؟"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "POS_LIVE")
    
    def test_rag_docs_queries(self):
        """Test static info queries route to RAG_DOCS"""
        test_cases = [
            "What is your return policy?",
            "What are your store hours?",
            "How do I contact support?",
            "ما هي سياستكم؟",
            "معلومات عن المتجر"
        ]
        for query in test_cases:
            with self.subTest(query=query):
                self.assertEqual(route_intent(query), "RAG_DOCS")
    
    def test_empty_none_input(self):
        """Test edge cases"""
        self.assertEqual(route_intent(""), "RAG_DOCS")
        self.assertEqual(route_intent(None), "RAG_DOCS")


if __name__ == "__main__":
    unittest.main()


