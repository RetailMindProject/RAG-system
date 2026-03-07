"""
Unit tests for POS client (legacy - uses requests mocks).
Note: New v2 contract tests are in test_pos_client_v2.py
"""
import unittest
from unittest.mock import Mock, patch, AsyncMock
import httpx
from integrations.pos_client import PosClient, PosApiError


class TestPosClient(unittest.TestCase):
    
    def setUp(self):
        self.client = PosClient(
            base_url="https://pos.example.com",
            api_key="test-key",
            timeout=5.0
        )
    
    def test_normalize_product_v2_schema(self):
        """Test product normalization returns v2 schema (no currency)"""
        product = {
            "id": 123,
            "name": "Test Product",
            "price": 10.50,
            "available": True
        }
        normalized = self.client._normalize_product(product)
        
        # Verify v2 schema exactly
        self.assertEqual(set(normalized.keys()), {"id", "name", "price", "available"})
        self.assertEqual(normalized["id"], "123")
        self.assertEqual(normalized["name"], "Test Product")
        self.assertEqual(normalized["price"], 10.50)
        self.assertEqual(normalized["available"], True)
        # Currency must NOT exist
        self.assertNotIn("currency", normalized)
    
    def test_normalize_product_missing_fields(self):
        """Test normalization with missing fields"""
        product = {"id": 1}
        normalized = self.client._normalize_product(product)
        
        # Verify v2 schema
        self.assertEqual(set(normalized.keys()), {"id", "name", "price", "available"})
        self.assertEqual(normalized["id"], "1")
        self.assertEqual(normalized["name"], "")
        self.assertEqual(normalized["price"], 0.0)
        self.assertEqual(normalized["available"], False)
        self.assertNotIn("currency", normalized)
    
    # Note: These tests use old requests mocks - async tests are in test_pos_client_v2.py
    # Keeping for backward compatibility but they won't work with async methods
    
    def test_get_headers_with_api_key(self):
        """Test headers include API key when configured"""
        headers = self.client._get_headers()
        self.assertIn("X-API-Key", headers)
        self.assertEqual(headers["X-API-Key"], "test-key")
    
    def test_get_headers_without_api_key(self):
        """Test headers without API key"""
        client = PosClient(base_url="https://pos.example.com")
        headers = client._get_headers()
        self.assertNotIn("X-API-Key", headers)


if __name__ == "__main__":
    unittest.main()

