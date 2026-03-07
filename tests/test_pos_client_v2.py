"""
Unit tests for POS client - POS v2 contract compliance.
Enforces strict schema: {id, name, price, available} - NO currency, NO active/status fields.
"""
import unittest
from unittest.mock import AsyncMock, patch
import pytest
from integrations.pos_client import PosClient, PosApiError


class TestPosClientV2(unittest.IsolatedAsyncioTestCase):
    """Tests for POS v2 contract compliance"""
    
    def setUp(self):
        self.client = PosClient(
            base_url="https://pos.example.com",
            api_key="test-key",
            timeout=5.0
        )
    
    def test_normalize_product_v2_schema(self):
        """Test product normalization returns exactly v2 schema"""
        product = {
            "id": 123,
            "name": "Test Product",
            "price": 10.50,
            "available": True
        }
        normalized = self.client._normalize_product(product)
        
        # Verify exact keys (no currency, no active/status)
        expected_keys = {"id", "name", "price", "available"}
        self.assertEqual(set(normalized.keys()), expected_keys)
        
        # Verify values
        self.assertEqual(normalized["id"], "123")
        self.assertEqual(normalized["name"], "Test Product")
        self.assertEqual(normalized["price"], 10.50)
        self.assertEqual(normalized["available"], True)
        
        # Verify NO currency field
        self.assertNotIn("currency", normalized)
    
    def test_normalize_product_ignores_currency(self):
        """Test that currency field is ignored (POS v2 has no currency)"""
        product = {
            "id": 1,
            "name": "Product",
            "price": 5.0,
            "available": True,
            "currency": "USD"  # Should be ignored
        }
        normalized = self.client._normalize_product(product)
        
        self.assertNotIn("currency", normalized)
        self.assertEqual(normalized["price"], 5.0)
    
    def test_normalize_product_no_active_status_checks(self):
        """Test that normalization does NOT check active/status fields (POS v2 has none)"""
        # POS v2 contract: no active/status fields exist
        product = {
            "id": 1,
            "name": "Product",
            "price": 5.0,
            "available": True
        }
        normalized = self.client._normalize_product(product)
        
        # Should always return normalized product (no filtering)
        self.assertIsNotNone(normalized)
        self.assertEqual(normalized["id"], "1")
    
    async def test_search_products_empty_query(self):
        """Test empty query returns empty result without calling POS"""
        result = await self.client.search_products("")
        
        self.assertEqual(result["items"], [])
        self.assertEqual(result["total"], 0)
    
    async def test_search_products_blank_query(self):
        """Test blank query returns empty result without calling POS"""
        result = await self.client.search_products("   ")
        
        self.assertEqual(result["items"], [])
        self.assertEqual(result["total"], 0)
    
    @patch('integrations.pos_client.httpx.AsyncClient')
    async def test_search_products_v2_schema(self, mock_client_class):
        """Test search returns products with v2 schema only"""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "items": [
                {"id": 1, "name": "Product 1", "price": 10.0, "available": True}
            ],
            "total": 1
        }
        mock_response.raise_for_status = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        
        result = await self.client.search_products("milk", limit=10)
        
        self.assertEqual(result["total"], 1)
        self.assertEqual(len(result["items"]), 1)
        
        product = result["items"][0]
        # Verify exact v2 schema
        self.assertEqual(set(product.keys()), {"id", "name", "price", "available"})
        self.assertNotIn("currency", product)
        self.assertEqual(product["id"], "1")
        self.assertEqual(product["name"], "Product 1")
        self.assertEqual(product["price"], 10.0)
        self.assertEqual(product["available"], True)
    
    @patch('integrations.pos_client.httpx.AsyncClient')
    async def test_get_product_v2_schema(self, mock_client_class):
        """Test get_product returns v2 schema"""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        
        mock_response = AsyncMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": 123,
            "name": "Test Product",
            "price": 15.50,
            "available": True
        }
        mock_response.raise_for_status = AsyncMock()
        mock_client.get = AsyncMock(return_value=mock_response)
        
        result = await self.client.get_product(123)
        
        self.assertIsNotNone(result)
        self.assertEqual(set(result.keys()), {"id", "name", "price", "available"})
        self.assertNotIn("currency", result)
    
    @patch('integrations.pos_client.httpx.AsyncClient')
    async def test_get_product_404(self, mock_client_class):
        """Test get_product returns None on 404"""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        
        mock_response = AsyncMock()
        mock_response.status_code = 404
        mock_client.get = AsyncMock(return_value=mock_response)
        
        result = await self.client.get_product(999)
        
        self.assertIsNone(result)
    
    @patch('integrations.pos_client.httpx.AsyncClient')
    async def test_get_availability_404(self, mock_client_class):
        """Test get_availability returns available=False on 404"""
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        
        mock_response = AsyncMock()
        mock_response.status_code = 404
        mock_client.get = AsyncMock(return_value=mock_response)
        
        result = await self.client.get_availability(999)
        
        self.assertEqual(result["id"], "999")
        self.assertEqual(result["available"], False)
    
    @patch('integrations.pos_client.httpx.AsyncClient')
    async def test_timeout_raises_pos_api_error(self, mock_client_class):
        """Test timeout raises PosApiError"""
        import httpx
        mock_client = AsyncMock()
        mock_client_class.return_value = mock_client
        mock_client.get = AsyncMock(side_effect=httpx.TimeoutException("Timeout"))
        
        with self.assertRaises(PosApiError):
            await self.client.search_products("milk")
    
    def test_no_currency_in_normalization(self):
        """Strict test: currency must never appear in normalized products"""
        test_cases = [
            {"id": 1, "name": "A", "price": 10, "available": True, "currency": "USD"},
            {"id": 2, "name": "B", "price": 20, "available": False},
        ]
        
        for product in test_cases:
            normalized = self.client._normalize_product(product)
            self.assertNotIn("currency", normalized, 
                           f"Currency found in normalized product: {normalized}")
            # Verify v2 schema
            self.assertEqual(set(normalized.keys()), {"id", "name", "price", "available"})


if __name__ == "__main__":
    unittest.main()


