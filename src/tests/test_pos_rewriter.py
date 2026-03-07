"""
Unit tests for POS answer rewriter.
"""
import pytest
from nlp.pos_answer_rewriter import rewrite_pos_answer
from nlp.product_query_parser import PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP


class TestSingleProduct:
    """Test rewriting for single product."""
    
    def test_price_inquiry_single(self):
        """Test price-only response for single product."""
        product = {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}
        answer = rewrite_pos_answer("en", PRICE_INQUIRY, [product], 1)
        
        assert "Milk 1L" in answer
        assert "5.50" in answer
        assert "Available" not in answer  # Should not show availability
    
    def test_availability_inquiry_single(self):
        """Test availability-only response for single product."""
        product = {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}
        answer = rewrite_pos_answer("en", AVAILABILITY_INQUIRY, [product], 1)
        
        assert "Milk 1L" in answer
        assert "Available" in answer
        assert "5.50" not in answer  # Should not show price
    
    def test_product_lookup_single(self):
        """Test both price and availability for single product."""
        product = {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}
        answer = rewrite_pos_answer("en", PRODUCT_LOOKUP, [product], 1)
        
        assert "Milk 1L" in answer
        assert "5.50" in answer
        assert "Available" in answer
    
    def test_arabic_price_inquiry(self):
        """Test Arabic price-only response."""
        product = {"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}
        answer = rewrite_pos_answer("ar", PRICE_INQUIRY, [product], 1)
        
        assert "حليب" in answer
        assert "5.50" in answer
        assert "متوفر" not in answer  # Should not show availability


class TestMultipleProducts:
    """Test rewriting for multiple products."""
    
    def test_price_inquiry_multiple(self):
        """Test price-only response for multiple products."""
        products = [
            {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True},
            {"id": "2", "name": "Milk 2L", "price": 9.00, "available": True}
        ]
        answer = rewrite_pos_answer("en", PRICE_INQUIRY, products, 2)
        
        assert "multiple products" in answer.lower() or "choose one" in answer.lower()
        assert "5.50" in answer
        assert "9.00" in answer
        assert "Available" not in answer  # Should not show availability
    
    def test_availability_inquiry_multiple(self):
        """Test availability-only response for multiple products."""
        products = [
            {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True},
            {"id": "2", "name": "Milk 2L", "price": 9.00, "available": False}
        ]
        answer = rewrite_pos_answer("en", AVAILABILITY_INQUIRY, products, 2)
        
        assert "multiple products" in answer.lower() or "choose one" in answer.lower()
        assert "Available" in answer
        assert "Unavailable" in answer
        assert "5.50" not in answer  # Should not show price
        assert "9.00" not in answer  # Should not show price
    
    def test_product_lookup_multiple(self):
        """Test both price and availability for multiple products."""
        products = [
            {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True},
            {"id": "2", "name": "Milk 2L", "price": 9.00, "available": False}
        ]
        answer = rewrite_pos_answer("en", PRODUCT_LOOKUP, products, 2)
        
        assert "multiple products" in answer.lower() or "choose one" in answer.lower()
        assert "5.50" in answer
        assert "9.00" in answer
        assert "Available" in answer
        assert "Unavailable" in answer


class TestEdgeCases:
    """Test edge cases."""
    
    def test_empty_products(self):
        """Test with no products."""
        answer = rewrite_pos_answer("en", PRICE_INQUIRY, [], 0)
        assert "couldn't find" in answer.lower() or "لم أجد" in answer
    
    def test_unavailable_product(self):
        """Test with unavailable product."""
        product = {"id": "1", "name": "Milk 1L", "price": 5.50, "available": False}
        answer = rewrite_pos_answer("en", AVAILABILITY_INQUIRY, [product], 1)
        
        assert "Unavailable" in answer
        assert "5.50" not in answer  # Should not show price
