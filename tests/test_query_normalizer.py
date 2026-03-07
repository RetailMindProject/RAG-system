"""
Tests for query normalizer module.
"""
import unittest
from unittest.mock import Mock, AsyncMock, patch
import asyncio
from nlp.query_normalizer import propose_alternative_queries, _extract_queries_from_json, MAX_QUERY_LENGTH, MAX_ALTERNATIVES


class TestExtractQueriesFromJson(unittest.TestCase):
    """Test JSON extraction from LLM output."""
    
    def test_valid_json(self):
        """Test extraction from valid JSON."""
        text = '{"queries": ["milk", "fresh milk", "whole milk"]}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, ["milk", "fresh milk", "whole milk"])
    
    def test_markdown_wrapped(self):
        """Test extraction from markdown code block."""
        text = '```json\n{"queries": ["milk"]}\n```'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, ["milk"])
    
    def test_empty_list(self):
        """Test empty queries list."""
        text = '{"queries": []}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, [])
    
    def test_invalid_json(self):
        """Test invalid JSON returns empty list."""
        text = 'This is not JSON'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, [])
    
    def test_missing_queries_key(self):
        """Test JSON without queries key."""
        text = '{"other": "value"}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, [])
    
    def test_queries_not_array(self):
        """Test queries is not an array."""
        text = '{"queries": "milk"}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, [])
    
    def test_truncated_queries(self):
        """Test queries are capped at MAX_ALTERNATIVES."""
        text = '{"queries": ["milk", "fresh milk", "whole milk", "skim milk", "almond milk"]}'
        result = _extract_queries_from_json(text)
        self.assertEqual(len(result), MAX_ALTERNATIVES)
        self.assertEqual(result, ["milk", "fresh milk", "whole milk"])
    
    def test_query_length_limit(self):
        """Test queries are capped at MAX_QUERY_LENGTH."""
        long_query = "a" * (MAX_QUERY_LENGTH + 10)
        text = f'{{"queries": ["{long_query}"]}}'
        result = _extract_queries_from_json(text)
        self.assertEqual(len(result[0]), MAX_QUERY_LENGTH)
    
    def test_deduplication(self):
        """Test duplicate queries are removed."""
        text = '{"queries": ["milk", "milk", "fresh milk"]}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, ["milk", "fresh milk"])
    
    def test_case_insensitive_deduplication(self):
        """Test case-insensitive deduplication."""
        text = '{"queries": ["milk", "Milk", "MILK"]}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, ["milk"])
    
    def test_empty_strings_filtered(self):
        """Test empty strings are filtered out."""
        text = '{"queries": ["milk", "", "  ", "fresh milk"]}'
        result = _extract_queries_from_json(text)
        self.assertEqual(result, ["milk", "fresh milk"])


class TestProposeAlternativeQueries(unittest.IsolatedAsyncioTestCase):
    """Test propose_alternative_queries function."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.mock_llm_client = Mock()
        self.mock_llm_client.enums = Mock()
        self.mock_llm_client.enums.SYSTEM = Mock(value="system")
        self.mock_llm_client.construct_prompt = Mock(return_value={"role": "system", "content": "test"})
    
    async def test_successful_proposal(self):
        """Test successful query proposal."""
        self.mock_llm_client.generate_text = Mock(return_value='{"queries": ["milk", "fresh milk"]}')
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, ["milk", "fresh milk"])
        self.mock_llm_client.generate_text.assert_called_once()
    
    async def test_empty_product_query(self):
        """Test empty product query returns empty list."""
        result = await propose_alternative_queries(
            user_text="price of milk",
            product_query="",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, [])
        self.mock_llm_client.generate_text.assert_not_called()
    
    async def test_llm_returns_none(self):
        """Test LLM returning None."""
        self.mock_llm_client.generate_text = Mock(return_value=None)
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, [])
    
    async def test_llm_returns_invalid_json(self):
        """Test LLM returning invalid JSON."""
        self.mock_llm_client.generate_text = Mock(return_value="This is not JSON")
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, [])
    
    async def test_llm_returns_empty_queries(self):
        """Test LLM returning empty queries list."""
        self.mock_llm_client.generate_text = Mock(return_value='{"queries": []}')
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, [])
    
    async def test_llm_exception(self):
        """Test LLM raising exception."""
        self.mock_llm_client.generate_text = Mock(side_effect=Exception("LLM error"))
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, [])
    
    async def test_arabic_input(self):
        """Test Arabic input."""
        self.mock_llm_client.generate_text = Mock(return_value='{"queries": ["milk", "fresh milk"]}')
        
        result = await propose_alternative_queries(
            user_text="كم سعر حليب",
            product_query="حليب",
            lang="ar",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(result, ["milk", "fresh milk"])
        # Verify Arabic prompt was used (check if generate_text was called)
        self.mock_llm_client.generate_text.assert_called_once()
    
    async def test_queries_capped_at_max(self):
        """Test queries are capped at MAX_ALTERNATIVES."""
        self.mock_llm_client.generate_text = Mock(return_value='{"queries": ["milk", "fresh milk", "whole milk", "skim milk"]}')
        
        result = await propose_alternative_queries(
            user_text="price of milke",
            product_query="milke",
            lang="en",
            llm_client=self.mock_llm_client,
            trace_id="test123"
        )
        
        self.assertEqual(len(result), MAX_ALTERNATIVES)
        self.assertEqual(result, ["milk", "fresh milk", "whole milk"])


if __name__ == '__main__':
    unittest.main()

