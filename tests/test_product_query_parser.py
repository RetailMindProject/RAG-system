"""
Unit tests for strict product query parser with intent detection.
Tests parsing with mocked LLM responses and anti-hallucination guardrails.
"""
import unittest
from unittest.mock import Mock, AsyncMock, patch
import asyncio
from nlp.product_query_parser import (
    parse_user_message,
    PRICE_INQUIRY,
    AVAILABILITY_INQUIRY,
    PRODUCT_LOOKUP,
    UNKNOWN,
    _extract_json_from_text,
    _validate_parsed_result
)


class TestProductQueryParser(unittest.IsolatedAsyncioTestCase):
    """Tests for strict product query parser"""
    
    def setUp(self):
        """Set up mock LLM client"""
        self.mock_llm_client = Mock()
        self.mock_llm_client.enums = Mock()
        self.mock_llm_client.enums.SYSTEM = Mock()
        self.mock_llm_client.enums.SYSTEM.value = "system"
        self.mock_llm_client.enums.USER = Mock()
        self.mock_llm_client.enums.USER.value = "user"
        self.mock_llm_client.construct_prompt = Mock(return_value={"role": "system", "content": "test"})
    
    def test_extract_json_from_text_valid_json(self):
        """Test extracting valid JSON"""
        result = _extract_json_from_text('{"intent":"PRICE_INQUIRY","product_query":"milk","attributes":{}}')
        self.assertIsNotNone(result)
        self.assertEqual(result["intent"], "PRICE_INQUIRY")
        self.assertEqual(result["product_query"], "milk")
    
    def test_extract_json_from_text_with_markdown(self):
        """Test extracting JSON from markdown code block"""
        result = _extract_json_from_text('```json\n{"intent":"PRODUCT_LOOKUP","product_query":"coffee","attributes":{}}\n```')
        self.assertIsNotNone(result)
        self.assertEqual(result["intent"], "PRODUCT_LOOKUP")
        self.assertEqual(result["product_query"], "coffee")
    
    def test_extract_json_from_text_with_extra_text(self):
        """Test extracting JSON from text with extra content"""
        result = _extract_json_from_text('Here is the result: {"intent":"AVAILABILITY_INQUIRY","product_query":"milk","attributes":{}}')
        self.assertIsNotNone(result)
        self.assertEqual(result["intent"], "AVAILABILITY_INQUIRY")
    
    def test_extract_json_from_text_invalid(self):
        """Test extracting JSON from invalid text returns None"""
        result = _extract_json_from_text("not json at all")
        self.assertIsNone(result)
    
    def test_validate_parsed_result_valid(self):
        """Test validating valid parsed result"""
        parsed = {
            "intent": PRICE_INQUIRY,
            "product_query": "milk",
            "attributes": {}
        }
        result = _validate_parsed_result(parsed)
        self.assertEqual(result["intent"], PRICE_INQUIRY)
        self.assertEqual(result["product_query"], "milk")
        self.assertEqual(result["attributes"], {})
    
    def test_validate_parsed_result_invalid_intent(self):
        """Test validating with invalid intent defaults to UNKNOWN"""
        parsed = {
            "intent": "INVALID_INTENT",
            "product_query": "milk",
            "attributes": {}
        }
        result = _validate_parsed_result(parsed)
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "milk")
    
    def test_validate_parsed_result_truncates_long_query(self):
        """Test that long product_query is truncated"""
        long_query = "a" * 100
        parsed = {
            "intent": PRICE_INQUIRY,
            "product_query": long_query,
            "attributes": {}
        }
        result = _validate_parsed_result(parsed)
        self.assertEqual(len(result["product_query"]), 80)  # MAX_PRODUCT_QUERY_LENGTH
    
    def test_validate_parsed_result_invalid_attributes(self):
        """Test that invalid attributes type defaults to empty dict"""
        parsed = {
            "intent": PRICE_INQUIRY,
            "product_query": "milk",
            "attributes": "not a dict"
        }
        result = _validate_parsed_result(parsed)
        self.assertEqual(result["attributes"], {})
    
    async def test_parse_user_message_price_inquiry_arabic(self):
        """Test Arabic price inquiry: 'كم سعر milk' -> PRICE_INQUIRY, 'milk'"""
        self.mock_llm_client.generate_text = Mock(return_value='{"intent":"PRICE_INQUIRY","product_query":"milk","attributes":{}}')
        
        result = await parse_user_message(
            user_text="كم سعر milk",
            lang="ar",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], PRICE_INQUIRY)
        self.assertEqual(result["product_query"], "milk")
        self.assertEqual(result["attributes"], {})
        self.mock_llm_client.generate_text.assert_called_once()
    
    async def test_parse_user_message_availability_inquiry_arabic(self):
        """Test Arabic availability inquiry: 'هل عندكم حليب' -> AVAILABILITY_INQUIRY, 'حليب'"""
        self.mock_llm_client.generate_text = Mock(return_value='{"intent":"AVAILABILITY_INQUIRY","product_query":"حليب","attributes":{}}')
        
        result = await parse_user_message(
            user_text="هل عندكم حليب",
            lang="ar",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], AVAILABILITY_INQUIRY)
        self.assertEqual(result["product_query"], "حليب")
    
    async def test_parse_user_message_product_lookup_english(self):
        """Test English product lookup: 'coffee' -> PRODUCT_LOOKUP, 'coffee'"""
        self.mock_llm_client.generate_text = Mock(return_value='{"intent":"PRODUCT_LOOKUP","product_query":"coffee","attributes":{}}')
        
        result = await parse_user_message(
            user_text="coffee",
            lang="en",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], PRODUCT_LOOKUP)
        self.assertEqual(result["product_query"], "coffee")
    
    async def test_parse_user_message_empty_product_query(self):
        """Test empty product_query: 'كم سعر' -> UNKNOWN, ''"""
        self.mock_llm_client.generate_text = Mock(return_value='{"intent":"UNKNOWN","product_query":"","attributes":{}}')
        
        result = await parse_user_message(
            user_text="كم سعر",
            lang="ar",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "")
    
    async def test_parse_user_message_invalid_llm_output(self):
        """Test invalid LLM output -> UNKNOWN, ''"""
        self.mock_llm_client.generate_text = Mock(return_value="not json at all")
        
        result = await parse_user_message(
            user_text="كم سعر milk",
            lang="ar",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "")
    
    async def test_parse_user_message_none_llm_output(self):
        """Test None LLM output -> UNKNOWN, ''"""
        self.mock_llm_client.generate_text = Mock(return_value=None)
        
        result = await parse_user_message(
            user_text="price of milk",
            lang="en",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "")
    
    async def test_parse_user_message_truncates_long_input(self):
        """Test that input longer than 400 chars is truncated"""
        long_text = "a" * 500
        self.mock_llm_client.generate_text = Mock(return_value='{"intent":"PRODUCT_LOOKUP","product_query":"test","attributes":{}}')
        
        result = await parse_user_message(
            user_text=long_text,
            lang="en",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], PRODUCT_LOOKUP)
        # Verify generate_text was called (input was truncated)
        self.mock_llm_client.generate_text.assert_called_once()
    
    async def test_parse_user_message_empty_input(self):
        """Test empty input -> UNKNOWN, ''"""
        result = await parse_user_message(
            user_text="",
            lang="en",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "")
        # Should not call LLM for empty input
        self.mock_llm_client.generate_text.assert_not_called()
    
    async def test_parse_user_message_exception_handling(self):
        """Test exception during LLM call -> UNKNOWN, ''"""
        self.mock_llm_client.generate_text = Mock(side_effect=Exception("LLM error"))
        
        result = await parse_user_message(
            user_text="price of milk",
            lang="en",
            llm_client=self.mock_llm_client
        )
        
        self.assertEqual(result["intent"], UNKNOWN)
        self.assertEqual(result["product_query"], "")


class TestHybridPosLiveParsing(unittest.IsolatedAsyncioTestCase):
    """Integration tests for hybrid POS_LIVE flow with parser"""
    
    @patch('controllers.NLPController.parse_user_message')
    async def test_nlp_controller_uses_parser_with_price_inquiry(self, mock_parse):
        """Test that NLPController uses parser for PRICE_INQUIRY intent"""
        from controllers.NLPController import NLPController
        from unittest.mock import Mock, AsyncMock
        
        # Mock dependencies
        mock_vectordb = Mock()
        mock_generation = Mock()
        mock_generation.enums = Mock()
        mock_generation.enums.SYSTEM = Mock()
        mock_generation.enums.SYSTEM.value = "system"
        mock_embedding = Mock()
        mock_template = Mock()
        mock_pos = AsyncMock()
        
        # Mock POS search result
        mock_pos.search_products = AsyncMock(return_value={
            "items": [{"id": "1", "name": "milk", "price": 5.0, "available": True}],
            "total": 1
        })
        
        controller = NLPController(
            vectordb_client=mock_vectordb,
            generation_client=mock_generation,
            embedding_client=mock_embedding,
            template_parser=mock_template,
            pos_client=mock_pos
        )
        
        # Mock parser to return PRICE_INQUIRY with product_query
        mock_parse.return_value = {
            "intent": PRICE_INQUIRY,
            "product_query": "milk",
            "attributes": {}
        }
        
        result = await controller._answer_pos_live(
            user_text="كم سعر milk",
            language="ar",
            limit=10
        )
        
        # Verify parser was called
        mock_parse.assert_called_once()
        # Verify POS was called with extracted query
        mock_pos.search_products.assert_called_once_with(query="milk", limit=10)
        # Verify result
        self.assertEqual(result["data_source"], "POS_LIVE")
        self.assertEqual(len(result["products"]), 1)
        # Verify product schema (no currency)
        product = result["products"][0]
        self.assertEqual(set(product.keys()), {"id", "name", "price", "available"})
        self.assertNotIn("currency", product)
    
    @patch('controllers.NLPController.parse_user_message')
    async def test_nlp_controller_empty_query_returns_clarification(self, mock_parse):
        """Test that empty product_query returns clarification response"""
        from controllers.NLPController import NLPController
        from unittest.mock import Mock
        
        mock_vectordb = Mock()
        mock_generation = Mock()
        mock_generation.enums = Mock()
        mock_generation.enums.SYSTEM = Mock()
        mock_generation.enums.SYSTEM.value = "system"
        mock_embedding = Mock()
        mock_template = Mock()
        mock_pos = AsyncMock()
        
        controller = NLPController(
            vectordb_client=mock_vectordb,
            generation_client=mock_generation,
            embedding_client=mock_embedding,
            template_parser=mock_template,
            pos_client=mock_pos
        )
        
        # Mock parser to return PRICE_INQUIRY but empty product_query
        mock_parse.return_value = {
            "intent": PRICE_INQUIRY,
            "product_query": "",
            "attributes": {}
        }
        
        result = await controller._answer_pos_live(
            user_text="كم سعر",
            language="ar",
            limit=10
        )
        
        # Verify clarification response
        self.assertIn("اكتب اسم المنتج", result["answer"])
        # Verify POS was NOT called
        mock_pos.search_products.assert_not_called()
        self.assertEqual(result["confidence_note"], "Need product name")
    
    @patch('controllers.NLPController.parse_user_message')
    async def test_nlp_controller_unknown_intent_returns_clarification(self, mock_parse):
        """Test that UNKNOWN intent returns clarification"""
        from controllers.NLPController import NLPController
        from unittest.mock import Mock
        
        mock_vectordb = Mock()
        mock_generation = Mock()
        mock_generation.enums = Mock()
        mock_generation.enums.SYSTEM = Mock()
        mock_generation.enums.SYSTEM.value = "system"
        mock_embedding = Mock()
        mock_template = Mock()
        mock_pos = AsyncMock()
        
        controller = NLPController(
            vectordb_client=mock_vectordb,
            generation_client=mock_generation,
            embedding_client=mock_embedding,
            template_parser=mock_template,
            pos_client=mock_pos
        )
        
        # Mock parser to return UNKNOWN
        mock_parse.return_value = {
            "intent": UNKNOWN,
            "product_query": "",
            "attributes": {}
        }
        
        result = await controller._answer_pos_live(
            user_text="some unclear text",
            language="en",
            limit=10
        )
        
        # Verify clarification response
        self.assertIn("Please type the product name", result["answer"])
        # Verify POS was NOT called
        mock_pos.search_products.assert_not_called()
    
    @patch('controllers.NLPController.parse_user_message')
    async def test_nlp_controller_multiple_products_shows_top_5(self, mock_parse):
        """Test that multiple products shows top 5"""
        from controllers.NLPController import NLPController
        from unittest.mock import Mock, AsyncMock
        
        mock_vectordb = Mock()
        mock_generation = Mock()
        mock_generation.enums = Mock()
        mock_generation.enums.SYSTEM = Mock()
        mock_generation.enums.SYSTEM.value = "system"
        mock_embedding = Mock()
        mock_template = Mock()
        mock_pos = AsyncMock()
        
        # Mock POS search result with 10 products
        mock_pos.search_products = AsyncMock(return_value={
            "items": [
                {"id": str(i), "name": f"product{i}", "price": float(i), "available": True}
                for i in range(1, 11)
            ],
            "total": 10
        })
        
        controller = NLPController(
            vectordb_client=mock_vectordb,
            generation_client=mock_generation,
            embedding_client=mock_embedding,
            template_parser=mock_template,
            pos_client=mock_pos
        )
        
        # Mock parser to return PRODUCT_LOOKUP
        mock_parse.return_value = {
            "intent": PRODUCT_LOOKUP,
            "product_query": "product",
            "attributes": {}
        }
        
        result = await controller._answer_pos_live(
            user_text="product",
            language="en",
            limit=10
        )
        
        # Verify only top 5 products returned
        self.assertEqual(len(result["products"]), 5)
        # Verify all products have correct schema (no currency)
        for product in result["products"]:
            self.assertEqual(set(product.keys()), {"id", "name", "price", "available"})
            self.assertNotIn("currency", product)


if __name__ == "__main__":
    unittest.main()
