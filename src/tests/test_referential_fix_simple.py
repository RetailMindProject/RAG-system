"""
Simplified tests for referential query fix - testing the core logic without complex mocking.
"""
import pytest
import sys
import os
from unittest.mock import Mock, AsyncMock, patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controllers.NLPController import NLPController
from helpers.user_context_store import set_context, clear_context
from nlp.product_query_parser import PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP


@pytest.fixture
def nlp_controller():
    """Create NLPController instance with mocked dependencies."""
    # Create a mock LLM client that works
    mock_llm = MagicMock()
    mock_llm.construct_prompt = Mock(return_value={"role": "system", "content": "test"})
    mock_llm.generate_text = AsyncMock(return_value='{"intent":"PRICE_INQUIRY","product_query":"سعره","attributes":{}}')
    mock_llm.enums = MagicMock()
    mock_llm.enums.SYSTEM = MagicMock()
    mock_llm.enums.SYSTEM.value = "system"
    
    controller = NLPController(
        vectordb_client=Mock(),
        generation_client=mock_llm,
        embedding_client=Mock(),
        template_parser=Mock(),
        pos_client=Mock()
    )
    return controller


@pytest.fixture
def mock_request():
    """Create mock FastAPI request."""
    request = Mock()
    request.state.trace_id = "test_trace_123"
    request.app.db_client = Mock()
    return request


class TestReferentialQueryFixSimple:
    """Simplified tests focusing on referential detection logic."""
    
    @pytest.mark.asyncio
    async def test_referential_detection_works(self, nlp_controller, mock_request):
        """
        Test that referential queries are detected and handled correctly.
        This tests the core fix: referential detection BEFORE POS search.
        """
        project_id = "test_project"
        user_id = 123
        
        # Set up context: previous POS_LIVE query
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "حليب",
            "last_user_query_text": "حليب",
            "last_pos_results": [{"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "حليب 1 لتر"}],
            "last_selected_product": {"id": "1", "name": "حليب 1 لتر"},
            "last_pos_intent": PRODUCT_LOOKUP,
            "last_pos_product_ids": ["1"]
        })
        
        # Mock parse_user_message - patch at source and where imported
        # Since it's imported as "from nlp.product_query_parser import parse_user_message"
        # we patch both the source and update the imported reference
        import controllers.NLPController as nlp_module
        import nlp.product_query_parser as parser_module
        
        # Store originals
        original_parse = parser_module.parse_user_message
        
        # Create mock
        async def mock_parse_func(*args, **kwargs):
            return {
                "intent": PRICE_INQUIRY,
                "product_query": "سعره",  # Referential query
                "attributes": {}
            }
        
        # Replace in source module
        parser_module.parse_user_message = mock_parse_func
        # Also replace in imported module (if it exists as an attribute)
        if hasattr(nlp_module, 'parse_user_message'):
            nlp_module.parse_user_message = mock_parse_func
        
        try:
            # Disable LLM for rephraser (use deterministic)
            original_llm = nlp_controller.generation_client
            nlp_controller.generation_client = None
            
            # Call _answer_pos_live with referential query
            result = await nlp_controller._answer_pos_live(
                user_text="كم سعره",
                language="ar",
                limit=10,
                request=mock_request,
                project_id=project_id,
                user_id=user_id
            )
            
            # Verify it redirected to follow-up (should have price answer)
            assert result["data_source"] == "POS_LIVE"
            assert "5.50" in result["answer"] or "سعر" in result["answer"]
            assert len(result["products"]) == 1
            assert result["products"][0]["id"] == "1"
            
            # Verify POS search was NOT called with "سعره"
            assert not nlp_controller.pos_client.search_products.called
        finally:
            # Restore
            parser_module.parse_user_message = original_parse
            if hasattr(nlp_module, 'parse_user_message'):
                nlp_module.parse_user_message = original_parse
            nlp_controller.generation_client = original_llm
