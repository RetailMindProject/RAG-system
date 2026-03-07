"""
Tests for referential query fix in POS_LIVE.
Verifies that referential queries like "كم سعره" are handled as follow-ups, not sent to POS search.
"""
import pytest
import sys
import os
from unittest.mock import Mock, AsyncMock, patch

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from controllers.NLPController import NLPController
from helpers.user_context_store import set_context, get_context, clear_context
from nlp.product_query_parser import PRICE_INQUIRY, AVAILABILITY_INQUIRY, PRODUCT_LOOKUP


@pytest.fixture
def nlp_controller():
    """Create NLPController instance with mocked dependencies."""
    controller = NLPController(
        vectordb_client=Mock(),
        generation_client=Mock(),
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


class TestReferentialQueryFix:
    """Test that referential queries are handled correctly."""
    
    @pytest.mark.asyncio
    async def test_referential_query_with_context_redirects_to_followup(self, nlp_controller, mock_request):
        """
        Case 1: POS_LIVE (milk) then FOLLOWUP ("كم سعره") 
        -> should call follow-up path and NOT search POS with query "سعره".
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
        
        # Mock parse_user_message.
        # Patch the source module (used by controller) and also the controller module export (back-compat).
        import controllers.NLPController as nlp_module
        import nlp.product_query_parser as parser_module

        original_parse_module = parser_module.parse_user_message
        original_parse_imported = getattr(nlp_module, "parse_user_message", None)
        
        async def mock_parse_func(*args, **kwargs):
            return {
                "intent": PRICE_INQUIRY,
                "product_query": "سعره",  # Referential query
                "attributes": {}
            }
        
        # Patch in both places
        parser_module.parse_user_message = mock_parse_func
        if hasattr(nlp_module, "parse_user_message"):
            nlp_module.parse_user_message = mock_parse_func
        
        try:
            # Disable LLM for rephraser (will use deterministic)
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
            
            # Verify it redirected to follow-up (should have price answer, not "not found")
            assert result["data_source"] == "POS_LIVE"
            assert "5.50" in result["answer"] or "سعر" in result["answer"]
            assert len(result["products"]) == 1
            assert result["products"][0]["id"] == "1"
            
            # Verify POS search was NOT called with "سعره"
            assert not nlp_controller.pos_client.search_products.called
        finally:
            # Restore everything
            parser_module.parse_user_message = original_parse_module
            if original_parse_imported is not None:
                nlp_module.parse_user_message = original_parse_imported
            nlp_controller.generation_client = original_llm
    
    @pytest.mark.asyncio
    async def test_referential_query_multiple_products_asks_clarification(self, nlp_controller, mock_request):
        """
        Case 2: Multiple products then follow-up ("كم سعره") 
        -> should ask user to choose product.
        """
        project_id = "test_project"
        user_id = 123
        
        # Set up context: multiple products
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "حليب",
            "last_user_query_text": "حليب",
            "last_pos_results": [
                {"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True},
                {"id": "2", "name": "حليب 2 لتر", "price": 9.00, "available": True}
            ],
            "last_products": [
                {"id": "1", "name": "حليب 1 لتر"},
                {"id": "2", "name": "حليب 2 لتر"}
            ],
            "last_selected_product": None,  # Multiple products
            "last_pos_intent": PRODUCT_LOOKUP,
            "last_pos_product_ids": ["1", "2"]
        })
        
        # Mock parse_user_message
        import controllers.NLPController as nlp_module
        import nlp.product_query_parser as parser_module
        
        original_parse_module = parser_module.parse_user_message
        original_parse_imported = nlp_module.parse_user_message
        
        async def mock_parse_func(*args, **kwargs):
            return {
                "intent": PRICE_INQUIRY,
                "product_query": "سعره",  # Referential query
                "attributes": {}
            }
        
        parser_module.parse_user_message = mock_parse_func
        if hasattr(nlp_module, 'parse_user_message'):
            nlp_module.parse_user_message = mock_parse_func
        
        try:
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
            
            # Verify it asks for clarification
            assert result["data_source"] == "POS_LIVE"
            assert "أي منتج تقصد" in result["answer"] or "عدة منتجات" in result["answer"]
            assert result.get("confidence_note") == "Multiple products - need clarification"
            
            # Verify POS search was NOT called
            assert not nlp_controller.pos_client.search_products.called
        finally:
            parser_module.parse_user_message = original_parse_module
            if original_parse_imported is not None:
                nlp_module.parse_user_message = original_parse_imported
            nlp_controller.generation_client = original_llm
    
    @pytest.mark.asyncio
    async def test_referential_query_no_context_asks_clarification(self, nlp_controller, mock_request):
        """
        Case 3: Out-of-context follow-up ("كم سعره") with no context 
        -> should ask which product.
        """
        project_id = "test_project"
        user_id = 123
        
        # Clear any existing context
        clear_context(project_id, user_id)
        
        # Mock parse_user_message
        import controllers.NLPController as nlp_module
        import nlp.product_query_parser as parser_module
        
        original_parse_module = parser_module.parse_user_message
        original_parse_imported = nlp_module.parse_user_message
        
        async def mock_parse_func(*args, **kwargs):
            return {
                "intent": PRICE_INQUIRY,
                "product_query": "سعره",  # Referential query
                "attributes": {}
            }
        
        parser_module.parse_user_message = mock_parse_func
        if hasattr(nlp_module, 'parse_user_message'):
            nlp_module.parse_user_message = mock_parse_func
        
        try:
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
            
            # Verify it asks for clarification
            assert result["data_source"] == "POS_LIVE"
            assert "أي منتج تقصد" in result["answer"] or "اسم المنتج" in result["answer"]
            assert result.get("confidence_note") == "Referential query - need product name"
            assert len(result["products"]) == 0
            
            # Verify POS search was NOT called
            assert not nlp_controller.pos_client.search_products.called
        finally:
            parser_module.parse_user_message = original_parse_module
            if original_parse_imported is not None:
                nlp_module.parse_user_message = original_parse_imported
            nlp_controller.generation_client = original_llm
    
    @pytest.mark.asyncio
    async def test_normal_query_still_works(self, nlp_controller, mock_request):
        """
        Verify that normal (non-referential) queries still work correctly.
        """
        project_id = "test_project"
        user_id = 123
        
        # Mock parse_user_message directly
        import controllers.NLPController as nlp_module
        import nlp.product_query_parser as parser_module
        original_parse_module = parser_module.parse_user_message
        original_parse_imported = getattr(nlp_module, "parse_user_message", None)
        
        async def mock_parse_func(*args, **kwargs):
            return {
                "intent": PRODUCT_LOOKUP,
                "product_query": "حليب",  # Normal query
                "attributes": {}
            }
        
        parser_module.parse_user_message = mock_parse_func
        if hasattr(nlp_module, "parse_user_message"):
            nlp_module.parse_user_message = mock_parse_func
        
        try:
            # Mock POS search to return products
            nlp_controller.pos_client.search_products = AsyncMock(return_value={
                "total": 1,
                "items": [{"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}]
            })
            
            original_llm = nlp_controller.generation_client
            nlp_controller.generation_client = None
            
            # Call _answer_pos_live with normal query
            result = await nlp_controller._answer_pos_live(
                user_text="حليب",
                language="ar",
                limit=10,
                request=mock_request,
                project_id=project_id,
                user_id=user_id
            )
            
            # Verify it called POS search with normal query
            nlp_controller.pos_client.search_products.assert_called_once()
            call_args = nlp_controller.pos_client.search_products.call_args
            assert call_args[1]["query"] == "حليب"  # Normal query, not referential
            
            # Verify result
            assert result["data_source"] == "POS_LIVE"
            assert len(result["products"]) == 1
            assert result["products"][0]["id"] == "1"
        finally:
            parser_module.parse_user_message = original_parse_module
            if original_parse_imported is not None:
                nlp_module.parse_user_message = original_parse_imported
            nlp_controller.generation_client = original_llm


class TestFinalizePosResponse:
    """Test the _finalize_pos_response helper."""
    
    @pytest.mark.asyncio
    async def test_finalize_with_products_uses_rephraser(self, nlp_controller):
        """Test that finalize_pos_response uses rephraser when products exist."""
        products = [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}]
        
        # Disable LLM to use deterministic
        nlp_controller.generation_client = None
        
        answer = await nlp_controller._finalize_pos_response(
            user_text="price of milk",
            intent=PRICE_INQUIRY,
            products=products,
            total=1,
            language="en",
            trace_id="test"
        )
        
        assert "5.50" in answer
        assert "price" in answer.lower()
        assert "available" not in answer.lower()  # Should not show availability for price query
    
    @pytest.mark.asyncio
    async def test_finalize_no_products_intent_aware(self, nlp_controller):
        """Test that finalize_pos_response produces intent-aware messages when no products."""
        # Disable LLM
        nlp_controller.generation_client = None
        
        # Test price inquiry
        answer_price = await nlp_controller._finalize_pos_response(
            user_text="price of xyz",
            intent=PRICE_INQUIRY,
            products=[],
            total=0,
            language="en",
            trace_id="test"
        )
        assert "price" in answer_price.lower()
        
        # Test availability inquiry
        answer_avail = await nlp_controller._finalize_pos_response(
            user_text="is xyz available",
            intent=AVAILABILITY_INQUIRY,
            products=[],
            total=0,
            language="en",
            trace_id="test"
        )
        assert "availability" in answer_avail.lower() or "available" in answer_avail.lower()
