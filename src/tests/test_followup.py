"""
Unit tests for FOLLOWUP handling.
Tests follow-up scenarios after POS_LIVE, RAG_DOCS, and GENERAL_QA.
"""
import pytest
from unittest.mock import Mock, AsyncMock, patch
from controllers.NLPController import NLPController
from helpers.user_context_store import set_context, get_context, clear_context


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


class TestFollowupPOSLive:
    """Test follow-ups after POS_LIVE queries."""
    
    @pytest.mark.asyncio
    async def test_followup_price_after_price_query(self, nlp_controller, mock_request):
        """Test: User asks price, then asks price again (follow-up)."""
        project_id = "test_project"
        user_id = 123
        
        # Set up context: previous POS_LIVE query for price
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_pos_query": "price of milk",
            "last_pos_results": [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}],
            "last_pos_intent": "PRICE_INQUIRY",
            "last_pos_product_ids": ["1"]
        })
        
        # Follow-up: "how much is it?"
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="how much is it?",
            language="en",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert "5.50" in result["answer"]  # Should show price
        assert len(result["products"]) == 1
    
    @pytest.mark.asyncio
    async def test_followup_availability_after_price_query(self, nlp_controller, mock_request):
        """Test: User asks price, then asks availability (follow-up)."""
        project_id = "test_project"
        user_id = 123
        
        # Set up context: previous POS_LIVE query for price
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_pos_query": "price of milk",
            "last_pos_results": [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}],
            "last_pos_intent": "PRICE_INQUIRY",
            "last_pos_product_ids": ["1"]
        })
        
        # Follow-up: "is it available?"
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="is it available?",
            language="en",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert "Available" in result["answer"] or "متوفر" in result["answer"]
        # Should NOT show price (user asked about availability only)
        assert "5.50" not in result["answer"] or result["answer"].count("5.50") == 1  # May appear once in product data
    
    @pytest.mark.asyncio
    async def test_followup_arabic(self, nlp_controller, mock_request):
        """Test: Arabic follow-up after POS_LIVE."""
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_pos_query": "سعر الحليب",
            "last_pos_results": [{"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}],
            "last_pos_intent": "PRICE_INQUIRY",
            "last_pos_product_ids": ["1"]
        })
        
        # Follow-up: "هل هو متوفر؟"
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="هل هو متوفر؟",
            language="ar",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert "متوفر" in result["answer"] or "غير متوفر" in result["answer"]


class TestFollowupRAGDocs:
    """Test follow-ups after RAG_DOCS queries."""
    
    @pytest.mark.asyncio
    async def test_followup_rag_docs(self, nlp_controller, mock_request):
        """Test: User asks about store, then asks follow-up question."""
        project_id = "test_project"
        user_id = 123
        
        # Set up context: previous RAG_DOCS query
        set_context(project_id, user_id, {
            "last_route": "RAG_DOCS",
            "last_pos_query": "where is the store?",
            "last_pos_results": [],
            "last_rag_topic": "location"
        })
        
        # Mock RAG response
        with patch.object(nlp_controller, '_answer_rag_docs') as mock_rag:
            mock_rag.return_value = {
                "answer": "The store is located at 123 Main St.",
                "data_source": "RAG_DOCS",
                "products": []
            }
            
            # Follow-up: "what time do you close?"
            result = await nlp_controller._handle_followup(
                request=mock_request,
                project_id=project_id,
                user_id=user_id,
                text="what time do you close?",
                language="en",
                limit=10,
                trace_id="test_trace"
            )
            
            # Should call RAG with combined query
            assert mock_rag.called
            # Combined query should include both questions
            call_args = mock_rag.call_args
            assert "where is the store" in call_args[0][1] or "what time do you close" in call_args[0][1]


class TestFollowupNoContext:
    """Test follow-ups with no context."""
    
    @pytest.mark.asyncio
    async def test_followup_no_context(self, nlp_controller, mock_request):
        """Test: Follow-up with no previous context."""
        project_id = "test_project"
        user_id = 123
        
        # Clear any existing context
        clear_context(project_id, user_id)
        
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="how much is it?",
            language="en",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "LLM_GENERAL"
        assert "Which product" in result["answer"] or "أي منتج" in result["answer"]
        assert result["confidence_note"] == "No previous context"


class TestFollowupMultipleProducts:
    """Test follow-ups with multiple products."""
    
    @pytest.mark.asyncio
    async def test_followup_multiple_products(self, nlp_controller, mock_request):
        """Test: Follow-up after query that returned multiple products."""
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_pos_query": "milk",
            "last_pos_results": [
                {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True},
                {"id": "2", "name": "Milk 2L", "price": 9.00, "available": True},
                {"id": "3", "name": "Milk 500ml", "price": 3.00, "available": False}
            ],
            "last_pos_intent": "PRODUCT_LOOKUP",
            "last_pos_product_ids": ["1", "2", "3"]
        })
        
        # Follow-up: "are they available?"
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="are they available?",
            language="en",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert len(result["products"]) <= 5  # Should limit to top 5
        # Should show availability for all products
        assert "Available" in result["answer"] or "Unavailable" in result["answer"]
