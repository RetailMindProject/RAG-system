"""
Comprehensive tests for FOLLOWUP fix - Arabic and English scenarios.
Tests the critical bug fix: "كم سعره" should use context, not search POS.
"""
import pytest
import sys
import os
from unittest.mock import Mock, AsyncMock, patch, MagicMock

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


class TestFollowupArabicPOSLive:
    """Test Arabic follow-ups after POS_LIVE queries."""
    
    @pytest.mark.asyncio
    async def test_arabic_price_followup_single_product(self, nlp_controller, mock_request):
        """
        Test: User asks "هل يوجد حليب؟" → System: "Fresh Milk 1L: متوفر"
        Then: "كم سعره" → Should use context product, NOT search POS with "سعره"
        """
        project_id = "test_project"
        user_id = 123
        
        # Set up context: previous POS_LIVE query for availability
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "هل يوجد حليب؟",
            "last_user_query_text": "هل يوجد حليب؟",
            "last_pos_results": [{"id": "1", "name": "Fresh Milk 1L", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "Fresh Milk 1L"}],
            "last_selected_product": {"id": "1", "name": "Fresh Milk 1L"},
            "last_pos_intent": AVAILABILITY_INQUIRY,
            "last_pos_product_ids": ["1"]
        })
        
        # Disable LLM to use deterministic rephraser (no mocking needed)
        nlp_controller.generation_client = None
        
        # Follow-up: "كم سعره"
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="كم سعره",
            language="ar",
            limit=10,
            trace_id="test_trace"
        )
        
        # Verify it used context, not POS search
        assert result["data_source"] == "POS_LIVE"
        # Should contain price (deterministic rephraser format: "سعر {name} هو {price}.")
        assert "5.50" in result["answer"] or "سعر" in result["answer"]
        assert len(result["products"]) == 1
        assert result["products"][0]["id"] == "1"
        # Verify it's a price-only answer (no availability mentioned for PRICE_INQUIRY)
        assert "متوفر" not in result["answer"]  # Should not show availability for price query
    
    @pytest.mark.asyncio
    async def test_arabic_availability_followup(self, nlp_controller, mock_request):
        """Test: "price of milk" → "is it available?" (Arabic)"""
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "سعر الحليب",
            "last_user_query_text": "سعر الحليب",
            "last_pos_results": [{"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "حليب 1 لتر"}],
            "last_selected_product": {"id": "1", "name": "حليب 1 لتر"},
            "last_pos_intent": PRICE_INQUIRY,
            "last_pos_product_ids": ["1"]
        })
        
        # Disable LLM to use deterministic rephraser
        nlp_controller.generation_client = None
        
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
        assert "متوفر" in result["answer"]
        # Should be availability-only (no price for AVAILABILITY_INQUIRY)
        assert "5.50" not in result["answer"]  # Should not show price
    
    @pytest.mark.asyncio
    async def test_arabic_attached_pronoun_followup(self, nlp_controller, mock_request):
        """Test: "كم سعرها" (with attached pronoun)"""
        project_id = "test_project"
        user_id = 123
        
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
        
        # Disable LLM to use deterministic rephraser
        nlp_controller.generation_client = None
        
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="كم سعرها",
            language="ar",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert len(result["products"]) == 1
        assert "5.50" in result["answer"] or "سعر" in result["answer"]
    
    @pytest.mark.asyncio
    async def test_arabic_multiple_products_clarification(self, nlp_controller, mock_request):
        """Test: Multiple products → follow-up without specification → clarification"""
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "حليب",
            "last_user_query_text": "حليب",
            "last_pos_results": [
                {"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True},
                {"id": "2", "name": "حليب 2 لتر", "price": 9.00, "available": True},
                {"id": "3", "name": "حليب 500 مل", "price": 3.00, "available": False}
            ],
            "last_products": [
                {"id": "1", "name": "حليب 1 لتر"},
                {"id": "2", "name": "حليب 2 لتر"},
                {"id": "3", "name": "حليب 500 مل"}
            ],
            "last_selected_product": None,  # Multiple products
            "last_pos_intent": PRODUCT_LOOKUP,
            "last_pos_product_ids": ["1", "2", "3"]
        })
        
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="كم سعره",
            language="ar",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert "أي منتج تقصد" in result["answer"] or "عدة منتجات" in result["answer"]
        assert result.get("confidence_note") == "Multiple products - need clarification"
        # Should show top 3 for clarification
        assert len(result["products"]) <= 3


class TestFollowupEnglishPOSLive:
    """Test English follow-ups after POS_LIVE queries."""
    
    @pytest.mark.asyncio
    async def test_english_price_followup(self, nlp_controller, mock_request):
        """Test: "do you have milk?" → "how much is it?" """
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "do you have milk?",
            "last_user_query_text": "do you have milk?",
            "last_pos_results": [{"id": "1", "name": "Fresh Milk 1L", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "Fresh Milk 1L"}],
            "last_selected_product": {"id": "1", "name": "Fresh Milk 1L"},
            "last_pos_intent": AVAILABILITY_INQUIRY,
            "last_pos_product_ids": ["1"]
        })
        
        # Disable LLM to use deterministic rephraser
        nlp_controller.generation_client = None
        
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
        assert "5.50" in result["answer"] or "price" in result["answer"].lower()
        # Should be price-only (no availability for PRICE_INQUIRY)
        assert "available" not in result["answer"].lower()  # Should not show availability
    
    @pytest.mark.asyncio
    async def test_english_availability_followup(self, nlp_controller, mock_request):
        """Test: "price of milk" → "is it available?" """
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "price of milk",
            "last_user_query_text": "price of milk",
            "last_pos_results": [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "Milk 1L"}],
            "last_selected_product": {"id": "1", "name": "Milk 1L"},
            "last_pos_intent": PRICE_INQUIRY,
            "last_pos_product_ids": ["1"]
        })
        
        # Disable LLM to use deterministic rephraser
        nlp_controller.generation_client = None
        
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
        assert "available" in result["answer"].lower()
        # Should be availability-only (no price for AVAILABILITY_INQUIRY)
        assert "5.50" not in result["answer"]  # Should not show price
    
    @pytest.mark.asyncio
    async def test_english_its_price_followup(self, nlp_controller, mock_request):
        """Test: "its price" follow-up"""
        project_id = "test_project"
        user_id = 123
        
        set_context(project_id, user_id, {
            "last_route": "POS_LIVE",
            "last_data_source": "POS_LIVE",
            "last_pos_query": "milk",
            "last_user_query_text": "milk",
            "last_pos_results": [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}],
            "last_products": [{"id": "1", "name": "Milk 1L"}],
            "last_selected_product": {"id": "1", "name": "Milk 1L"},
            "last_pos_intent": PRODUCT_LOOKUP,
            "last_pos_product_ids": ["1"]
        })
        
        # Disable LLM to use deterministic rephraser
        nlp_controller.generation_client = None
        
        result = await nlp_controller._handle_followup(
            request=mock_request,
            project_id=project_id,
            user_id=user_id,
            text="its price",
            language="en",
            limit=10,
            trace_id="test_trace"
        )
        
        assert result["data_source"] == "POS_LIVE"
        assert "5.50" in result["answer"] or "price" in result["answer"].lower()


class TestFollowupRouting:
    """Test that FOLLOWUP is correctly detected and routed."""
    
    def test_arabic_attached_pronoun_routing(self):
        """Test that "كم سعره" routes to FOLLOWUP when context exists."""
        from nlp.general_router import route_general_intent
        
        # With POS_LIVE context - should route to FOLLOWUP
        intent_with_context = route_general_intent(
            "كم سعره",
            has_context=True,
            last_data_source="POS_LIVE"
        )
        assert intent_with_context == "FOLLOWUP"
    
    def test_english_pronoun_routing(self):
        """Test that "how much is it?" routes to FOLLOWUP with context."""
        from nlp.general_router import route_general_intent
        
        intent = route_general_intent(
            "how much is it?",
            has_context=True,
            last_data_source="POS_LIVE"
        )
        assert intent == "FOLLOWUP"


class TestPOSRephraser:
    """Test POS response rephraser."""
    
    @pytest.mark.asyncio
    async def test_rephraser_price_only_arabic(self):
        """Test rephraser for price-only query in Arabic."""
        from nlp.pos_response_rephraser import rephrase_pos_answer
        
        products = [{"id": "1", "name": "حليب 1 لتر", "price": 5.50, "available": True}]
        
        answer = await rephrase_pos_answer(
            user_text="كم سعر الحليب",
            parsed_intent=PRICE_INQUIRY,
            products=products,
            language="ar",
            total=1,
            llm_client=None  # Use deterministic
        )
        
        assert "سعر" in answer
        assert "5.50" in answer
        assert "متوفر" not in answer  # Should not show availability
    
    @pytest.mark.asyncio
    async def test_rephraser_availability_only_english(self):
        """Test rephraser for availability-only query in English."""
        from nlp.pos_response_rephraser import rephrase_pos_answer
        
        products = [{"id": "1", "name": "Milk 1L", "price": 5.50, "available": True}]
        
        answer = await rephrase_pos_answer(
            user_text="is milk available?",
            parsed_intent=AVAILABILITY_INQUIRY,
            products=products,
            language="en",
            total=1,
            llm_client=None  # Use deterministic
        )
        
        assert "available" in answer.lower()
        assert "5.50" not in answer  # Should not show price
    
    @pytest.mark.asyncio
    async def test_rephraser_multiple_products(self):
        """Test rephraser for multiple products."""
        from nlp.pos_response_rephraser import rephrase_pos_answer
        
        products = [
            {"id": "1", "name": "Milk 1L", "price": 5.50, "available": True},
            {"id": "2", "name": "Milk 2L", "price": 9.00, "available": True}
        ]
        
        answer = await rephrase_pos_answer(
            user_text="milk",
            parsed_intent=PRODUCT_LOOKUP,
            products=products,
            language="en",
            total=2,
            llm_client=None
        )
        
        assert "found" in answer.lower() or "products" in answer.lower()
        assert "choose" in answer.lower() or "select" in answer.lower()
        assert "5.50" in answer
        assert "9.00" in answer
