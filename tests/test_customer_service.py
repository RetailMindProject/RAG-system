"""
Tests for Phase-4: Customer Service Assistant with JWT auth and context.
"""
import unittest
from unittest.mock import Mock, AsyncMock, patch, MagicMock
from fastapi import Request, HTTPException
from fastapi.testclient import TestClient
import json


class TestCustomerAuth(unittest.IsolatedAsyncioTestCase):
    """Test customer authentication."""
    
    async def test_missing_authorization_header(self):
        """Test missing Authorization header returns 401."""
        from security.customer_auth import get_customer_identity
        
        mock_request = Mock()
        mock_request.headers = {}
        mock_pos_client = Mock()
        
        with self.assertRaises(HTTPException) as cm:
            await get_customer_identity(mock_request, mock_pos_client)
        
        self.assertEqual(cm.exception.status_code, 401)
    
    async def test_invalid_token(self):
        """Test invalid token returns 401."""
        from security.customer_auth import get_customer_identity
        
        mock_request = Mock()
        mock_request.headers = {"Authorization": "Bearer invalid_token"}
        mock_pos_client = Mock()
        mock_pos_client.introspect_token = AsyncMock(return_value={"valid": False})
        
        with self.assertRaises(HTTPException) as cm:
            await get_customer_identity(mock_request, mock_pos_client)
        
        self.assertEqual(cm.exception.status_code, 401)
    
    async def test_valid_token(self):
        """Test valid token returns identity."""
        from security.customer_auth import get_customer_identity
        
        mock_request = Mock()
        mock_request.headers = {"Authorization": "Bearer valid_token"}
        mock_pos_client = Mock()
        mock_pos_client.introspect_token = AsyncMock(return_value={
            "valid": True,
            "userId": 123,
            "email": "test@example.com",
            "role": "CUSTOMER",
            "firstName": "Test",
            "lastName": "User",
            "expiresAt": "2024-12-31T23:59:59Z"
        })
        
        identity = await get_customer_identity(mock_request, mock_pos_client)
        
        self.assertEqual(identity["userId"], 123)
        self.assertEqual(identity["email"], "test@example.com")
        self.assertEqual(identity["role"], "CUSTOMER")


class TestUserContextStore(unittest.TestCase):
    """Test user context store."""
    
    def setUp(self):
        """Clear context store before each test."""
        from helpers.user_context_store import _context_store
        _context_store.clear()
    
    def test_set_and_get_context(self):
        """Test setting and getting context."""
        from helpers.user_context_store import set_context, get_context
        
        ctx = {
            "last_route": "POS_LIVE",
            "last_pos_query": "milk",
            "last_pos_results": [{"id": "1", "name": "milk", "price": 5.50, "available": True}],
            "last_entities": []
        }
        
        set_context("test_project", 123, ctx)
        retrieved = get_context("test_project", 123)
        
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved["last_route"], "POS_LIVE")
        self.assertEqual(retrieved["last_pos_query"], "milk")
        self.assertEqual(len(retrieved["last_pos_results"]), 1)
    
    def test_context_expires(self):
        """Test context expires after TTL."""
        import time
        from helpers.user_context_store import set_context, get_context, _context_ttl
        
        ctx = {"last_route": "POS_LIVE", "last_pos_query": "milk", "last_pos_results": [], "last_entities": []}
        set_context("test_project", 123, ctx)
        
        # Manually expire by modifying cache
        from helpers.user_context_store import _context_store
        key = ("test_project", 123)
        if key in _context_store:
            ctx_dict, _ = _context_store[key]
            _context_store[key] = (ctx_dict, time.time() - 1)  # Expired
        
        retrieved = get_context("test_project", 123)
        self.assertIsNone(retrieved)


class TestGeneralRouter(unittest.TestCase):
    """Test general intent router."""
    
    def test_route_pos_live(self):
        """Test POS_LIVE routing."""
        from nlp.general_router import route_general_intent
        
        self.assertEqual(route_general_intent("price of milk"), "POS_LIVE")
        self.assertEqual(route_general_intent("كم سعر حليب"), "POS_LIVE")
        self.assertEqual(route_general_intent("is milk available"), "POS_LIVE")
    
    def test_route_rag_docs(self):
        """Test RAG_DOCS routing."""
        from nlp.general_router import route_general_intent
        
        self.assertEqual(route_general_intent("store hours"), "RAG_DOCS")
        self.assertEqual(route_general_intent("return policy"), "RAG_DOCS")
        self.assertEqual(route_general_intent("ساعات المتجر"), "RAG_DOCS")
    
    def test_route_followup(self):
        """Test FOLLOWUP routing."""
        from nlp.general_router import route_general_intent
        
        self.assertEqual(route_general_intent("is it available?"), "FOLLOWUP")
        self.assertEqual(route_general_intent("هل هي متوفرة؟"), "FOLLOWUP")
        self.assertEqual(route_general_intent("how about those?"), "FOLLOWUP")
    
    def test_route_general_qa(self):
        """Test GENERAL_QA routing."""
        from nlp.general_router import route_general_intent
        
        self.assertEqual(route_general_intent("I have a cracked phone screen"), "GENERAL_QA")
        self.assertEqual(route_general_intent("لدي كسر في شاشة هاتفي"), "GENERAL_QA")


class TestGeneralQA(unittest.IsolatedAsyncioTestCase):
    """Test general QA responder."""
    
    async def test_answer_general_question(self):
        """Test general question answering."""
        from nlp.general_qa import answer_general_question
        
        mock_llm_client = Mock()
        mock_llm_client.enums = Mock()
        mock_llm_client.enums.SYSTEM = Mock(value="system")
        mock_llm_client.construct_prompt = Mock(return_value={"role": "system", "content": "test"})
        mock_llm_client.generate_text = Mock(return_value="You can try replacing the screen or visiting a repair shop.")
        
        result = await answer_general_question(
            user_text="I have a cracked phone screen",
            lang="en",
            llm_client=mock_llm_client,
            trace_id="test123"
        )
        
        self.assertIn("cracked phone screen", result.lower() or "")
        self.assertIn("note", result.lower() or "")
        self.assertIn("store assistant", result.lower() or "")


if __name__ == '__main__':
    unittest.main()

