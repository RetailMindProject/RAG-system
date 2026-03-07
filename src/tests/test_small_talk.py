"""
Unit tests for small-talk and store-scope detection.
"""
import pytest
from nlp.small_talk_detector import is_small_talk, is_store_scope, classify_general_qa


class TestSmallTalkDetection:
    """Test small-talk detection."""
    
    def test_greetings_english(self):
        """Test English greetings."""
        assert is_small_talk("hello") is True
        assert is_small_talk("hi there") is True
        assert is_small_talk("good morning") is True
        assert is_small_talk("hey") is True
    
    def test_greetings_arabic(self):
        """Test Arabic greetings."""
        assert is_small_talk("مرحبا") is True
        assert is_small_talk("أهلا وسهلا") is True
        assert is_small_talk("السلام عليكم") is True
        assert is_small_talk("صباح الخير") is True
    
    def test_thanks_english(self):
        """Test English thanks."""
        assert is_small_talk("thanks") is True
        assert is_small_talk("thank you") is True
        assert is_small_talk("appreciate it") is True
    
    def test_thanks_arabic(self):
        """Test Arabic thanks."""
        assert is_small_talk("شكرا") is True
        assert is_small_talk("شكرا لك") is True
        assert is_small_talk("مشكور") is True
    
    def test_not_small_talk(self):
        """Test that store questions are not small talk."""
        assert is_small_talk("what is the price of milk?") is False
        assert is_small_talk("where is the store?") is False
        assert is_small_talk("do you have coffee?") is False


class TestStoreScopeDetection:
    """Test store-scope detection."""
    
    def test_store_keywords_english(self):
        """Test English store keywords."""
        assert is_store_scope("what is the price?") is True
        assert is_store_scope("is it available?") is True
        assert is_store_scope("where is the store?") is True
        assert is_store_scope("store hours") is True
        assert is_store_scope("return policy") is True
    
    def test_store_keywords_arabic(self):
        """Test Arabic store keywords."""
        assert is_store_scope("كم السعر؟") is True
        assert is_store_scope("هل متوفر؟") is True
        assert is_store_scope("أين المتجر؟") is True
        assert is_store_scope("ساعات العمل") is True
    
    def test_not_store_scope(self):
        """Test that general questions are not store-scope."""
        assert is_store_scope("what is the capital of France?") is False
        assert is_store_scope("how do I cook pasta?") is False
        assert is_store_scope("tell me a joke") is False


class TestClassification:
    """Test general QA classification."""
    
    def test_classify_small_talk(self):
        """Test classification of small talk."""
        classification, is_allowed = classify_general_qa("hello")
        assert classification == "small_talk"
        assert is_allowed is True
        
        classification, is_allowed = classify_general_qa("شكرا")
        assert classification == "small_talk"
        assert is_allowed is True
    
    def test_classify_store_related(self):
        """Test classification of store-related questions."""
        classification, is_allowed = classify_general_qa("what is the price?")
        assert classification == "store_related"
        assert is_allowed is True
        
        classification, is_allowed = classify_general_qa("أين المتجر؟")
        assert classification == "store_related"
        assert is_allowed is True
    
    def test_classify_out_of_scope(self):
        """Test classification of out-of-scope questions."""
        classification, is_allowed = classify_general_qa("what is the capital of France?")
        assert classification == "out_of_scope"
        assert is_allowed is False
        
        classification, is_allowed = classify_general_qa("how do I cook pasta?")
        assert classification == "out_of_scope"
        assert is_allowed is False
