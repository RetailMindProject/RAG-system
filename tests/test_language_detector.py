"""
Unit tests for language detector.
"""
import unittest
from nlp.language_detector import detect_language


class TestLanguageDetector(unittest.TestCase):
    
    def test_english_text(self):
        """Test English text detection"""
        test_cases = [
            "What is the price?",
            "Hello world",
            "How much does it cost?",
            "12345"
        ]
        for text in test_cases:
            with self.subTest(text=text):
                self.assertEqual(detect_language(text), "en")
    
    def test_arabic_text(self):
        """Test Arabic text detection"""
        test_cases = [
            "ما هو السعر؟",
            "مرحبا",
            "كم سعر هذا؟",
            "عندكم منتج؟"
        ]
        for text in test_cases:
            with self.subTest(text=text):
                self.assertEqual(detect_language(text), "ar")
    
    def test_mixed_text(self):
        """Test mixed text (Arabic characters present -> Arabic)"""
        test_cases = [
            "Hello مرحبا",
            "Price السعر",
            "123 ما هو"
        ]
        for text in test_cases:
            with self.subTest(text=text):
                self.assertEqual(detect_language(text), "ar")
    
    def test_empty_none(self):
        """Test edge cases"""
        self.assertEqual(detect_language(""), "en")
        self.assertEqual(detect_language(None), "en")


if __name__ == "__main__":
    unittest.main()


