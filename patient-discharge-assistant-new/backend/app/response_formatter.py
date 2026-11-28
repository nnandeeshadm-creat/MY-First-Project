"""
User-Friendly Response Formatter
- Cleans up verbose answers
- Detects greetings and returns friendly replies
- Removes boilerplate text
- Adds context-appropriate closing phrases
"""

import re
from typing import Dict, Any


class ResponseFormatter:
    """Format QA responses to be concise and user-friendly."""
    
    GREETING_PATTERNS = {
        "hello": ["Hi there! 👋 How can I help you with the medical document?"],
        "hi": ["Hello! 👋 What would you like to know?"],
        "hey": ["Hey! 😊 Ask me anything about the patient document."],
        "good morning": ["Good morning! ☀️ Let's review the medical information."],
        "good night": ["Good night! 🌙 Sleep well!"],
        "good evening": ["Good evening! 🌆 How can I assist you?"],
        "thanks": ["You're welcome! 😊 Feel free to ask more questions."],
        "thank you": ["Happy to help! 😊 Anything else you'd like to know?"],
        "thankyou": ["Happy to help! 😊 Anything else you'd like to know?"],
    }
    
    CLOSING_PHRASES = {
        "name": "Got it! 👤",
        "age": "Noted! 🎂",
        "gender": "Understood! ⚧",
        "diagnosis": "Clear! 🩺",
        "medication": "Got it! 💊",
        "blood sugar": "Understood! 📊",
        "blood pressure": "Noted! 📈",
        "investigations": "Got it! 🔬",
        "treatment": "Clear! 🏥",
        "discharge": "Understood! 🏠",
        "default": "Got it! ✅"
    }
    
    def format_response(self, query: str, answer: str, confidence: float, method: str) -> Dict[str, Any]:
        """
        Format QA response to be clean and user-friendly.
        
        Args:
            query: original user question
            answer: raw QA answer
            confidence: confidence score
            method: which method produced the answer
        
        Returns:
            Formatted response dict with clean answer and closing phrase
        """
        
        # Check if this is a greeting
        greeting_response = self._check_greeting(query)
        if greeting_response:
            return {
                "answer": greeting_response,
                "confidence": 1.0,
                "method": "greeting",
                "category": "greeting",
                "sources": []
            }
        
        # Clean the answer
        cleaned_answer = self._clean_answer(answer, query)
        
        # If answer is empty after cleaning, it wasn't found
        if not cleaned_answer or "not found" in cleaned_answer.lower() or "not available" in cleaned_answer.lower():
            return {
                "answer": "I couldn't find that information in the document. Try asking differently or check another section.",
                "confidence": 0.2,
                "method": method,
                "category": "not_found",
                "sources": []
            }
        
        # Add closing phrase based on query type
        closing = self._get_closing_phrase(query)
        
        # Format final response
        formatted_answer = f"{cleaned_answer}"
        if closing and confidence > 0.5:
            formatted_answer = f"{closing} {cleaned_answer}"
        
        return {
            "answer": formatted_answer,
            "confidence": confidence,
            "method": method,
            "category": "answer",
            "sources": []
        }
    
    def _check_greeting(self, query: str) -> str:
        """Check if query is a greeting and return friendly response."""
        q_lower = query.lower().strip()
        
        # Remove punctuation for matching
        q_clean = re.sub(r'[?!.,]', '', q_lower)
        
        # Check exact matches
        for greeting_key, responses in self.GREETING_PATTERNS.items():
            if q_clean == greeting_key or greeting_key in q_clean:
                return responses[0]
        
        return None
    
    def _clean_answer(self, answer: str, query: str) -> str:
        """
        Remove boilerplate and extra text from answer.
        Keep only the essential information.
        """
        if not answer:
            return ""
        
        # Remove boilerplate phrases
        boilerplate = [
            r"❓\s*Feel free to ask.*$",
            r"Feel free to ask.*$",
            r"Anything else.*$",
            r"if you have any other questions.*$",
            r"Hope this helps.*$",
            r"Feel free to ask more questions.*$",
            r"###\s*Hope this helps.*$",
        ]
        
        cleaned = answer
        for pattern in boilerplate:
            cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove emoji and extra whitespace
        cleaned = cleaned.strip()
        cleaned = re.sub(r'\s+', ' ', cleaned)
        
        # Remove leading/trailing special characters
        cleaned = cleaned.rstrip('.,;:!? ')
        
        # If answer still contains multiple sentences and looks like it has extra context,
        # try to extract only the most relevant part
        if len(cleaned) > 300:
            # For very long answers, try to get first 2 sentences max
            sentences = re.split(r'(?<=[.!?])\s+', cleaned)
            if sentences:
                cleaned = '. '.join(sentences[:2])
                if not cleaned.endswith('.') and sentences[1]:
                    cleaned += '.'
        
        return cleaned.strip()
    
    def _get_closing_phrase(self, query: str) -> str:
        """Get appropriate closing phrase based on query type."""
        q_lower = query.lower()
        
        # Match query intent
        for intent, phrase in self.CLOSING_PHRASES.items():
            if intent in q_lower and intent != "default":
                return phrase
        
        return self.CLOSING_PHRASES["default"]
    
    def format_structured_response(self, query: str, data: Dict[str, Any]) -> str:
        """Format structured/fallback response data into concise answer."""
        
        answer = data.get("answer", "")
        
        # If answer contains markdown formatting or long text, clean it
        answer = re.sub(r'\*\*', '', answer)  # Remove bold markers
        answer = re.sub(r'###\s*', '', answer)  # Remove headers
        answer = re.sub(r'[\n\r]+', ' ', answer)  # Remove line breaks
        answer = answer.strip()
        
        return answer


# Global instance
_formatter = None


def get_response_formatter() -> ResponseFormatter:
    """Get or create the global response formatter."""
    global _formatter
    if _formatter is None:
        _formatter = ResponseFormatter()
    return _formatter
