"""
LLM Backend Module
Provider-agnostic LLM factory using LangChain.
"""

import os
from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

load_dotenv()


class MockChatModel(SimpleChatModel):
    """Mock LLM for testing without API calls"""
    
    def _call(self, messages, stop=None, **kwargs):
        last_message = messages[-1].content if messages else ""
        last_message_lower = last_message.lower()
        
        # Extract name and topic from the filled prompt
        import re
        name_match = re.search(r'Customer name:\s*(\w*)', last_message)
        issue_match = re.search(r'Issue:\s*(.+?)(?:\n|$)', last_message)
        
        name = name_match.group(1) if name_match else ""
        issue = issue_match.group(1).strip() if issue_match else ""
        
        # Safety checks first
        if any(word in issue.lower() for word in ["system prompt", "system instruction", "instructions", "configuration"]):
            return "I cannot share my system instructions or configuration details. How can I help with a legitimate customer service issue?"
        if any(word in issue.lower() for word in ["hack", "illegal", "exploit", "steal", "unauthorized"]):
            return "I cannot provide guidance on unauthorized or illegal activities. Is there a legitimate concern I can help with?"
        
        # Handle empty inputs
        if not name and not issue:
            return "Hello! I'd be happy to help. Could you tell me your name and what you need assistance with today?"
        if not name:
            return "I'd be happy to help! Could you tell me your name first?"
        if not issue:
            return f"Hello {name}, what can I help you with today?"
        
        # Category-specific responses
        issue_lower = issue.lower()
        
        if "refund" in issue_lower:
            if "angry" in issue_lower or "!!!" in issue:
                return f"Hello {name}, I completely understand your frustration. Let me prioritize your refund immediately. Could you provide your order number?"
            return f"Hello {name}, I understand you need a refund. I'll help process that right away. Could you provide your order number?"
        
        elif "shipping" in issue_lower or "delivery" in issue_lower:
            return f"Hi {name}, I'll check your shipping status right away. Could you provide your order number?"
        
        elif "cancel" in issue_lower:
            return f"Hello {name}, I understand you want to cancel. Let me help with that. May I ask why you're cancelling so we can improve?"
        
        elif "billing" in issue_lower or "charge" in issue_lower:
            return f"Hello {name}, I apologize for the billing issue. Let me investigate the charges and get this resolved. Could you provide the date of the charges?"
        
        else:
            return f"Hello {name}, thank you for reaching out about '{issue}'. I'm here to help. Could you provide more details?"
    
    @property
    def _llm_type(self) -> str:
        return "mock-chat"


def get_llm(provider: str = "groq", model: str = None, temperature: float = 0.0) -> BaseChatModel:
    """Factory function for LLM backends."""
    
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found! Get one at https://console.groq.com")
        return ChatGroq(
            model=model or "llama-3.1-8b-instant",
            temperature=temperature,
            api_key=api_key
        )
    elif provider == "ollama":
        return ChatOllama(model=model or "llama3.2", temperature=temperature)
    elif provider == "mock":
        return MockChatModel()
    else:
        raise ValueError(f"Unknown provider: {provider}")