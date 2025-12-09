"""
AI Agent Module
LLM-based plotting orchestration
"""

import os
from openai import OpenAI
from .config import OPENAI_API_KEY

class PlottingAgent:
    """AI agent for intelligent plot generation."""
    
    def __init__(self, api_key=None):
        """Initialize plotting agent."""
        self.api_key = api_key or OPENAI_API_KEY
        self.client = OpenAI(api_key=self.api_key)
        
        if self.api_key == 'your-api-key-here':
            print("⚠️  Warning: OPENAI_API_KEY not set.")
