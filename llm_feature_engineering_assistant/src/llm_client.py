"""
LLM client module for interacting with the Gemini API.

Wraps the Google Generative AI SDK to provide a simple interface
for calling the Gemini model with system and user prompts.
"""

import os
import sys
from pathlib import Path
import google.generativeai as genai
from dotenv import load_dotenv

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from config import DEFAULT_MODEL, DEFAULT_TEMPERATURE


# Load environment variables from .env file
load_dotenv()

# Configure the Gemini API with the API key from environment
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError(
        "GEMINI_API_KEY environment variable not set. "
        "Please copy .env.example to .env and add your API key."
    )

genai.configure(api_key=api_key)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """
    Calls the Gemini model with the given system and user prompts.
    
    Args:
        system_prompt (str): System instructions for the model behavior.
        user_prompt (str): The user's input/question.
    
    Returns:
        str: The model's text response.
    
    Raises:
        ValueError: If the API response is empty or invalid.
    """
    try:
        # Initialize the generative model
        model = genai.GenerativeModel(
            DEFAULT_MODEL,
            system_instruction=system_prompt,
        )
        
        # Generate content using the user prompt
        response = model.generate_content(
            user_prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=DEFAULT_TEMPERATURE,
            ),
        )
        
        # Extract and return text from response
        if response.candidates and response.candidates[0].content.parts:
            return response.text
        else:
            raise ValueError("Empty response from Gemini API")
            
    except Exception as e:
        print(f"Error calling Gemini API: {e}")
        raise
