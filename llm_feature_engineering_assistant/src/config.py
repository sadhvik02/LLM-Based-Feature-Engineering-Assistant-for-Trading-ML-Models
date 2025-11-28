"""
Configuration module for the feature engineering assistant.

Central place to manage model settings, API parameters, and other constants.
"""

# Gemini model to use
DEFAULT_MODEL = "gemini-2.0-flash"

# Temperature for LLM responses (lower = more deterministic)
DEFAULT_TEMPERATURE = 0.3

# Maximum number of tokens in the response (optional, for future use)
DEFAULT_MAX_TOKENS = 2000


def get_default_model_config() -> dict:
    """
    Returns the default model configuration as a dictionary.
    
    Returns:
        dict: Contains 'model', 'temperature', and 'max_tokens'.
    """
    return {
        "model": DEFAULT_MODEL,
        "temperature": DEFAULT_TEMPERATURE,
        "max_tokens": DEFAULT_MAX_TOKENS,
    }
