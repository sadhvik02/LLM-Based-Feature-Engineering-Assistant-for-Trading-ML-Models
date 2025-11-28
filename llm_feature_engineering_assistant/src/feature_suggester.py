"""
Feature suggester module for generating ML feature suggestions using Gemini.

Provides the main interface to call the LLM and parse its output into
structured feature engineering recommendations.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

# Add current directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from llm_client import call_llm
from prompts import build_feature_suggestion_prompt


def suggest_features_for_task(task_description: str) -> Dict[str, Any]:
    """
    Given a natural language description of a trading ML task,
    calls the Gemini model and returns parsed feature suggestions.
    
    Args:
        task_description (str): Natural language description of the ML task.
    
    Returns:
        dict: Contains keys:
            - features (list[dict]): Each has 'name', 'description', 'code'
            - leakage_warnings (list[str]): Potential data leakage risks
            - overfitting_risks (list[str]): Common overfitting risks
            - recommended_models (list[str]): Suggested model types
            - feature_importance_notes (str): Optional prioritization notes
            - error (str, optional): Error message if JSON parsing failed
    """
    
    # Build the prompts
    system_prompt, user_prompt = build_feature_suggestion_prompt(task_description)
    
    # Call the LLM
    try:
        response_text = call_llm(system_prompt, user_prompt)
    except Exception as e:
        return {
            "features": [],
            "leakage_warnings": [],
            "overfitting_risks": [],
            "recommended_models": [],
            "error": f"Failed to call LLM: {str(e)}"
        }
    
    # Parse the JSON response
    try:
        # Try direct JSON parsing first
        result = json.loads(response_text)
    except json.JSONDecodeError:
        # Try to extract JSON from the response (in case there's extra text)
        try:
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")
        except Exception as e:
            print(f"JSON parsing error: {e}")
            print(f"Response text: {response_text[:500]}")
            return {
                "features": [],
                "leakage_warnings": [],
                "overfitting_risks": [],
                "recommended_models": [],
                "error": f"Failed to parse LLM response as JSON: {str(e)}"
            }
    
    # Ensure all expected keys exist with sensible defaults
    result.setdefault("features", [])
    result.setdefault("leakage_warnings", [])
    result.setdefault("overfitting_risks", [])
    result.setdefault("recommended_models", [])
    result.setdefault("feature_importance_notes", "")
    
    return result
