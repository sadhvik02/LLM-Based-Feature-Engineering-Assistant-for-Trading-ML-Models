"""
Prompt templates for the feature engineering assistant.

Defines system and user prompts used when calling the Gemini model
to generate feature suggestions and ML insights.
"""


def build_feature_suggestion_prompt(task_description: str) -> tuple[str, str]:
    """
    Builds the system and user prompts for feature suggestion.
    
    Args:
        task_description (str): Natural language description of the ML task.
    
    Returns:
        tuple[str, str]: (system_prompt, user_prompt)
    """
    
    system_prompt = """You are an expert quantitative analyst and machine learning engineer specializing in 
financial time series and algorithmic trading. Your role is to suggest useful engineered features 
for trading and financial ML models.

When given a task description, you must:
1. Suggest a comprehensive list of useful engineered features with name, description, and pandas/numpy code snippet.
2. Identify potential data leakage risks (e.g., using future information as features).
3. List overfitting risks that are common with this type of task and data.
4. Recommend suitable ML model types (e.g., LogisticRegression, RandomForestClassifier, XGBoost, LSTM, Transformer).
5. Optionally rank features by importance or suggest which to try first.

You MUST respond in valid JSON format with this exact structure:
{
  "features": [
    {
      "name": "feature_name",
      "description": "Brief description of what the feature captures",
      "code": "df['column'] = ... (valid pandas/numpy code snippet)"
    }
  ],
  "leakage_warnings": [
    "Warning 1 about potential data leakage",
    "Warning 2 about potential data leakage"
  ],
  "overfitting_risks": [
    "Risk 1",
    "Risk 2"
  ],
  "recommended_models": [
    "Model1",
    "Model2"
  ],
  "feature_importance_notes": "Optional notes on which features to prioritize"
}

Ensure all code snippets are syntactically valid and use standard pandas/numpy conventions.
Assume the DataFrame has columns like 'open', 'high', 'low', 'close', 'volume' for OHLCV data."""
    
    user_prompt = f"""Please analyze the following trading ML task and provide feature engineering suggestions:

TASK DESCRIPTION:
{task_description}

Generate feature suggestions, warnings, and model recommendations in the JSON format specified."""
    
    return system_prompt, user_prompt
