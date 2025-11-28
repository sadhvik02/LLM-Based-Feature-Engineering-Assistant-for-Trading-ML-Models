"""
Example task descriptions for the feature engineering assistant.

Provides predefined examples that users can select to quickly test
the assistant without typing out their own task description.
"""

EXAMPLE_TASKS = {
    "NIFTY 50 Daily Direction": (
        "Predict next-day direction (up/down) of NIFTY 50 index using daily OHLCV data "
        "from 2015–2024. I have about 10 years of daily candlestick data including open, "
        "high, low, close, and volume. The target is binary: positive return (+1) or "
        "negative return (-1) for the next trading day."
    ),
    "BTC/USDT Intraday 5-Min Returns": (
        "Forecast 5-minute returns for BTC/USDT using intraday candlestick data. "
        "I have 3 years of 5-minute OHLCV bars. I want to predict whether the next "
        "5-minute return will be positive or negative. Should I use technical indicators? "
        "What about microstructure features?"
    ),
    "S&P 500 30-Day Volatility": (
        "Estimate 30-day rolling volatility of S&P 500 using daily close prices and "
        "volume data from 2010–2024. I want to build a regression model to forecast "
        "realized volatility 30 days ahead. What are good features for this?"
    ),
    "EURUSD Hourly Direction": (
        "Classify whether tomorrow's return for EURUSD will be positive or negative using "
        "hourly FX candlestick data (open, high, low, close, volume). I have 5 years of "
        "hourly bars. What features capture both short-term mean reversion and longer-term "
        "trends? Any concerns with overnight gaps?"
    ),
}


def get_example_tasks() -> dict:
    """
    Returns a dictionary of example task descriptions.
    
    Returns:
        dict: Keys are short task names, values are full descriptions.
    """
    return EXAMPLE_TASKS


def get_example_task_names() -> list:
    """
    Returns a list of example task names (keys).
    
    Returns:
        list: Names of available examples.
    """
    return list(EXAMPLE_TASKS.keys())


def get_example_task_by_name(name: str) -> str:
    """
    Retrieves a full example task description by name.
    
    Args:
        name (str): The name of the example task.
    
    Returns:
        str: The full task description, or empty string if not found.
    """
    return EXAMPLE_TASKS.get(name, "")
