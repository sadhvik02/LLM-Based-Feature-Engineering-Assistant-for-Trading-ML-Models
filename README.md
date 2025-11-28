# LLM-Based Feature Engineering Assistant for Trading ML Models

## Overview

This project is an intelligent assistant powered by **Google's Gemini API** that accelerates feature engineering for quantitative machine learning workflows.

When you describe a financial ML prediction task in natural language, the system automatically:

- **Suggests useful engineered features** (momentum, volatility, trend indicators, volume-based metrics, etc.)
- **Warns about data leakage risks** (e.g., using future prices as input features)
- **Identifies overfitting concerns** specific to your task and data
- **Recommends suitable ML model types** (Random Forest, XGBoost, LSTM, etc.)
- **Generates working Python code snippets** using pandas and NumPy to create each feature

The assistant is designed to save time during the exploratory phase of building trading ML systems. It provides intelligent suggestions without training models or running backtests—you maintain full control over the actual ML pipeline.

## Features

- 🤖 **Gemini-powered suggestions** – Uses Google's latest generative AI model
- 📊 **OHLCV data focus** – Understands financial time series formats
- ⚠️ **Risk detection** – Automatically flags data leakage and overfitting pitfalls
- 💾 **Code generation** – Produces ready-to-use pandas/NumPy snippets
- 🎯 **Model recommendations** – Suggests ML algorithms suited to your task
- 🖥️ **Streamlit UI** – Simple, interactive web interface
- 🔒 **Secure API handling** – Environment-based configuration (no hardcoded keys)

## Tech Stack

- **Python 3.10+** – Core language
- **Streamlit** – Interactive web UI
- **google-generativeai** – Gemini API client
- **pandas & NumPy** – Data manipulation and numerical computing
- **python-dotenv** – Environment variable management

## Setup Instructions

### 1. Clone or Download the Project

```bash
cd /path/to/llm_feature_engineering_assistant
```

### 2. Create a Virtual Environment

**macOS/Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key

1. Copy `.env.example` to `.env`:

   ```bash
   cp .env.example .env
   ```

2. Get your API key from [Google AI Studio](https://aistudio.google.com/apikey)

3. Add your API key to `.env`:
   ```
   GEMINI_API_KEY=your_actual_api_key_here
   ```

### 5. Run the Streamlit App

```bash
streamlit run src/app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage Example

### Scenario: Predicting NIFTY 50 Daily Direction

**Input:**

```
Predict next-day direction (up/down) of NIFTY 50 index using daily OHLCV data
from 2015–2024. I have about 10 years of daily candlestick data including open,
high, low, close, and volume. The target is binary: positive return (+1) or
negative return (-1) for the next trading day.
```

**Output (Example):**

```json
{
  "features": [
    {
      "name": "5_day_return",
      "description": "5-day log return of closing price captures short-term momentum",
      "code": "df['ret_5'] = np.log(df['close'] / df['close'].shift(5))"
    },
    {
      "name": "rsi_14",
      "description": "14-period Relative Strength Index indicates overbought/oversold conditions",
      "code": "delta = df['close'].diff()\ngain = (delta.where(delta > 0, 0)).rolling(window=14).mean()\nloss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()\nrs = gain / loss\ndf['rsi_14'] = 100 - (100 / (1 + rs))"
    }
  ],
  "leakage_warnings": [
    "Do not use tomorrow's OHLC data to predict tomorrow's direction",
    "Ensure proper forward-filling when handling missing data to avoid lookahead bias"
  ],
  "overfitting_risks": [
    "With many correlated momentum indicators, you may overfit to recent market regimes",
    "Time series data has autocorrelation; standard cross-validation splits may leak information"
  ],
  "recommended_models": [
    "LogisticRegression",
    "RandomForestClassifier",
    "XGBoost",
    "LightGBM"
  ],
  "feature_importance_notes": "Start with simple features like returns and RSI. Add volume-based features if you suspect volume drives direction."
}
```

## Project Structure

```
llm_feature_engineering_assistant/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── .env.example              # Example environment variables
│
└── src/
    ├── __init__.py           # Package marker
    ├── app.py                # Streamlit UI
    ├── config.py             # Configuration constants
    ├── llm_client.py         # Gemini API wrapper
    ├── prompts.py            # Prompt templates
    ├── feature_suggester.py  # Core feature suggestion logic
    └── examples.py           # Predefined example tasks
```

## Module Descriptions

- **app.py** – Main Streamlit interface. Manages user input, calls the suggester, and displays results.
- **llm_client.py** – Wrapper around the Gemini API. Centralizes all LLM calls for easy model swapping.
- **config.py** – Stores constants like model name, temperature, and max tokens.
- **prompts.py** – Defines system and user prompts sent to the LLM.
- **feature_suggester.py** – Orchestrates the suggestion pipeline: calls LLM, parses JSON, handles errors.
- **examples.py** – Predefined task examples for quick testing and user guidance.

## Example Tasks

The app includes four pre-loaded examples:

1. **NIFTY 50 Daily Direction** – Binary classification with 10 years of daily data
2. **BTC/USDT Intraday 5-Min Returns** – Intraday crypto forecasting
3. **S&P 500 30-Day Volatility** – Volatility regression task
4. **EURUSD Hourly Direction** – FX pair classification with hourly bars

Select any example from the sidebar to test the assistant instantly.

## Tips & Best Practices

### Writing Good Task Descriptions

Include:

- **Data**: What market/asset? OHLCV, intraday, daily, weekly?
- **Target**: What are you predicting? Direction? Magnitude? Volatility?
- **Time horizon**: Next 5 minutes? Next day? Next month?
- **Historical data**: How much historical data do you have?
- **Concerns**: Any specific worries about leakage or overfitting?

### Using Generated Features

1. Copy the code snippets into your feature engineering pipeline
2. Validate that each feature makes sense for your asset class
3. Check for missing data and NaN handling
4. Perform correlation analysis to avoid multicollinearity
5. Use the leakage warnings to design proper train/test splits

### Model Selection

- Start simple: LogisticRegression or Random Forest for binary/multiclass
- Tree-based models (XGBoost, LightGBM) often work well for financial data
- Deep learning (LSTM, Transformer) for high-frequency or multivariate tasks
- Always validate on out-of-sample data; financial data is non-stationary

## Troubleshooting

### "GEMINI_API_KEY environment variable not set"

- Ensure `.env` file exists in the project root
- Check that you've added your actual API key (not placeholder text)
- Verify the file is not named `.env.local` or something else

### "Empty response from Gemini API"

- Check your internet connection
- Verify your API key is valid at [Google AI Studio](https://aistudio.google.com/)
- Try again; there may be temporary API issues

### JSON parsing error

- The LLM may occasionally return text outside the JSON. This is handled gracefully.
- Check the terminal output for debug info
- Try rephrasing your task description

### Slow response time

- Gemini API calls typically take 2-10 seconds
- Network speed and API load affect latency
- Use the spinner as a cue that the model is working

## License

This project is provided as-is for educational and research purposes.

## Support & Contribution

For issues, improvements, or feature requests, feel free to extend this project. Key areas for extension:

- Add support for other LLMs (OpenAI, Anthropic, etc.)
- Save feature suggestions to a database
- Export suggestions to a Jupyter notebook
- Add backtesting functionality
- Integrate with a live trading API

---

**Built with ❤️ for quantitative traders and ML engineers**
