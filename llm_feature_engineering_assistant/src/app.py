"""
Streamlit application for the LLM-Based Feature Engineering Assistant.

Provides a web UI for users to describe trading ML tasks and receive
feature engineering suggestions, warnings, and code snippets from Gemini.
"""

import sys
from pathlib import Path

import streamlit as st

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from feature_suggester import suggest_features_for_task
from examples import get_example_task_names, get_example_task_by_name


def main():
    """Main Streamlit application."""
    
    # Page configuration
    st.set_page_config(
        page_title="Feature Engineering Assistant",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Title
    st.title("📊 LLM-Based Feature Engineering Assistant for Trading ML Models")
    st.markdown(
        "Powered by **Gemini API** — Get intelligent feature suggestions for your trading ML tasks"
    )
    st.divider()
    
    # Sidebar setup
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Example selector
        example_names = get_example_task_names()
        selected_example = st.selectbox(
            "Choose an example task:",
            options=example_names,
            index=0
        )
        
        # Get the example task description
        example_description = get_example_task_by_name(selected_example)
        
        st.markdown("---")
        st.markdown(
            "Or enter your own task description in the main area →"
        )
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📝 Task Description")
        st.markdown(
            "Describe your financial ML prediction task in natural language. "
            "Include details about the data, target, and any specific concerns."
        )
        
        # Text area for custom task description
        custom_task = st.text_area(
            "Enter your task description (or use the example from the sidebar):",
            height=150,
            placeholder="e.g., Predict next-day returns for NIFTY using daily OHLCV data..."
        )
    
    with col2:
        st.subheader("📋 About")
        st.markdown(
            """
This tool helps you:
- **Discover** useful engineered features
- **Identify** data leakage & overfitting risks  
- **Generate** pandas code snippets
- **Recommend** suitable ML models

✨ Powered by Gemini
"""
        )
    
    st.divider()
    
    # Button to generate suggestions
    col_btn1, col_btn2 = st.columns([1, 4])
    
    with col_btn1:
        generate_btn = st.button(
            "🚀 Generate Suggestions",
            type="primary",
            use_container_width=True
        )
    
    # Determine which description to use
    task_to_analyze = custom_task.strip() if custom_task.strip() else example_description
    
    # Generate and display results
    if generate_btn:
        if not task_to_analyze:
            st.error("⚠️ Please enter or select a task description.")
        else:
            with st.spinner("🤔 Calling Gemini model... this may take a moment"):
                result = suggest_features_for_task(task_to_analyze)
            
            # Check for errors
            if "error" in result and result["error"]:
                st.error(f"❌ Error: {result['error']}")
            else:
                # Display the task that was analyzed
                with st.expander("📌 Task Analyzed", expanded=False):
                    st.write(task_to_analyze)
                
                st.divider()
                
                # Features section
                if result.get("features"):
                    st.subheader("✨ Suggested Features")
                    
                    for i, feature in enumerate(result["features"], 1):
                        with st.expander(
                            f"🔹 {feature.get('name', f'Feature {i}')}",
                            expanded=(i == 1)  # Expand first feature by default
                        ):
                            st.markdown(f"**Description:** {feature.get('description', 'N/A')}")
                            
                            # Display code snippet
                            code_snippet = feature.get('code', '')
                            if code_snippet:
                                st.markdown("**Python Code:**")
                                st.code(code_snippet, language="python")
                            else:
                                st.info("No code snippet provided")
                else:
                    st.info("No features generated.")
                
                st.divider()
                
                # Warnings section
                col1, col2 = st.columns(2)
                
                with col1:
                    if result.get("leakage_warnings"):
                        st.subheader("⚠️ Data Leakage Warnings")
                        for warning in result["leakage_warnings"]:
                            st.warning(warning, icon="🚨")
                    else:
                        st.info("No leakage warnings identified.")
                
                with col2:
                    if result.get("overfitting_risks"):
                        st.subheader("⚠️ Overfitting Risks")
                        for risk in result["overfitting_risks"]:
                            st.warning(risk, icon="📈")
                    else:
                        st.info("No overfitting risks identified.")
                
                st.divider()
                
                # Recommended models
                if result.get("recommended_models"):
                    st.subheader("🤖 Recommended ML Models")
                    models = result["recommended_models"]
                    
                    # Display as styled badges
                    cols = st.columns(len(models))
                    for col, model in zip(cols, models):
                        with col:
                            st.markdown(
                                f'<div style="background-color: #4CAF50; color: white; '
                                f'padding: 8px 12px; border-radius: 5px; text-align: center;">'
                                f'<b>{model}</b></div>',
                                unsafe_allow_html=True
                            )
                else:
                    st.info("No models recommended.")
                
                # Feature importance notes
                if result.get("feature_importance_notes"):
                    st.divider()
                    st.subheader("💡 Feature Importance Notes")
                    st.markdown(result["feature_importance_notes"])


if __name__ == "__main__":
    main()
