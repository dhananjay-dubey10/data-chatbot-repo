import os
from dotenv import load_dotenv
import streamlit as st
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Load local .env file automatically if it exists
load_dotenv()

st.set_page_config(page_title="AI Data Chatbot", page_icon="📊", layout="wide")
st.title("📊 Intelligent AI Data Chatbot")
st.write("Upload any CSV dataset, visualize columns dynamically, and ask questions in plain English!")

# 2. Check if the key is already set in the background system
env_key = os.environ.get("GOOGLE_API_KEY")

# --- CLEAN & MINIMALIST SIDEBAR ---
with st.sidebar:
    st.title("⚙️ Settings")
    st.divider()
    
    # Minimalist API Configuration
    if env_key:
        st.markdown("🔒 **API Status:** `Connected`")
        target_key = env_key
    else:
        target_key = st.text_input("Gemini API Key:", type="password", placeholder="AIzaSy...")
        if target_key:
            os.environ["GOOGLE_API_KEY"] = target_key
            
    st.divider()
    
    # Clean, discrete interactive help button at the bottom
    with st.popover("ℹ️ How to Use This App"):
        st.markdown("""
        ### 📋 Quick Start Guide
        1. **Upload** any `.csv` file using the main uploader.
        2. **Explore** data previews and automated metrics inside the tabs.
        3. **Build** custom visualizations instantly using the chart builder dropdowns.
        4. **Chat** naturally with your data by typing queries in the prompt bar at the bottom.
        """)

# File Upload Section - Fully Generic
uploaded_file = st.file_uploader("Choose a CSV file to analyze", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.success("✅ Dataset loaded successfully!")
    
    tab1, tab2 = st.tabs(["👀 Data Preview", "📊 Dynamic Visualizations & Stats"])
    
    with tab1:
        st.write("### 📋 Sample Data Preview (Top 10 Rows)")
        st.dataframe(df.head(10), use_container_width=True)
        
    with tab2:
        st.write("### 📈 Numerical Summary Descriptive Statistics")
        st.write(df.describe())
        
        st.divider()
        st.write("### 📊 Interactive Chart Builder")
        st.write("Build a custom visualization based on your uploaded CSV columns:")
        
        # Extract columns dynamically from whatever CSV is uploaded
        all_columns = df.columns.tolist()
        
        # Filter numerical columns to give smart defaults for the Y-axis
        numerical_columns = df.select_dtypes(include=['number']).columns.tolist()
        default_y_options = numerical_columns if numerical_columns else all_columns
        
        # Interactive axis selectors
        col1, col2, col3 = st.columns(3)
        with col1:
            x_axis = st.selectbox("Select X-Axis (Categories/Labels):", all_columns, index=0)
        with col2:
            y_axis = st.selectbox("Select Y-Axis (Values):", default_y_options, index=0 if default_y_options else 0)
        with col3:
            chart_type = st.selectbox("Select Chart Type:", ["Bar Chart", "Line Chart", "Area Chart"])
            
        # Render the selected chart dynamically
        if x_axis and y_axis:
            try:
                if chart_type == "Bar Chart":
                    st.bar_chart(data=df, x=x_axis, y=y_axis, use_container_width=True)
                elif chart_type == "Line Chart":
                    st.line_chart(data=df, x=x_axis, y=y_axis, use_container_width=True)
                elif chart_type == "Area Chart":
                    st.area_chart(data=df, x=x_axis, y=y_axis, use_container_width=True)
            except Exception as chart_error:
                st.error(f"Could not render chart with selected columns: {chart_error}")
        
    st.divider()
    
    # Conversational Agent AI Section
    st.subheader("💬 Ask Questions About Your Data")
    user_query = st.text_input("Ask a question about any columns, correlations, or summaries in this dataset:", 
                               placeholder="e.g., Which item has the maximum value?")
    
    if st.button("🚀 Run AI Analysis"):
        if not target_key:
            st.error("❌ Missing API Key! Please enter it or configure a .env file.")
        elif not user_query.strip():
            st.warning("⚠️ Please provide a valid question.")
        else:
            with st.spinner("🧠 AI is executing analytics code behind the scenes..."):
                try:
                    llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)
                    agent = create_pandas_dataframe_agent(
                        llm, df, verbose=True, allow_dangerous_code=True, agent_type="tool-calling"
                    )
                    response = agent.invoke(user_query)
                    
                    # Clean output formatting
                    if isinstance(response, dict) and 'output' in response:
                        raw_output = response['output']
                    else:
                        raw_output = response
                        
                    if isinstance(raw_output, list) and len(raw_output) > 0 and isinstance(raw_output[0], dict) and 'text' in raw_output[0]:
                        final_clean_text = raw_output[0]['text']
                    else:
                        final_clean_text = str(raw_output)
                    
                    st.markdown("### ✨ AI Analysis Result")
                    st.info(final_clean_text)
                    
                except Exception as e:
                    st.error(f"An error occurred: {str(e)}")
else:
    st.info("💡 Please upload any CSV file to start exploring your custom data pipelines.")