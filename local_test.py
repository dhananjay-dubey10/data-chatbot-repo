import os
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_google_genai import ChatGoogleGenerativeAI

# 1. Set your Google API Key securely
api_key = os.environ.get("GCP_API_KEY")

print("🔄 Loading dataset...")
df = pd.read_csv("mock_sales.csv")

print("🤖 Connecting to Google Gemini...")
# FIX: Using 'gemini-flash-latest' bypasses the deprecated 1.5 endpoints completely
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0)

print("🧠 Creating LangChain Data Agent...")
# We explicitly use agent_type="tool-calling" to ensure modern LangChain models communicate smoothly
agent = create_pandas_dataframe_agent(
    llm, 
    df, 
    verbose=True, 
    allow_dangerous_code=True,
    agent_type="tool-calling"
)

query = "Which product has the highest total revenue (Price multiplied by UnitsSold)?"

print(f"\n❓ Question: {query}\n")
print("🚀 AI is thinking and executing code...\n")

# Run the agent execution pipeline
response = agent.invoke(query)

print("\n✨ Final Answer from AI:")
# Extract just the clean text output string from the response dictionary
if isinstance(response, dict) and 'output' in response:
    print(response['output'])
else:
    print(response)