from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

print("Step 1")

load_dotenv()

print("Step 2")

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

print("Step 3")

response = llm.invoke("Who is Dhoni?")

print("Step 4")

print(response.content)