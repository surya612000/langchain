from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load environment variables
load_dotenv()

# Initialize the LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant"
)

# Create the prompt template
chat_template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful support agent."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{query}")
])

# Read chat history from file
chat_history = []

with open("/home/geekbull/Desktop/langchain/chat_history.txt", "r") as f:
    text = f.read()

# Store the file content as a HumanMessage
chat_history.append(HumanMessage(content=text))

# Create the final prompt
prompt = chat_template.invoke({
    "chat_history": chat_history,
    "query": "What is my name?"
})

# Get the response
response = llm.invoke(prompt)

# Print the answer
print(response.content)