from typing import List
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()


# -----------------------------
# Pydantic Models
# -----------------------------
class TaskAnswer(BaseModel):
    task: str
    answer: str


class Analysis(BaseModel):
    tasks: List[TaskAnswer]


# -----------------------------
# Output Parser
# -----------------------------
parser = JsonOutputParser(pydantic_object=Analysis)


# -----------------------------
# Prompt
# -----------------------------
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are a senior backend engineer specializing in API integrations.

Respond ONLY in valid JSON.

{format_instructions}
"""
    ),
    (
        "user",
        """
Analyze the following issue and give the solution for each task.

Issue:
An API that was previously working has suddenly started returning:

HTTP 403
Message: "Domain not allowed"

Tasks:
1. Explain what an HTTP 403 response means in this context.
2. Determine whether the issue is more likely on the client side or the API provider's side.
3. List all possible reasons why an API that previously worked would suddenly start returning "Domain not allowed."
4. Explain what server-side configuration changes could cause this behavior (domain whitelist, IP whitelist, API key restrictions, account configuration, WAF, proxy changes, etc.).
5. Identify what should be verified on our side before concluding the issue is with the API provider.
6. Suggest the best debugging steps to isolate the root cause.
7. Draft a professional message that can be sent to the API provider requesting them to investigate.

Do not assume our code is incorrect unless there is evidence. Base the analysis on HTTP semantics, API security practices, and common production scenarios.
"""
    )
])


# -----------------------------
# Gemini LLM
# -----------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)


# -----------------------------
# Chain
# -----------------------------
chain = prompt | llm | parser


# -----------------------------
# Invoke
# -----------------------------
response = chain.invoke(
    {
        "format_instructions": parser.get_format_instructions()
    }
)


# -----------------------------
# Output
# -----------------------------
print(response)