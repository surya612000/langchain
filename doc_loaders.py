from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import TextLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)

parser = StrOutputParser()

loader = TextLoader("./cricketer.txt")
docs = loader.load()

prompt = PromptTemplate(
    template="""
    This file contains the following information:

    {text}

    Answer:
    1. Which person is this?
    2. What is he famous for?
    """,
    input_variables=["text"],
)

chain = prompt | llm | parser

response = chain.invoke({
    "text": docs[0].page_content
})

print(response)