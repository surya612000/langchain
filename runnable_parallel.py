from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda
from pydantic import BaseModel
from typing import List
from collections import defaultdict


load_dotenv()

def Upper(data):
    return {
        key.upper(): value
        for key, value in data.items()
    }
        

k=RunnableLambda(Upper)

class Analysis(BaseModel):
    technology: str
    advantages: List[str]




parser = JsonOutputParser(pydantic_object=Analysis)

prompt1=PromptTemplate(
    template= "How much future does {technology} technology have?,format_instructions: {format_instructions}",
    input_variables=["technology"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

Prompt2=PromptTemplate(
    template= "What are the advantages of {technology2} technology?,format_instructions: {format_instructions}",
    input_variables=["technology2"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

prompt3=PromptTemplate(
    template= """By comparison

        Technology 1:
        {chain1}

        Technology 2:
        {chain2}

        Which technology is better in the coming years? {format_instructions}""",
    input_variables=["chain1", "chain2"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

model = model = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.2
)



runnable = RunnableParallel({
    "chain1": prompt1 | model | parser,
    "chain2": Prompt2 | model | parser
})


final = runnable|prompt3|model|parser|k






f=final.invoke({"technology": "AI","technology2": "Cyber Security"})



print(f)
