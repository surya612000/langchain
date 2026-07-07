from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

from pydantic import BaseModel
from typing import List

load_dotenv()


class Product(BaseModel):
    product_name: str
    specifications: List[str]


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
)

parser = JsonOutputParser(pydantic_object=Product)

loader = WebBaseLoader(
    "https://www.flipkart.com/sony-bravia-2-ii-108-cm-43-inch-ultra-hd-4k-led-smart-google-tv/p/itm7250dd4c0839d?pid=TVSHBYPVRKUVGNGM&lid=LSTTVSHBYPVRKUVGNGMIOFD8Z&marketplace=FLIPKART&q=sony+bravia+43+4k&store=ckf%2Fczl&srno=s_1_1&otracker=AS_QueryStore_OrganicAutoSuggest_2_12_sc_na_na&otracker1=AS_QueryStore_OrganicAutoSuggest_2_12_sc_na_na&fm=organic&iid=aab6c6fd-07c3-4bd2-9125-42195974da31.TVSHBYPVRKUVGNGM.SEARCH&ppt=None&ppn=None&ssid=k9k5qsc0tc0000001783404226472&qH=eb21a5e00b5bf1e1&ov_redirect=true"
)

docs = loader.load()

prompt = PromptTemplate(
    template="""
Read the following webpage.

{content}

Extract:
- Product name
- Product specifications

{format_instructions}
""",
    input_variables=["content"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

chain = prompt | llm | parser

response = chain.invoke({
    "content": docs[0].page_content
})

print(response)