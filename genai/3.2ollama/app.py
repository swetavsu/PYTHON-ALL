import os 
from dotenv import load_dotenv


load_dotenv()


#langsmith tracking
os.environ["LANGCHAIN_API_KEY"]=os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"]="true"
os.environ["LANGCHAIN_PROJECT"]="pr-passionate-decoration-39"

from langchain_community.llms import Ollama
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()



#prompt template
prompt=ChatPromptTemplate.from_messages(
    [
    ("system","you are a helpful assistant.please repsond to the question asked"),
    ("user","Question:{question}")
    ]
)

#streamlit framework
st.title("Langchain Demo with Gemma model")
input_text = st.text_input("What do you have in mind?") 


##ollama llama2 model
llm=Ollama(model="gemma:2b")
output_parser=StrOutputParser()
chain=prompt|llm|output_parser

if input_text:
    response=chain.invoke({"question":input_text})
    st.write(response)


