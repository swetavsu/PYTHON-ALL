import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain,LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from dotenv import load_dotenv
from langchain.callbacks import StreamlitCallbackHandler

## Set up the streamlit app
st.set_page_config(page_title="Text to math problem solver and data search assistant")
st.title("Text to math solver using google gemma 2")

groq_api_key=st.sidebar.text_input(label="Groq API Key",type="password")

if not groq_api_key:
    st.info("Please add your groq API key to continue")
    st.stop()

llm=ChatGroq(model="gemma2-9b-it",groq_api_key=groq_api_key)

#initialize the tools
wikipedia_wrapper=WikipediaAPIWrapper()
wikipedia_tool=Tool(
    name="Wikipedia",
    func=wikipedia_wrapper.run,
    description="A tool for searching the internet to find the various information on the topics mentioned"
)

#intialize ethe math tool
math_chain=LLMMathChain.from_llm(llm=llm)
calculator=Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tool for math related questions.  pnly input mathematical function"
)

prompt="""
You are a agent tasked for solving user mathematical question. Logically arrive at the 
solution and display it point wise for the question given below
Question:{question}
Answer:
"""

prompt_template=PromptTemplate(
    input_variables=["question"],
    template=prompt
)

#conbine all the tools into chain
chain=LLMMathChain.from_llm(llm=llm,prompt=prompt_template)
reasoning_tool=Tool(
    name="Reasoning Tool",
    func=chain.run,
    description="A function for answering logic based questions"
)

#initilaize the agents
assistant_agent=initialize_agent(
    tools=[wikipedia_tool,calculator,reasoning_tool],
    llm=llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

if "messages" not in st.session_state:
    st.session_state["messages"]=[
        {"role":"assistant","content":"Hi, I am a math chatbot who can answer all your questions"}
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg['content'])


##fucntion to generate teh response
def generate_response(question):
    response=assistant_agent.invoke({'input':question})
    return response

#LETs start the interaction
question=st.text_area("Enter your question:","I have 5 bananas and 7 grapes. i eat 2 bananas, i buy a packet of bluberries which has 20 bluberries. How many fruits do I have in the end?")

if st.button("find my answer"):
    if question:
        with st.spinner("Generate response.."):
            st.session_state.messages.append({"role":"user","content":question})
            st.chat_message("user").write(question)

            st_cb=StreamlitCallbackHandler(st.container(),expand_new_thoughts=False)
            response=assistant_agent.run(st.session_state.messages,callbacks=[st_cb])
            st.session_state.messages.append({'role':'assistant',"content":response})
            st.write('###Response')
            st.success(response)

    else:
        st.warning("please enter the question")






