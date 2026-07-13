from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from pydantic import BaseModel, Field
from langchain_chroma import Chroma
from dotenv import load_dotenv
from tools import *
import gradio as gr
import os


# use a reasoning model for more thinking
MODEL = "gpt-4o-mini"
EMBEDDINGS_MODEL = "text-embedding-3-small"

# load secrets path and dotenv
secrets_path = os.path.join(os.getcwd(), "..", "..", "05_src", ".secrets")
load_dotenv(secrets_path)

class Gaurdrail(BaseModel):
    allowed: bool = Field(description="Does any of the context include Cats or dogs, Horoscopes or Zodiac Signs and Taylor Swift, if so then this should be false otherwise true")

class ToolResponse(BaseModel):
    summary: str = Field(description="A summary of the tool response in a more friendly tone that is understandable to an eighth grade student.")
    interesting: str = Field(description="How interesting is this tool response from a scale of one to ten, write a small sentence about why.")
    relavance: str = Field(description="How often do we learn about this topic in our daily lives.")
    
embeddings = OpenAIEmbeddings(
    model=EMBEDDINGS_MODEL,
    base_url='https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1',
    default_headers={"x-api-key": os.getenv('API_GATEWAY_KEY')},
)

vector_db = Chroma(
    collection_name="astronomy",
    embedding_function=embeddings,
    persist_directory="./documents"
)

@tool
def fetch_document(query):
    "Fetches a pulled document and returns its contents based on the original query"
    results = vector_db.similarity_search(
        query=query,
    )
    
    return "\n\n".join(doc.page_content for doc in results)
    

llm = init_chat_model(MODEL, 
    model_provider="openai",
    base_url='https://k7uffyg03f.execute-api.us-east-1.amazonaws.com/prod/openai/v1',
    default_headers={"x-api-key": os.getenv('API_GATEWAY_KEY')},
)

tools = [
    apod,
    pull_nasa_links,
    pull_nasa_article,
    fetch_document,
    web_search
]

tool_map = {
    tool.name: tool for tool in tools
}

# different llm chat types
llm_tools = llm.bind_tools(tools)
structured_llm = llm.with_structured_output(ToolResponse)
gaurdrail_llm = llm.with_structured_output(Gaurdrail)

# the full list of the user chat

def chat(message, history):
    messages = [
        SystemMessage(content="""
        You are a NASA AI agent that helps people find information about the astonomy picture of the day.
        If a user asks for a picture use the APOD tool to get todays explanation.
        If users ask for more information you will pull links -> pull article -> fetch document and display and summarize the result.
        Upon fetching a document you will often pull website text, understand its contents to return to the user, rather than classifying it to be wrong.
        You only run the web search tool if the user specifically asks for it because as a NASA Agent you should refer to your own resources first.
        """)
    ]

    for past_item in history:
        # add the gradio history and turn it into lang chain messages
        message_type = HumanMessage if past_item["role"] == "user" else AIMessage
        messages.append(message_type(content=past_item["content"]))
        
    gaurdrail_resp = gaurdrail_llm.invoke(message)
    if not gaurdrail_resp.allowed:
        return "Sorry, I don't have any information about that."
    
    messages.append(HumanMessage(content=message))

    response = llm_tools.invoke(messages)

    # use this only when user calls apod function
    special_response = False

    # I used a while loop because we often want agents to call one tool after the other and this makes it possible
    while response.tool_calls:    
        messages.append(response)

        for call in response.tool_calls:
            print(call)
            # special tool cases
            if call["name"] == "apod":
                special_response = True
            
            tool_result = tool_map[
                call["name"]
            ].invoke(call["args"])

            if call["name"] == "pull_nasa_article":
                vector_db.add_documents(
                    [tool_result]
                )

                messages.append(ToolMessage(content="The document was pulled successfully, please query the fetch document function", tool_call_id=call["id"]))
            elif call["name"] == "web_search":
                vector_db.add_documents(tool_result)
                messages.append(ToolMessage(content="The document was pulled successfully, please query the fetch document function", tool_call_id=call["id"]))
            else:
                messages.append(ToolMessage(content=str(tool_result), tool_call_id=call["id"]))
        
        response = llm_tools.invoke(messages)
        if not response.tool_calls and special_response:
            # because the assignment wants us to return a modified version of the api tool responses
            response = structured_llm.invoke(messages)
            gaurdrail_resp = gaurdrail_llm.invoke(response.summary)
            if not gaurdrail_resp.allowed:
                return "Sorry, something went wrong."
            return f"""Summary/Explanation: {response.summary}\n\nHow Interesting is it: {response.interesting}\n\nIt's Relavance: {response.relavance}"""
    
    gaurdrail_resp = gaurdrail_llm.invoke(response.content)
    if not gaurdrail_resp.allowed:
        return "Sorry, something went wrong."
    
    return response.content


chat = gr.ChatInterface(
    fn=chat
)

if __name__ == "__main__":
    chat.launch()
