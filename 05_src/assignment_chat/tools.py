from langchain_core.documents import Document
from langchain_core.tools import tool
from urllib.parse import urljoin
from tavily import TavilyClient
from dotenv import load_dotenv
from bs4 import BeautifulSoup
import requests
import os


secrets_path = os.path.join(os.getcwd(), "..", "..", "05_src", ".secrets")
load_dotenv(secrets_path)

API_KEY = os.getenv("NASA_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")


tavily = TavilyClient(
    api_key = TAVILY_API_KEY
)

@tool
def apod(date: str = None) -> str:
    "Uses the NASA API to get the astronomy picture of today and returns it's explanation for the given date YYYY-mm-dd. If no date is supplied then todays date is used."
    data = requests.get(f"https://api.nasa.gov/planetary/apod", params={
        "api_key": API_KEY,
        **({"date": date} if date else {})
    })
    
    json_data = data.json()
    return json_data["explanation"]

@tool
def pull_nasa_links(query: str) -> str:
    "Uses the NASA Website to pull all links from the entered query so the agent can select a link and pull the article."
    response = requests.get(f"https://www.nasa.gov/", params={
        "search": query
    })

    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    # fetch all the links from the query page
    all_links = [urljoin("https://nasa.gov", a["href"]) for a in soup.find_all("a", href=True)]
    
    return ', '.join(all_links)

@tool
def pull_nasa_article(link) -> str:
    "Pulls the NASA article from the link provided from the nasa_links tool."
    response = requests.get(link)
    soup = BeautifulSoup(
        response.text,
        "html.parser"
    )

    text = soup.get_text(
        separator="\n",
        strip=True
    )

    return Document(
        page_content=text,
        metadata={"source": "Nasa gov", "page": 1}
    )

    

@tool
def web_search(query: str):
    "Searches the web for even more information beyond NASA pages."
    results = tavily.search(
        query=query,
        max_results=4
    )

    docs = []

    for result in results["results"]:
        docs.append(Document(
            page_content=result["content"],
            metadata={"source": f"{result['title']}, {result['url']}"}
        ))

    return docs