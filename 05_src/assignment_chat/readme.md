# The NASA AI Agent

## What does the chatbot do
* This chatbot is a NASA agent that pulls the daily astronomy picture for users. It allows users to get more information through the NASA site about the selected picture and even allows web searches for further understanding and knowledge.

## How does it work
* The daily astronomy picture was easy because it already had an API and was easy to use. However, to search the NASA site, I had to get the information off the websites themselves. I was originally using Beautiful Soup to parse the links and the text from the websites; however, because of the requirement to stick to the setup, I switched to the built-in `html.parser` library.
* When users ask for more article information, the agent will run the `pull_nasa_links` tool, which queries the NASA website and gets all of the links. The agent automatically chooses one of the links related to the subject based on the URL. Then, it runs the other tool to pull the actual article and stores it in a Chroma vector DB. Finally, it calls the fetch document tool, which uses the vector DB similarity function and fetches everything related to the query, returning it back to the chatbot.
* With web search, it uses Tavily to pull the data and also stores it in the vector DB before the agent runs the fetch document tool and gets the data.
* The guardrails are implemented through a Pydantic object where an allowed variable is used to determine if the input and output are allowed. If they are not, it returns a static response, ensuring that the agent doesn't return anything important. By using a Pydantic object, it's easier and safer because you don't handle the guardrail prompt response itself.
* Usually, vector DBs already have stored data, and because it is in a vector format, it makes it easy to retrieve. However, we're doing this on the fly, which isn't as beneficial as having it stored previously. But this was done because the data can be fetched later on, and we are never sure what topic the user wants to discuss, as different days have different topics or pictures. This still benefits us because once the document is stored, it makes it easier to retrieve it afterwards again and allows the data to be more concise through the similarity search function.

## Final Notes
* This was an awesome project. I had tons of fun implementing it, as I was able to put all of my knowledge from the course into one small chatbot.