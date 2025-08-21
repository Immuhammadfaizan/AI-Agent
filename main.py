from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wikipedia_tool, save_tool, save_to_text
import json

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are a helpful research assistant help generate a research paper.
        Answer the user's question in detail, providing a summary, sources, and tools used.
        Wrap the output in this format and provide no other text\n{format_instructions}
        """
    ),
    ("placeholder", "{chat_history}"),
    ("human", "{query}"),
    ("placeholder", "{agent_scratchpad}"),
]).partial(format_instructions=parser.get_format_instructions())

# Tools
tools = [search_tool, wikipedia_tool, save_tool]

# Create agent
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Get user query
query = input("What can I help you research? ")

# Run agent
raw_response = agent_executor.invoke({"query": query})

# Parse structured response & save
try:
    # AgentExecutor typically returns {"output": "..."} with the final string
    final_text = raw_response.get("output") if isinstance(raw_response, dict) else str(raw_response)

    structured_response = parser.parse(final_text)
    print("\nStructured Research Output:\n", structured_response)

    # Make a pretty UTF-8 JSON string for saving
    # (works across Pydantic v1/v2)
    if hasattr(structured_response, "dict"):
        payload = structured_response.dict()  # pydantic v1
    else:
        payload = structured_response.model_dump()  # pydantic v2

    pretty_json = json.dumps(payload, ensure_ascii=False, indent=2)

    #  Always save result to default UTF-8 .txt inside save_to_text
    #  (no filename kwarg, since your save_to_text now takes only one argument)
    msg = save_to_text(pretty_json)
    print(msg)
except Exception as e:
    print("Error parsing response:", e, "\nRaw response - ", raw_response)
