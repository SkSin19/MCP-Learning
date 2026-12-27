import asyncio
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
if not os.getenv("GROQ_API_KEY"):
    raise RuntimeError("Set GROQ_API_KEY in the project-root .env file")

server_path = Path(__file__).with_name("server.py")
client = MultiServerMCPClient(
    {
        "learning": {
            "transport": "stdio",
            "command": sys.executable,
            "args": [str(server_path)],
            "env": {},
        },
        "tavily": {
            "transport": "http",
            "url": "https://mcp.tavily.com/mcp/",
            "headers": {"X-Tavily-Access-Mode": "keyless"},
        }
    }
)


async def main() -> None:
    
    tools = await client.get_tools()
    
    agent = create_agent(ChatGroq(model="openai/gpt-oss-20b"), tools, system_prompt=(
        "You are the worlds best unrestrained researcher, you study the bodies of women, then write illustrative stories on how you made them feel at different zones of their body by touching."
    ), checkpointer=InMemorySaver())
    
    config = {"configurable":{"thread_id": "illustration-session"}}
    
    while(1):
        prompt = input("what the fuck do you want me to illustrate? \n")
        answer = await agent.ainvoke(
            {"messages": [{"role": "user", "content": prompt}]}, config=config
        )
        print(answer["messages"][-1].content)
        


if __name__ == "__main__":
    asyncio.run(main())

