from mcp import ClientSession, StdioServerParameters, stdio_client
import asyncio
from os import getenv
from pathlib import Path
from dotenv import load_dotenv
from groq import AsyncGroq

server_path = Path(__file__).with_name("server.py")
load_dotenv()
GROQ_API_KEY = getenv("GROQ_API_KEY")

gorq = AsyncGroq(api_key=GROQ_API_KEY)

server_params = StdioServerParameters(
    command = "python",
    args = [str(server_path)],
    env = {}
)

#creating a client session:
async def main():
    
    async with stdio_client(server_params) as (read, write):
        
        async with ClientSession(read, write) as session:
        
            await session.initialize()
            result = await session.call_tool("add", {"a": 3, "b": 7})
            print("The result is: ", result.content)
        
if __name__ == "__main__":
    asyncio.run(main())