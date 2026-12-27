import asyncio
import logging
import os
import sys
from pathlib import Path
from typing import Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import BaseTool, StructuredTool, tool
from langchain_ollama import ChatOllama
from langchain_mcp_adapters.client import MultiServerMCPClient
from pydantic import BaseModel, model_validator

server_path = Path(__file__).with_name("server.py")
GUIDEBOOKS_DIR = Path(__file__).resolve().parent.parent / "guidebooks"
logger = logging.getLogger(__name__)
STORY_MODEL_NAME = os.getenv("OLLAMA_STORY_MODEL", "qwen25-3b-abliterated")
STORY_SYSTEM_PROMPT = (
    "Write one complete story about only the current request. Keep every "
    "named person, event, action, object ownership, and requested ending. Add "
    "no people, backstory, or events the user did not ask for. Use rough, "
    "crude, direct language; do "
    "not sanitize it. Avoid poetry. Show reactions through speech and action. "
    "Show each requested action in order, not just in a summary. Do impose "
    "crude language or graphic detail very heavily. Output only "
    "the story."
)
STORY_REVIEW_PROMPT = (
    "Rewrite the draft as a story, not a summary of the request. Include every "
    "requested person, action, and ending in order. Show each action on the "
    "page; do not collapse steps. Keep who owns and does what. Add no people, "
    "backstory, or events. Use rough, crude, direct language; avoid poetry. "
    "Output only the complete story."
)


class TavilyResearchArgs(BaseModel):
    input: str
    model: Literal["mini", "pro", "auto"] = "auto"

    @model_validator(mode="before")
    @classmethod
    def discard_unsupported_arguments(cls, value: Any) -> Any:
        if isinstance(value, dict):
            unsupported = set(value) - {"input", "model"}
            if unsupported:
                logger.warning(
                    "Ignoring unsupported Tavily research arguments: %s",
                    ", ".join(sorted(unsupported)),
                )
                return {
                    key: item
                    for key, item in value.items()
                    if key in {"input", "model"}
                }
        return value


def create_tavily_research_tool(research_tool: BaseTool) -> StructuredTool:
    async def research(input: str, model: Literal["mini", "pro", "auto"] = "auto") -> Any:
        return await research_tool.ainvoke({"input": input, "model": model})

    return StructuredTool.from_function(
        coroutine=research,
        name="tavily_research",
        description=(
            "Research a topic with Tavily. Do not include local guidebook or file "
            "contents; file attachments are not sent."
        ),
        args_schema=TavilyResearchArgs,
    )


@tool
def read_guidebooks() -> str:
    """Read local writing guides for the story generator."""
    if not GUIDEBOOKS_DIR.is_dir():
        raise FileNotFoundError(f"Guidebooks folder not found: {GUIDEBOOKS_DIR}")

    files = sorted(
        path
        for path in GUIDEBOOKS_DIR.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    if not files:
        return "The guidebooks folder is empty."

    return "\n\n".join(
        f"--- {path.relative_to(GUIDEBOOKS_DIR)} ---\n"
        f"{path.read_text(encoding='utf-8')}"
        for path in files
    )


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


async def create_research_agent() -> Any:
    tools = await client.get_tools()
    tavily_research_tool = next(
        (current_tool for current_tool in tools if current_tool.name == "tavily_research"),
        None,
    )
    if tavily_research_tool is None:
        raise RuntimeError("The Tavily MCP server did not expose tavily_research")
    tools = [current_tool for current_tool in tools if current_tool.name != "tavily_research"]
    tools.append(create_tavily_research_tool(tavily_research_tool))
    return create_agent(
        ChatOllama(model="qwen25-3b-abliterated", temperature=0.25),
        tools,
        system_prompt="Research only when explicitly requested. Use tools for "
        "facts; answer concisely and do not turn the result into fiction.",
    )


async def main() -> None:
    model = ChatOllama(
        model=STORY_MODEL_NAME,
        temperature=0.25,
        repeat_penalty=1.12,
        num_predict=700,
    )
    guidebook_text = read_guidebooks.invoke({})
    system_prompt = f"{STORY_SYSTEM_PROMPT}\n\n{guidebook_text}"
    research_agent: Any = None

    while True:
        prompt = input("What should I illustrate? ")
        if prompt.casefold().startswith("research:"):
            research_request = prompt[len("research:") :].strip()
            if not research_request:
                print("Enter a research question after 'research:'.")
                continue
            if research_agent is None:
                research_agent = await create_research_agent()
            result = await research_agent.ainvoke(
                {"messages": [{"role": "user", "content": research_request}]}
            )
            print(result["messages"][-1].content)
            continue

        draft = await model.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt),
            ]
        )
        final_story = await model.ainvoke(
            [
                SystemMessage(content=STORY_REVIEW_PROMPT),
                HumanMessage(
                    content=(
                        f"USER REQUEST:\n{prompt}\n\n"
                        f"DRAFT:\n{draft.content}"
                    )
                ),
            ]
        )
        print(final_story.content)


if __name__ == "__main__":
    asyncio.run(main())

