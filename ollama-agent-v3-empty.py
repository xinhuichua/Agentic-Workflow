# --------------------------------------------------------------------------
# SETUP INSTRUCTIONS
# --------------------------------------------------------------------------
# For macOS:
#   python3 -m venv venv
#   source venv/bin/activate
#
# For Windows:
#   python -m venv venv
#   .\venv\Scripts\activate
#
# Then install dependencies:
#   pip install mcp langchain-ollama langgraph langchain-core fastmcp
#
# Start Ollama (in another terminal):
#   ollama serve
#
# --------------------------------------------------------------------------

import asyncio
import datetime
import logging
from typing import Annotated, TypedDict, List
import random

# Consolidated imports
from mcp import ClientSession, types
from mcp.client.streamable_http import streamablehttp_client
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# --------------------------------------------------------------------------
# LOGGING CONFIGURATION
# --------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('agent.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

print("="*80)
print("LANGGRAPH AGENT WITH MCP - STARTING")
print("="*80)


# --------------------------------------------------------------------------
# 1. MCP TOOL TO FETCH MICROSOFT LEARN INFORMATION
# --------------------------------------------------------------------------
async def ask_mcp(question: str) -> str:
    """Query Microsoft Learn documentation via MCP."""
    print(f"\n{'='*80}")
    print(f"MCP QUERY: {question}")
    print(f"{'='*80}")
    logger.info(f"MCP query initiated: {question}")
    
    SERVER_URL = "https://learn.microsoft.com/api/mcp"
    mcp_results = []

    try:
        async with streamablehttp_client(SERVER_URL) as (read_stream, write_stream, _):
            logger.info(f"Connected to MCP server: {SERVER_URL}")
            print(f"📡 Connected to MCP server: {SERVER_URL}")
            
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                logger.info("MCP session initialized")
                print("✓ MCP session initialized")
                
                result = await session.call_tool("microsoft_docs_search", arguments={"query": question})
                logger.info(f"MCP tool called with query: {question}")
                print(f"🔍 Searching Microsoft Learn documentation...")

                if hasattr(result, "content") and result.content:
                    for idx, content in enumerate(result.content):
                        if isinstance(content, types.TextContent):
                            mcp_results.append(content.text)
                            logger.info(f"MCP result {idx + 1} retrieved ({len(content.text)} chars)")
                            print(f"✓ Result {idx + 1} retrieved ({len(content.text)} characters)")

        final_result = "\n---\n".join(mcp_results) if mcp_results else "No documentation found."
        logger.info(f"MCP query completed. Results count: {len(mcp_results)}")
        print(f"✓ MCP query completed: {len(mcp_results)} result(s) found")
        print(f"{'='*80}\n")
        
        return final_result
    
    except Exception as e:
        logger.error(f"MCP query failed: {e}", exc_info=True)
        print(f"❌ MCP query failed: {e}")
        return f"Error querying MCP: {e}"


# --------------------------------------------------------------------------
# 2. TOOLS CREATED BY DECORATORS AND SIMPLE PYTHON FCNS
# --------------------------------------------------------------------------
@tool
def text_transform(text: str, operation: str = "upper") -> str:
    """Transform text. Operations: 'upper', 'lower', 'title', 'reverse', 'length'"""
    logger.info(f"Tool called: text_transform(text='{text}', operation='{operation}')")
    print(f"🔧 Tool: text_transform | Operation: {operation} | Input: '{text}'")
    
    try:
        if operation == "upper":
            result = text.upper()
        elif operation == "lower":
            result = text.lower()
        elif operation == "title":
            result = text.title()
        elif operation == "reverse":
            result = text[::-1]
        elif operation == "length":
            result = f"Length: {len(text)} characters"
        else:
            result = f"Unknown operation: {operation}"
        
        logger.info(f"text_transform result: {result}")
        print(f"✓ Result: {result}")
        return result
    
    except Exception as e:
        logger.error(f"text_transform error: {e}", exc_info=True)
        print(f"❌ Error: {e}")
        return f"Error: {e}"

    
@tool
def random_number(min_val: int = 1, max_val: int = 100) -> str:
    """Generate a random number between min_val and max_val (inclusive)."""
    logger.info(f"Tool called: random_number(min_val={min_val}, max_val={max_val})")
    print(f"🔧 Tool: random_number | Range: [{min_val}, {max_val}]")
    
    try:
        num = random.randint(min_val, max_val)
        result = f"Random number: {num}"
        logger.info(f"random_number result: {num}")
        print(f"✓ Generated: {num}")
        return result
    
    except Exception as e:
        logger.error(f"random_number error: {e}", exc_info=True)
        print(f"❌ Error: {e}")
        return f"Error: {e}"


@tool
def temperature_converter(value: float, from_unit: str = "C", to_unit: str = "F") -> str:
    """Convert temperature between Celsius (C), Fahrenheit (F), and Kelvin (K)."""
    logger.info(f"Tool called: temperature_converter(value={value}, from_unit={from_unit}, to_unit={to_unit})")
    print(f"🔧 Tool: temperature_converter | {value}°{from_unit} → °{to_unit}")
    
    try:
        # Convert to Celsius first
        if from_unit == "C":
            celsius = value
        elif from_unit == "F":
            celsius = (value - 32) * 5/9
        elif from_unit == "K":
            celsius = value - 273.15
        else:
            return f"Unknown unit: {from_unit}"
        
        # Convert from Celsius to target
        if to_unit == "C":
            result = celsius
        elif to_unit == "F":
            result = (celsius * 9/5) + 32
        elif to_unit == "K":
            result = celsius + 273.15
        else:
            return f"Unknown unit: {to_unit}"
        
        output = f"{value}°{from_unit} = {result:.2f}°{to_unit}"
        logger.info(f"temperature_converter result: {output}")
        print(f"✓ Converted: {output}")
        return output
    
    except Exception as e:
        logger.error(f"temperature_converter error: {e}", exc_info=True)
        print(f"❌ Error: {e}")
        return f"Error: {e}"


tools = [text_transform, random_number, temperature_converter]
logger.info(f"Registered {len(tools)} tools: {[t.name for t in tools]}")
print(f"\n✓ Registered {len(tools)} tools: {', '.join([t.name for t in tools])}\n")


# --------------------------------------------------------------------------
# 3. BUILD LANGGRAPH AGENT (LLM + Tools + Memory)
# --------------------------------------------------------------------------
print("Initializing LLM and LangGraph components...")
logger.info("Initializing ChatOllama with model llama3.2:1b")

llm = ChatOllama(model="llama3.2:1b", temperature=0).bind_tools(tools)
logger.info("LLM initialized and tools bound")
print("✓ LLM initialized (llama3.2:1b)")


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    next_step: str


memory = InMemorySaver()
logger.info("Memory saver initialized")
print("✓ Memory saver initialized\n")


def call_llm(state: AgentState):
    """Minimal function to invoke the LLM."""
    logger.info(f"Calling LLM with {len(state['messages'])} message(s)")
    print(f"\n🤖 Invoking LLM...")
    print(f"   Messages in context: {len(state['messages'])}")
    
    response = llm.invoke(state["messages"])
    
    logger.info(f"LLM response received. Tool calls: {bool(getattr(response, 'tool_calls', None))}")
    if hasattr(response, 'tool_calls') and response.tool_calls:
        print(f"   Tool calls requested: {len(response.tool_calls)}")
        for tc in response.tool_calls:
            print(f"   - {tc['name']}")
    else:
        print(f"   Direct response (no tool calls)")
    
    return {"messages": [response]}


class CustomToolNode(ToolNode):
    """Custom ToolNode for executing registered tools."""
    def __init__(self, tools: List[BaseTool]):
        super().__init__(tools)
        self.tool_list = tools
        logger.info(f"CustomToolNode initialized with {len(tools)} tools")

    def invoke(self, state, config=None):
        logger.info("CustomToolNode.invoke called")
        print(f"\n🔧 TOOL EXECUTION NODE")
        
        msgs = []
        tool_calls = getattr(state["messages"][-1], "tool_calls", [])
        logger.info(f"Processing {len(tool_calls)} tool call(s)")
        print(f"   Processing {len(tool_calls)} tool call(s)...")

        for idx, call in enumerate(tool_calls, 1):
            name, args = call["name"], call.get("args", {})
            logger.info(f"Tool call {idx}: {name} with args {args}")
            print(f"\n   [{idx}] Tool: {name}")
            print(f"       Args: {args}")
            
            tool = next((t for t in self.tool_list if t.name == name), None)

            if not tool:
                result = f"[Tool error: Tool '{name}' not found]"
                logger.error(f"Tool not found: {name}")
                print(f"       ❌ Tool not found")
            else:
                try:
                    result = tool.invoke(args)
                    logger.info(f"Tool {name} executed successfully")
                    print(f"       ✓ Execution successful")
                except Exception as e:
                    result = f"[Tool error: {e}]"
                    logger.error(f"Tool {name} execution failed: {e}", exc_info=True)
                    print(f"       ❌ Execution failed: {e}")

            msgs.append(
                ToolMessage(content=str(result), name=name, tool_call_id=call.get("id", "no-id"))
            )

        logger.info(f"CustomToolNode completed. Generated {len(msgs)} tool message(s)")
        print(f"\n✓ Tool execution completed\n")
        return {"messages": msgs}


tool_node = CustomToolNode(tools)


def router(state: AgentState):
    """Decides whether to call a tool or end."""
    has_tool_calls = bool(getattr(state["messages"][-1], "tool_calls", None))
    next_step = "tool" if has_tool_calls else "end"
    
    logger.info(f"Router decision: {next_step} (has_tool_calls={has_tool_calls})")
    print(f"\n🔀 Router decision: {'Continue to tools' if next_step == 'tool' else 'End conversation'}")
    
    return {"next_step": next_step}


# Build the graph
logger.info("Building LangGraph workflow...")
print("\nBuilding LangGraph workflow...")

workflow = StateGraph(AgentState)
workflow.add_node("llm", call_llm)
workflow.add_node("tool", tool_node)
workflow.add_node("router", router)
workflow.set_entry_point("llm")
workflow.add_edge("llm", "router")
workflow.add_conditional_edges("router", lambda s: s["next_step"], {"tool": "tool", "end": END})
workflow.add_edge("tool", "llm")

app = workflow.compile(checkpointer=memory)

logger.info("LangGraph workflow compiled successfully")
print("✓ Workflow compiled with memory checkpointing\n")
print("="*80)


# --------------------------------------------------------------------------
# 4. INTERACT WITH THE AGENT - NEW USER INPUTS
# --------------------------------------------------------------------------
async def main():
    print("\n" + "="*80)
    print("STARTING AGENT INTERACTIONS")
    print("="*80 + "\n")
    
    # Fetch MCP data first
    mcp_output = await ask_mcp("What is Azure AI and how is it used?")

    THREAD_ID = "user-456"
    config = {"configurable": {"thread_id": THREAD_ID}}
    logger.info(f"Using thread ID: {THREAD_ID}")
    print(f"📋 Thread ID: {THREAD_ID}\n")

    # Q1: Text transformation and random number
    print("\n" + "─"*80)
    print("QUESTION 1")
    print("─"*80)
    user_input_1 = "Convert the text 'hello world' to uppercase and generate a random number between 50 and 150"
    print(f"👤 User: {user_input_1}")
    logger.info(f"Q1 - User input: {user_input_1}")
    
    resp1 = app.invoke({"messages": [HumanMessage(content=user_input_1)]}, config=config)
    
    print(f"\n🤖 Agent Response: {resp1['messages'][-1].content}")
    logger.info(f"Q1 - Agent response: {resp1['messages'][-1].content}")

    # Q2: Temperature conversion
    print("\n" + "─"*80)
    print("QUESTION 2")
    print("─"*80)
    user_input_2 = "What is 32 degrees Celsius in Fahrenheit?"
    print(f"👤 User: {user_input_2}")
    logger.info(f"Q2 - User input: {user_input_2}")
    
    resp2 = app.invoke({"messages": [HumanMessage(content=user_input_2)]}, config=config)
    
    print(f"\n🤖 Agent Response: {resp2['messages'][-1].content}")
    logger.info(f"Q2 - Agent response: {resp2['messages'][-1].content}")

    # Q3: Memory recall
    print("\n" + "─"*80)
    print("QUESTION 3 (Memory Test)")
    print("─"*80)
    user_input_3 = "What was the uppercase text you generated in the first question?"
    print(f"👤 User: {user_input_3}")
    logger.info(f"Q3 - User input: {user_input_3}")
    
    resp3 = app.invoke({"messages": [HumanMessage(content=user_input_3)]}, config=config)
    
    print(f"\n🤖 Agent Response: {resp3['messages'][-1].content}")
    logger.info(f"Q3 - Agent response: {resp3['messages'][-1].content}")

    # Q4: Using MCP result
    print("\n" + "─"*80)
    print("QUESTION 4 (With MCP Context)")
    print("─"*80)
    user_question_4 = "What Azure services are recommended for machine learning projects?"
    print(f"👤 User: {user_question_4}")
    logger.info(f"Q4 - User input: {user_question_4}")
    
    injected_message = (
        f"{user_question_4}\n\n"
        f"--- MCP result ---\n"
        f"{mcp_output}"
    )
    
    logger.info(f"Q4 - Injected message length: {len(injected_message)} chars")
    print(f"📎 Injecting MCP context ({len(mcp_output)} characters)")
    
    resp4 = app.invoke({"messages": [HumanMessage(content=injected_message)]}, config=config)
    
    print(f"\n🤖 Agent Response: {resp4['messages'][-1].content}")
    logger.info(f"Q4 - Agent response: {resp4['messages'][-1].content}")

    print("\n" + "="*80)
    print("ALL INTERACTIONS COMPLETED")
    print("="*80)
    logger.info("All agent interactions completed successfully")


if __name__ == "__main__":
    try:
        asyncio.run(main())
        print("\n✓ Program completed successfully")
        logger.info("Program execution completed successfully")
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user")
        logger.warning("Program interrupted by user (KeyboardInterrupt)")
    except Exception as e:
        print(f"\n\n❌ Program failed with error: {e}")
        logger.error(f"Program execution failed: {e}", exc_info=True)
    finally:
        print("\nCheck 'agent.log' for detailed logs")