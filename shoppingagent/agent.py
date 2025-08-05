import asyncio
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from shoppingagent.tools.product_search import product_search_tool
from shoppingagent.tools.policy_search import policy_search_tool
from langchain.prompts import ChatPromptTemplate
from langchain_mcp_adapters.client import MultiServerMCPClient
from shoppingagent.mcp_adapter import merge_tools_with_mcp
from .config import MCP_SERVERS

def _load_mcp_tools_sync(mcp_servers: dict):
    """把异步 MultiServerMCPClient.get_tools() 同步化，仅用于启动时一次性加载"""
    async def _inner():
        client = MultiServerMCPClient(mcp_servers)
        return await client.get_tools()
    return asyncio.run(_inner())

class ShoppingAgent:
    def __init__(self, llm, shared_memory: ConversationBufferMemory):
        self.llm = llm
        self.verbose = False
        self.memory = shared_memory
        #self.tools = merge_tools_with_mcp([product_search_tool, policy_search_tool], MCP_SERVERS)
        mcp_tools = _load_mcp_tools_sync(MCP_SERVERS) if MCP_SERVERS else []
        self.tools = [product_search_tool, policy_search_tool] + mcp_tools
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an intelligent and helpful AI assistant for an online fashion store.
            Your task is to answer customer questions about products and store policies.
            Use the available tools to search for accurate information and provide appropriate answers.
                      
            Always use Chinese to communicate with customers."""),
            ("human", "{input}"),
            ("ai", "{agent_scratchpad}")
        ])

    def invoke(self, query: str) -> str:
        inputs = {
            "input": query,
        }
        agent = create_tool_calling_agent(self.llm, self.tools, self.prompt)

        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=self.verbose,
            handle_parsing_errors=True,
            memory=self.memory
        )
        ai_message = agent_executor.invoke(inputs)
        agent_output = ai_message['output']
        return agent_output
