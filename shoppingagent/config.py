# config.py
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv(r"D:\Univ\shoppingAgent\.env")

# API Keys
KIMI_API_KEY = os.getenv("KIMI_API_KEY")

# Paths
DATA_PRODUCT_PATH = r"D:\Univ\shoppingAgent\data\products.db"
DATA_TEXT_PATH = r"D:\Univ\shoppingAgent\data\policy.txt"


# product search
MAX_RETRIES=3

# milvus
STORE_URI = "http://localhost:19530"  # Milvus容器地址
COLLECTION_NAME = "policy_collection"

# embedding
#from langchain_openai import OpenAIEmbeddings
#EMBEDDINGS = OpenAIEmbeddings(model="text-embedding-ada-002")
from langchain.embeddings import HuggingFaceBgeEmbeddings

model_name = "moka-ai/m3e-base"
model_kwargs = {'device': 'cpu'}
encode_kwargs = {'normalize_embeddings': True}
EMBEDDINGS = HuggingFaceBgeEmbeddings(
    model_name=model_name,
    model_kwargs=model_kwargs,
    encode_kwargs=encode_kwargs,
    query_instruction="为文本生成向量表示用于文本检索"
)

# MCP server
MCP_SERVERS = {
    "time": {"command": "uvx", "args": ["mcp-server-time"]}
}