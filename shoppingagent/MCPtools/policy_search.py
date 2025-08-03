import os
from typing import List

from langchain.tools import tool
from langchain_milvus import Milvus
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from shoppingagent.config import DATA_TEXT_PATH, STORE_URI, COLLECTION_NAME, EMBEDDINGS


class VectorStoreManager:
    def __init__(self, data_path: str, store_uri: str, collection_name: str, embeddings):
        self.data_path = data_path
        self.store_uri = store_uri
        self.collection_name = collection_name
        self.embeddings = embeddings
        self.vectorstore = self.load_or_create_vectorstore()

    def load_vectorstore(self):
        # 连接到现有的Milvus集合
        return Milvus(
            embedding_function=self.embeddings,
            connection_args={"uri": self.store_uri},
            collection_name=self.collection_name,
        )

    def create_vectorstore(self):
        loader = TextLoader(self.data_path, encoding='utf8')
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50
        )
        document_chunks = text_splitter.split_documents(documents)

        # 创建新的Milvus集合并插入数据
        vectorstore = Milvus.from_documents(
            document_chunks,
            embedding=self.embeddings,
            connection_args={"uri": self.store_uri},
            collection_name=self.collection_name,
        )
        return vectorstore

    def check_existing_vectorstore(self):
        # 检查Milvus中是否存在指定的集合
        from pymilvus import connections, utility
        try:
            # 连接到Milvus
            connections.connect(uri=self.store_uri)
            # 检查集合是否存在
            exists = utility.has_collection(self.collection_name)
            # 断开连接
            connections.disconnect("default")
            return exists
        except Exception:
            # 如果连接失败或出现其他异常，返回False
            return False

    def load_or_create_vectorstore(self):
        if self.check_existing_vectorstore():
            return self.load_vectorstore()
        else:
            return self.create_vectorstore()

    @staticmethod
    def create(data_path: str, store_uri: str, collection_name: str, embeddings):
        return VectorStoreManager(data_path, store_uri, collection_name, embeddings)



def policy_search_tool(query: str) -> List[str]:
    """
    Search for information related to company policies.

    Args:
        query (str): The search query to find information.

    Returns:
        List[str]: The search results as a list of text strings.
    """
    vector_store_manager = VectorStoreManager.create(
        DATA_TEXT_PATH,
        STORE_URI,
        COLLECTION_NAME,
        EMBEDDINGS
    )

    results = vector_store_manager.vectorstore.similarity_search(query, k=5)
    return [doc.page_content for doc in results]