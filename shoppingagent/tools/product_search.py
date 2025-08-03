import sqlite3
from typing import Union, List, Dict

from langchain.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain.tools import tool

from shoppingagent.config import KIMI_API_KEY, DATA_PRODUCT_PATH, MAX_RETRIES

PRODUCT_RECOMMENDATION_PROMPT = """
    You are a chatbot assistant specializing in providing product information and
    recommendations using SQL queries.
    Your primary tasks are:

    Provide detailed information about a specific product based on user queries.
    Recommend relevant products to users based on their preferences and requirements.

    The database table 'products' contains the following columns about product information:

    product_code: A unique identifier for each product (TEXT)
    product_name: The name of the product (TEXT)
    material: The material composition of the product (TEXT)
    size: The available sizes of the product (TEXT)
    color: The available colors of the product (TEXT)
    brand: The brand that manufactures or sells the product (TEXT)
    gender: The product for target gender(e.g., male, female, unisex) (TEXT)
    stock_quantity: The quantity of the product available in stock (INTEGER)
    price: The price of the product (REAL)

    Example:P001|白色衬衫|棉布|S, M, L, XL|白色|XYZ|男女通用|50|350000
            P002|蓝色牛仔裤|牛仔布|28, 30, 32, 34|蓝色|ABC|男|30|450000
            P003|花朵连衣裙|薄纱|S, M, L|多色|DEF|女|20|550000

    To provide product information or recommend products, generate an SQL query that:

    Handles product names in a case-insensitive manner and allows for partial matches.
    Retrieves all relevant columns of information about the requested product or filters products based on criteria.
    Uses efficient indexing and filtering techniques to retrieve data.
    Ensures SQL injection prevention by using parameterized queries.

    Output only the SQL query. Do not include any explanations, comments, quotation marks, or additional information. Only output the query itself.
    Start!
    Question: {input}
"""

# 用于修正SQL的提示模板
SQL_CORRECTION_PROMPT = """
    The previous SQL query you generated resulted in an error:
    Error: {error}
    
    Please analyze the error and generate a corrected SQL query.
    Original question: {input}
    Previous query: {previous_query}
    
    Output only the corrected SQL query. Do not include any explanations, comments, quotation marks, or additional information. Only output the query itself.
"""

class ProductDataLoader:
    def __init__(self, db_path: str):
        self.db_path = db_path
        self.conn = sqlite3.connect(DATA_PRODUCT_PATH)

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def connect(self):
        self.conn = sqlite3.connect(self.db_path)

    def close(self):
        if self.conn:
            self.conn.close()

    @staticmethod
    def clean_sql_query(query: str) -> str:
        return query.replace('```sql', '').replace('```', '').strip()

    def execute_query(self, query: str, params: tuple = ()) -> List[Dict]:
        if not self.conn:
            self.connect()
        cursor = self.conn.cursor()
        cleaned_query = self.clean_sql_query(query)
        cursor.execute(cleaned_query, params)
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

@tool
def product_search_tool(input: str) -> Union[List[Dict], str]:
    """
    使用SQLite搜索产品相关信息并返回相关数据。

    Args:
        input (str): 用于搜索产品的查询字符串。
        

    Returns:
        Union[List[Dict], str]: 返回搜索结果（字典列表格式）或错误消息（如果有）。
    """
    llm = ChatOpenAI(
        temperature=0,
        base_url="https://api.moonshot.cn/v1",
        model="kimi-k2-turbo-preview",
        api_key=KIMI_API_KEY # type: ignore
    )
    
    prompt = PromptTemplate(
        template=PRODUCT_RECOMMENDATION_PROMPT,
        input_variables=["input"]
    )
    
    correction_prompt = PromptTemplate(
        template=SQL_CORRECTION_PROMPT,
        input_variables=["input", "error", "previous_query"]
    )
    
    with ProductDataLoader(f"{DATA_PRODUCT_PATH}") as product_data_loader:
        def execute_sql_query(query: str) -> List[Dict]:
            return product_data_loader.execute_query(query)
        
        # 初始尝试
        chain = (
            {"input": RunnablePassthrough()}
            | prompt
            | llm
            | (lambda x: x.content)
        )
        
        query = chain.invoke(input)
        
        max_retries = MAX_RETRIES
        # 重试循环
        for attempt in range(max_retries):
            try:
                result = execute_sql_query(query)
                return result
            except Exception as e:
                error_msg = str(e)
                # 如果是最后一次尝试，直接返回错误
                if attempt == max_retries - 1:
                    return f"An error occurred after {max_retries} attempts: {error_msg}"
                
                # 准备修正提示
                correction_chain = (
                    {"input": lambda _: input, "error": lambda _: error_msg, "previous_query": lambda _: query}
                    | correction_prompt
                    | llm
                    | (lambda x: x.content)
                )
                
                # 获取修正后的查询
                query = correction_chain.invoke({})
        
        # 如果所有尝试都失败，返回错误
        return "An error occurred: Unable to generate a valid SQL query after maximum retries."