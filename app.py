from flask import Flask, render_template, request, jsonify
from shoppingagent.config import KIMI_API_KEY, EMBEDDINGS
from langchain.memory import ConversationBufferMemory
from shoppingagent.router.logic_router import LogicRouter, IS_PRODUCT_RELATED, IS_CHITCHAT
from langchain_openai import ChatOpenAI
from shoppingagent.chat_chain import create_chitchat_chain
from shoppingagent.agent import ShoppingAgent


LLM = ChatOpenAI(
        temperature=0,
        base_url="https://api.moonshot.cn/v1",
        model="kimi-k2-turbo-preview",
        api_key=KIMI_API_KEY # type: ignore
    )

# 记忆模块
SHARED_MEMORY = ConversationBufferMemory(return_messages=True)

# 初始化逻辑路由
LOGIC_ROUTER = LogicRouter()

app = Flask(__name__)

def handle_query(query: str) -> dict:
    """Handle user query and return response."""
    guided_route = LOGIC_ROUTER.predict(query)
    
    if guided_route == IS_CHITCHAT:
        chitchat_chain = create_chitchat_chain(LLM, SHARED_MEMORY)
        response = chitchat_chain.invoke({"input": query})
    elif guided_route == IS_PRODUCT_RELATED:
        agent = ShoppingAgent(LLM, SHARED_MEMORY)
        response = agent.invoke(query)
    else:
        response = "Unknown query type"
    
    # Get content from response
    content = (
        response.content if hasattr(response, 'content')
        else response['output'] if isinstance(response, dict) and 'output' in response
        else str(response)
    )
    
    # Update shared memory
    SHARED_MEMORY.chat_memory.add_user_message(query)
    SHARED_MEMORY.chat_memory.add_ai_message(content)
    
    return {
        'response': content,
        'type': guided_route
    }

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get', methods=['GET'])
def get_bot_response():
    user_message = request.args.get('msg')
    response = handle_query(user_message) # type: ignore
    print(f"User message: {user_message}")
    print(f"Bot response: {response}")
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
