"""
LangChain 核心功能速查 - 本地模型版本
运行前安装: pip install langchain langchain-community chromadb sentence-transformers
"""

# ============================================
# 1. 基础: 调用本地模型 (以Ollama为例)
# ============================================
# 先安装Ollama: https://ollama.ai
# 运行: ollama pull qwen2:7b  (或其他中文模型)

from langchain_community.llms import Ollama

# 初始化本地模型
llm = Ollama(model="qwen2:7b")

# 最简单的调用
response = llm.invoke("什么是人工智能?")
print("=== 1. 基础LLM调用 ===")
print(response)
print("\n")


# ============================================
# 2. PromptTemplate: 提示词模板
# ============================================
from langchain.prompts import PromptTemplate

# 创建模板
template = """你是一个{role}。
请回答以下问题: {question}
用{style}的风格回答。"""

prompt = PromptTemplate(
    input_variables=["role", "question", "style"],
    template=template
)

# 填充变量
formatted_prompt = prompt.format(
    role="哲学家",
    question="什么是幸福?",
    style="简洁明了"
)

print("=== 2. Prompt模板 ===")
print(formatted_prompt)
response = llm.invoke(formatted_prompt)
print(response)
print("\n")


# ============================================
# 3. Chain: 把多个步骤串起来
# ============================================
from langchain.chains import LLMChain

chain = LLMChain(llm=llm, prompt=prompt)

# 直接运行chain
result = chain.run(role="历史学家", question="秦朝为何灭亡?", style="学术")
print("=== 3. Chain 链式调用 ===")
print(result)
print("\n")


# ============================================
# 4. 文档加载 Document Loaders
# ============================================
from langchain.document_loaders import TextLoader, DirectoryLoader

# 方法1: 加载单个文本文件
# loader = TextLoader("your_file.txt", encoding="utf-8")
# docs = loader.load()

# 方法2: 加载整个目录
# loader = DirectoryLoader("./docs", glob="**/*.txt")
# docs = loader.load()

# 示例: 直接创建文档对象
from langchain.schema import Document

docs = [
    Document(page_content="习近平新时代中国特色社会主义思想是马克思主义中国化最新成果。", 
             metadata={"source": "doc1"}),
    Document(page_content="坚持以人民为中心的发展思想，是习近平新时代中国特色社会主义思想的重要内容。",
             metadata={"source": "doc2"}),
    Document(page_content="新发展理念包括创新、协调、绿色、开放、共享五个方面。",
             metadata={"source": "doc3"}),
]

print("=== 4. 文档加载 ===")
print(f"加载了 {len(docs)} 个文档")
print(f"第一个文档内容: {docs[0].page_content[:50]}...")
print("\n")


# ============================================
# 5. 文本切分 Text Splitters
# ============================================
from langchain.text_splitter import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,        # 每块的字符数
    chunk_overlap=20,      # 块之间的重叠
    length_function=len,
)

# 切分文档
split_docs = text_splitter.split_documents(docs)

print("=== 5. 文本切分 ===")
print(f"原始文档数: {len(docs)}")
print(f"切分后块数: {len(split_docs)}")
print(f"第一块内容: {split_docs[0].page_content}")
print("\n")


# ============================================
# 6. Embeddings: 文本向量化
# ============================================
from langchain_community.embeddings import HuggingFaceEmbeddings

# 使用本地的中文embedding模型
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-zh-v1.5",  # 中文小模型
    model_kwargs={'device': 'cpu'},        # 用CPU,也可以改成'cuda'
)

# 向量化一段文本
text = "人工智能正在改变世界"
vector = embeddings.embed_query(text)

print("=== 6. Embeddings 向量化 ===")
print(f"文本: {text}")
print(f"向量维度: {len(vector)}")
print(f"向量前5个值: {vector[:5]}")
print("\n")


# ============================================
# 7. Vector Store: 向量数据库
# ============================================
from langchain_community.vectorstores import Chroma

# 从文档创建向量数据库
vectorstore = Chroma.from_documents(
    documents=split_docs,
    embedding=embeddings,
    persist_directory="./chroma_db"  # 持久化存储
)

print("=== 7. 向量数据库创建 ===")
print(f"存储了 {vectorstore._collection.count()} 个向量")
print("\n")


# ============================================
# 8. Retriever: 检索器
# ============================================
retriever = vectorstore.as_retriever(
    search_type="similarity",  # 相似度搜索
    search_kwargs={"k": 2}     # 返回最相关的2个结果
)

# 检索相关文档
query = "什么是以人民为中心?"
relevant_docs = retriever.get_relevant_documents(query)

print("=== 8. 检索相关文档 ===")
print(f"查询: {query}")
print(f"检索到 {len(relevant_docs)} 个相关文档:")
for i, doc in enumerate(relevant_docs):
    print(f"  [{i+1}] {doc.page_content}")
print("\n")


# ============================================
# 9. RAG: 检索增强生成 (核心!)
# ============================================
from langchain.chains import RetrievalQA

# 创建QA chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",      # 把检索到的文档都塞进prompt
    retriever=retriever,
    return_source_documents=True  # 返回来源文档
)

# 提问
question = "以人民为中心的思想是什么?"
result = qa_chain.invoke({"query": question})

print("=== 9. RAG 问答系统 ===")
print(f"问题: {question}")
print(f"回答: {result['result']}")
print(f"\n来源文档:")
for i, doc in enumerate(result['source_documents']):
    print(f"  [{i+1}] {doc.page_content}")
print("\n")


# ============================================
# 10. Memory: 对话记忆
# ============================================
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()

conversation = ConversationChain(
    llm=llm,
    memory=memory,
    verbose=False  # 设为True可以看到内部过程
)

# 多轮对话
print("=== 10. 对话记忆 ===")
response1 = conversation.predict(input="我叫张三")
print(f"用户: 我叫张三")
print(f"AI: {response1}")

response2 = conversation.predict(input="我叫什么名字?")
print(f"用户: 我叫什么名字?")
print(f"AI: {response2}")
print("\n")


# ============================================
# 11. 自定义Prompt的RAG (推荐用法)
# ============================================
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# 自定义提示词模板
custom_template = """你是研究习近平新时代中国特色社会主义思想的专家。
请基于以下参考资料回答问题。如果资料中没有相关信息，请说"根据提供的资料无法回答"。

参考资料:
{context}

问题: {question}

请给出准确、有深度的回答:"""

CUSTOM_PROMPT = PromptTemplate(
    template=custom_template,
    input_variables=["context", "question"]
)

# 创建自定义RAG chain
custom_qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    return_source_documents=True,
    chain_type_kwargs={"prompt": CUSTOM_PROMPT}
)

# 测试
result = custom_qa_chain.invoke({"query": "新发展理念包括哪些内容?"})

print("=== 11. 自定义Prompt的RAG ===")
print(f"问题: 新发展理念包括哪些内容?")
print(f"回答: {result['result']}")
print("\n")


# ============================================
# 12. Agent: 智能代理 (能调用工具)
# ============================================
from langchain.agents import load_tools, initialize_agent, AgentType

# 加载工具 (这里用简单的计算器)
tools = load_tools(["llm-math"], llm=llm)

# 初始化agent
agent = initialize_agent(
    tools,
    llm,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True  # 显示思考过程
)

# 让agent解决问题
print("=== 12. Agent 智能代理 ===")
result = agent.run("23的平方根乘以4.5等于多少?")
print(f"结果: {result}")
print("\n")


# ============================================
# 完整的RAG应用示例
# ============================================
def build_qa_system(documents, model_name="qwen2:7b"):
    """构建完整的问答系统"""
    
    # 1. 初始化组件
    llm = Ollama(model=model_name)
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-zh-v1.5",
        model_kwargs={'device': 'cpu'}
    )
    
    # 2. 文本切分
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50
    )
    splits = text_splitter.split_documents(documents)
    
    # 3. 创建向量库
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings
    )
    
    # 4. 创建检索器
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    # 5. 自定义prompt
    template = """基于以下资料回答问题，如果不知道就说不知道。

    资料:
    {context}
    
    问题: {question}
    
    回答:"""
    
    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )
    
    # 6. 创建QA链
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return qa_chain

# 使用示例
print("=== 完整应用示例 ===")
qa_system = build_qa_system(docs)
result = qa_system.invoke({"query": "马克思主义中国化的最新成果是什么?"})
print(f"问题: {result['query']}")
print(f"回答: {result['result']}")


print("\n" + "="*50)
print("所有示例运行完成!")
print("="*50)