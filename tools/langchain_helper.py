from langchain.agents.agent_toolkits import create_retriever_tool
from langchain.document_loaders import DirectoryLoader, TextLoader
from langchain.embeddings import OpenAIEmbeddings
from langchain.memory import ConversationBufferMemory
from langchain.memory.chat_message_histories import DynamoDBChatMessageHistory
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
import os.path
from tools.directory_helper import create_nested_directory
from tools.chat_agent import ChatAgent, RetrieverTool


def load_index_tools(documents_info, repo_path=None):
    tools = []
    for tool_name, tool_info in documents_info.items():
        embeddings = OpenAIEmbeddings()
        if repo_path:
            vectordb = FAISS.load_local(os.path.join(repo_path, tool_info['save_path']), embeddings)
        else:
            vectordb = FAISS.load_local(tool_info['save_path'], embeddings)
        retriever = vectordb.as_retriever()

        tool = create_retriever_tool(
            retriever,
            tool_name,
            tool_info['description']
        )
        tools.append(tool)

    return tools


def vectordb_agent_executor_with_memory(documents_info, system_message_prompt, memory_key="chat_history",
                                        temperature=None, repo_path=None,
                                        model_name=None, verbose=False, user_uuid="DEFAULT",
                                        output_key='output'):
    """Build the resume agent: FAISS retriever tools + a Chat Completions tool-calling loop.

    ``model_name`` defaults to the ``OPENAI_MODEL`` env var (see tools/chat_agent.py).
    ``temperature`` and ``verbose`` are accepted for backward compatibility and ignored:
    current OpenAI reasoning models reject non-default temperatures.
    """
    message_history = DynamoDBChatMessageHistory(table_name="SessionTable", session_id=user_uuid)
    memory = ConversationBufferMemory(
        memory_key=memory_key, chat_memory=message_history, output_key=output_key, return_messages=True,
    )

    tools = [
        RetrieverTool(name=t.name, description=t.description, retriever=t.func.__self__)
        for t in load_index_tools(documents_info, repo_path=repo_path)
    ]

    agent = ChatAgent(tools=tools, system_prompt=system_message_prompt, memory=memory)
    if model_name:
        agent.model = model_name
    return agent


def create_vector_stores(documents_info, text_only=False):
    for tool_name, tool_info in documents_info.items():
        if text_only:
            loader = DirectoryLoader(tool_info['directory_path'], glob="**/*.txt", loader_cls=TextLoader)
        else:
            loader = DirectoryLoader(tool_info['directory_path'])

        documents = loader.load()
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
        texts = text_splitter.split_documents(documents)
        embeddings = OpenAIEmbeddings()
        db = FAISS.from_documents(texts, embeddings)
        path = tool_info['save_path']
        create_nested_directory(path)
        db.save_local(path)
