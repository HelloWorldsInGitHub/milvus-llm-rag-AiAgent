#E:\Pycharm\Data\ultimate_ai_agent\scripts\build_vector_db.py
from agent.rag.document_loader import DocumentLoader
from agent.rag.text_splitter import TextSplitter
from agent.rag.vector_store_faiss import VectorStoreFAISS

loader = DocumentLoader()
splitter = TextSplitter()
vector_store = VectorStoreFAISS()

docs = loader.load_folder_txt("data/docs")

all_chunks = []

for doc in docs:
    chunks = splitter.split_text(doc)
    all_chunks.extend(chunks)

vector_store.add_texts(all_chunks)

print("知识库构建完成")
