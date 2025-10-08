import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4

# configuration
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# use HuggingFace embeddings (free, local)
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# initiate the vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)

# load all PDF documents from the data folder
loader = PyPDFDirectoryLoader(DATA_PATH)
raw_documents = loader.load()

print(f"📂 Found {len(raw_documents)} pages of text from PDFs in {DATA_PATH}")

# split the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # bigger chunks → keeps tables intact
    chunk_overlap=200,
    length_function=len,
    is_separator_regex=False,
)

chunks = text_splitter.split_documents(raw_documents)

# show chunks per file
file_counts = {}
for doc in chunks:
    fname = os.path.basename(doc.metadata.get("source", "Unknown"))
    file_counts[fname] = file_counts.get(fname, 0) + 1

print("📝 Chunks created per file:")
for fname, count in file_counts.items():
    print(f"   - {fname}: {count} chunks")

# create unique IDs for each chunk
uuids = [str(uuid4()) for _ in range(len(chunks))]

# add chunks to vector store
vector_store.add_documents(documents=chunks, ids=uuids)

print("✅ All documents ingested into Chroma DB successfully!")