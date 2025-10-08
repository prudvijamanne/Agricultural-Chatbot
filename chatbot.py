from langchain_community.llms import Ollama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import gradio as gr

# configuration
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# use HuggingFace embeddings (free, local)
embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# initiate the model with Ollama
llm = Ollama(model="llama3.2:3b", temperature=0.5)   # make sure you pulled llama3 with ollama run llama3

# connect to the chromadb
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH, 
)

# Set up the vectorstore to be the retriever
num_results = 5
retriever = vector_store.as_retriever(search_kwargs={'k': num_results})

# call this function for every message added to the chatbot
def stream_response(message, history):
    # retrieve the relevant chunks based on the question asked
    docs = retriever.get_relevant_documents(message)

    # 🔎 Debug: Show retrieved chunks
    print("\n🔎 Retrieved knowledge chunks:")
    for i, doc in enumerate(docs, 1):
        print(f"\n--- Chunk {i} ---\n{doc.page_content[:500]}")

    # add all the chunks to 'knowledge'
    knowledge = ""
    for doc in docs:
        knowledge += doc.page_content + "\n\n"

    # make the call to the LLM (including prompt)
    if message:
        partial_message = ""

        rag_prompt = f"""
        You are a helpful assistant for farmers.
        Prefer answering from the "Knowledge" section, but if the answer is not there,
        use your best reasoning to give a clear, farmer-friendly response. 
        Keep answers simple and practical.

        Question: {message}
        Conversation history: {history}
        Knowledge: {knowledge}
        """

        print("\n📝 Final prompt sent to model:\n", rag_prompt)

        # stream the response to the Gradio App
        for response in llm.stream(rag_prompt):
            partial_message += response
            yield partial_message

# initiate the Gradio app
chatbot = gr.ChatInterface(
    stream_response, 
    textbox=gr.Textbox(
        placeholder="Ask me anything about farming, crops, or your PDFs...",
        container=False,
        autoscroll=True,
        scale=7
    ),
)

# launch the Gradio app
chatbot.launch()