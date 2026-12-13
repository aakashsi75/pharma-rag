from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import time

# 1. load
docs = DirectoryLoader("data", glob="*.txt", loader_cls=TextLoader,
                       loader_kwargs={"encoding": "utf-8"}).load()

trimmed = 0
for d in docs:
    parts = d.page_content.rsplit("\nReferences",1)
    if len(parts) == 2:
        d.page_content = parts[0]
        trimmed += 1
print("references removed from ", trimmed, " papers")

# 2. split
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
chunks = splitter.split_documents(docs)
print(len(docs), "papers,", len(chunks), "chunks")

merged = []
small = None

for c in chunks:
    if small:
        if small.metadata["source"] == c.metadata["source"]:
            c.page_content = small.page_content + "\n" + c.page_content
        else:
            merged.append(small)
        small = None

    if len(c.page_content) <= 200:
        small = c          # hold it for the next chunk
    else:
        merged.append(c)

if small:
    merged.append(small)
chunks = merged

# 3. embed and store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = Chroma(persist_directory="chroma_db",embedding_function=embeddings)

BATCH = 500


already = db._collection.count()
print(already," chunks already in the database")

start = time.time()
for i in range(already,len(chunks),BATCH):
    t = time.time()
    db.add_documents(chunks[i:i+BATCH])
    print("saved", min(i + BATCH, len(chunks)), "of", len(chunks),
          "|", round(time.time() - t), "seconds")

print("finished in", round(time.time() - start), "seconds")
    
# 4. retrieve
retriever = db.as_retriever(search_kwargs={"k": 4})
for d in retriever.invoke("How does metformin lower blood sugar?"):
    print(d.metadata["source"])
    print(d.page_content[:300], "\n")

