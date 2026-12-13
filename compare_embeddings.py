import random
from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import time

tests = [
    ("For which prediabetic patients might metformin be considered?", "high-risk subjects"),
    ("How do impaired fasting glucose and impaired glucose tolerance differ?", "110 and 125 mg/dl"),
]

# 1. pick papers: every paper containing a test phrase + 300 random ones
files = sorted(Path("data").glob("*.txt"))
must = []
for f in files:
    text = " ".join(f.read_text(encoding="utf-8").lower().split())
    for q, phrase in tests:
        if phrase in text:
            must.append(f)
random.seed(1)
chosen = list(set(must + random.sample(files, 300)))
print(len(chosen), "papers, of which", len(set(must)), "contain a test phrase")

# 2. chunk them
docs = []
for f in chosen:
    d = TextLoader(str(f), encoding="utf-8").load()[0]
    d.page_content = d.page_content.split("\nReferences")[0]
    docs.append(d)
chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150).split_documents(docs)
chunks = [c for c in chunks if len(c.page_content) > 200]
print(len(chunks), "chunks")

# 3. test each model on the same chunks
models = ["sentence-transformers/all-MiniLM-L6-v2",
          "BAAI/bge-base-en-v1.5",
          "BAAI/bge-m3"]

for n in range(len(models)):
    model = models[n]
    t = time.time()
    emb = HuggingFaceEmbeddings(
        model_name=model,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"batch_size": 16},
    )
    db = Chroma.from_documents(chunks, emb, collection_name=f"test{n}")
    print("\n", model, "-", round(time.time() - t), "seconds for", len(chunks), "chunks")

    for q, phrase in tests:
        results = db.similarity_search(q, k=100)
        rank = None
        for i in range(len(results)):
            if phrase in " ".join(results[i].page_content.lower().split()):
                rank = i + 1
                break
        print("  rank", rank if rank else ">100", "-", q[:50])