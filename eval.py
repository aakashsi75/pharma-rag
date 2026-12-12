import json
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
vector_store = Chroma(persist_directory='chroma_db',embedding_function=embeddings)
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

with open("questions.json",encoding="utf-8") as f:
    questions = json.load(f)
    
hits = 0
for q in questions:
    docs = vector_store.similarity_search(q['question'],k=10)
    pairs = []
    for i in range(len(docs)):
        pairs.append((q['question'],docs[i].page_content))
    scores = reranker.predict(pairs)
    results = []
    for i in range(len(docs)):
        results.append((scores[i],docs[i]))

    results.sort(key=lambda r : r[0], reverse=True)

    docs = []
    for score, doc in results[:4]:
        docs.append(doc)
        
    expected = q['paper'] if isinstance(q['paper'],list) else [q['paper']]
    if any(p in d.metadata['source'] for d in docs for p in expected):
        hits += 1
    else:
        print("\nMISSED:", q["question"], "| expected", q["paper"])
        for d in docs:
            print("  got", d.metadata["source"], "-", d.page_content[:150].replace("\n", " "))

print(f"{hits}/{len(questions)} found")