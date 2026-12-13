import re
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from langchain_chroma import Chroma

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = Chroma(persist_directory='chroma_db',embedding_function=embeddings)

def words(text):
    return re.findall(r"\w+",text.lower())

texts = []
metas = []
PAGE = 5000
offset = 0
while True:
    page = vector_store.get(include=["documents", "metadatas"],
                            limit=PAGE, offset=offset)
    if len(page["documents"]) == 0:
        break
    texts.extend(page["documents"])
    metas.extend(page["metadatas"])
    offset += PAGE

tokenized = []
for t in texts:
    tokenized.append(words(t))

bm_25 = BM25Okapi(tokenized)
print("keyword index ready:", len(texts), "chunks")

def hybrid_search(question,k,vector_weight,keyword_weight):
    #1 vector search
    vector_docs = vector_store.similarity_search(question,k=k)
    
    #2 keyword search
    scores = bm_25.get_scores(words(question))
    best = sorted(range(len(scores)), key=lambda i : scores[i],reverse=True)[:k]
    keyword_docs = []
    for idx in best:
        keyword_docs.append(Document(page_content=texts[idx],metadata=metas[idx]))
    
    points = {}
    doc_of = {}

    for results,weight in [[vector_docs,vector_weight],[keyword_docs,keyword_weight]]:
        for position in range(len(results)):
            doc = results[position]
            text = doc.page_content
            points[text] = points.get(text,0) + weight*1/(60 + position)
            doc_of[text] = doc
            
    ordered = sorted(points,key=lambda t : points[t], reverse=True)
    final = []
    for t in ordered[:k]:
        final.append(doc_of[t])
    return final
        
        