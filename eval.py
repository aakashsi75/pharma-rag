# import json
# from langchain_chroma import Chroma
# from langchain_huggingface import HuggingFaceEmbeddings
# from sentence_transformers import CrossEncoder

# embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
# vector_store = Chroma(persist_directory='chroma_db',embedding_function=embeddings)
# reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

# with open("questions.json",encoding="utf-8") as f:
#     questions = json.load(f)
    
# hits = 0
# for q in questions:
#     docs = vector_store.similarity_search(q['question'],k=10)
#     pairs = []
#     for i in range(len(docs)):
#         pairs.append((q['question'],docs[i].page_content))
#     scores = reranker.predict(pairs)
#     results = []
#     for i in range(len(docs)):
#         results.append((scores[i],docs[i]))

#     results.sort(key=lambda r : r[0], reverse=True)

#     docs = []
#     for score, doc in results[:4]:
#         docs.append(doc)
        
#     expected = q['paper'] if isinstance(q['paper'],list) else [q['paper']]
#     if any(p in d.metadata['source'] for d in docs for p in expected):
#         hits += 1
#     else:
#         print("\nMISSED:", q["question"], "| expected", q["paper"])
#         for d in docs:
#             print("  got", d.metadata["source"], "-", d.page_content[:150].replace("\n", " "))

# print(f"{hits}/{len(questions)} found")

import json
import time
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from sentence_transformers import CrossEncoder
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from hybrid_search import hybrid_search

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
judge = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

with open("questions.json", encoding="utf-8") as f:
    questions = json.load(f)
    
prompt = PromptTemplate(
    template="""Question: {question}
    
{passages}
Does at least one of these passages contain information that
directly answers the question? Reply with only YES or NO.""",
input_variables=['question','passages']
)
    
parser = StrOutputParser()
    
# judge chain
chain = prompt | judge | parser

hits = 0
for q in questions:
    question = q["question"]

    # 1. retrieve 20, rerank, keep the best 4
    # docs = vector_store.similarity_search(question, k=20)
    docs = hybrid_search(question,20,0.70,0.30)

    junk_markers = ["JOURNAL INFORMATION", "License URL:", "Keywords:", "Funding:"]
    clean = []
    for d in docs:
        is_junk = False
        for m in junk_markers:
            if m in d.page_content:
                is_junk = True
        if not is_junk:
            clean.append(d)
    docs = clean
    
    unique = []
    seen_texts = set()
    for d in docs:
        if d.page_content not in seen_texts:
            seen_texts.add(d.page_content)
            unique.append(d)
    
    docs = unique
    
    pairs = []
    for d in docs:
        pairs.append((question, d.page_content))
    scores = reranker.predict(pairs)

    results = []
    for i in range(len(docs)):
        results.append((scores[i], docs[i]))
    results.sort(key=lambda r: r[0], reverse=True)

    top = []
    for score, doc in results[:4]:
        top.append(doc)

    # 2. put the 4 chunks into one text
    passages = ""
    for n in range(len(top)):
        passages += f"Passage {n + 1}:\n{top[n].page_content}\n\n"

    
    result = chain.invoke({'question':question, 'passages':passages})
    
    verdict = result.strip().upper()

    expect = q["expect_answer"]
    said_yes = verdict.startswith("YES")
    if said_yes == expect:
        hits += 1
    else:
        print("\nWRONG:", question, "| judge said", verdict[:3])
        for d in top:
            print("  got", d.metadata["source"], "-", repr(d.page_content[:150]))

    time.sleep(5)   # stay under the free-tier rate limit

print(f"{hits}/{len(questions)} answerable from the retrieved chunks")