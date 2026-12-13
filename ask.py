from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from sentence_transformers import CrossEncoder
from dotenv import load_dotenv
from hybrid_search import hybrid_search

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings)

prompt = PromptTemplate(
    template="""Answer only from the context. Cite the source file after each claim.
If the context is not enough, say you don't know.

Context:
{context}

Question: {question}""",
    input_variables=['context','question']
)

parser = StrOutputParser()

llm = ChatGoogleGenerativeAI(
    model='gemini-3.8-flash'
)

question = 'How does metformin lower blood sugar?'

# retriever = vector_store.as_retriever(search_kwargs={'k':20})
# docs = retriever.invoke(question)

docs = hybrid_search(question,20,0.70,0.30)

unique = []
seen_texts = set()
for d in docs:
    if d.page_content not in seen_texts:
        seen_texts.add(d.page_content)
        unique.append(d)
    
docs = unique
# docs = vector_store.similarity_search(question,k=4)

reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")

pairs = [(question,d.page_content) for d in docs]
scores = reranker.predict(pairs)

results = []
for i in range(len(docs)):
    results.append((scores[i],docs[i]))

    
results.sort(key=lambda r : r[0], reverse=True)

docs = []
for score, doc in results[:4]:
    docs.append(doc)

context = ('\n\n'.join(f"[{d.metadata['source']}]\n{d.page_content}"for d in docs))

print("Retrieved:", len(docs))
for d in docs:
    print("\n---", d.metadata["source"])
    print(d.page_content[:400])

chain = prompt | llm | parser

result = chain.invoke({'context':context,'question':question})

print(result)