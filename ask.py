from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

load_dotenv()

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector_store = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
retriever = vector_store.as_retriever(search_kwargs={'k':8})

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

docs = vector_store.similarity_search(question,k=4)
context = ('\n\n'.join(f"[{d.metadata['source']}]\n{d.page_content}"for d in docs))

print("Retrieved:", len(docs))
for d in docs:
    print("\n---", d.metadata["source"])
    print(d.page_content[:400])

chain = prompt | llm | parser

result = chain.invoke({'context':context,'question':question})

print(result)