from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnableSequence, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, START, END
from langchain_core.documents import Document
from typing import TypedDict, List


load_dotenv()

#document loading
loader1 = PyMuPDFLoader('/Users/pulkit/Documents/Product Portfolio/Corrective rag/documents/book1.pdf')
loader2 = PyMuPDFLoader('/Users/pulkit/Documents/Product Portfolio/Corrective rag/documents/book2.pdf')
loader3 = PyMuPDFLoader('/Users/pulkit/Documents/Product Portfolio/Corrective rag/documents/book3.pdf')

doc1 = loader1.load()
doc2 = loader2.load()
doc3 = loader3.load()

documents = []
documents.extend(doc1)
documents.extend(doc2)
documents.extend(doc3)

#embedegging model
embeddings = OpenAIEmbeddings()

#chunking
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
chunks = splitter.split_documents(documents=documents)

print(len(chunks))

#vectorstore
vector_store = FAISS.from_documents(chunks, embeddings)
retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 20})



class State(TypedDict):
    question: str
    docs: List[Document]
    answer: str


def retrieve(state: State):
    question = state['question']
    output = retriever.invoke(question)
    return {'docs': output}

def generate(state: State):
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    context_data = format_docs(state['docs'])
    
    
    prompt = PromptTemplate(
    template="Answer the question from the given context only. If the context is not enough, say you dont know. \n Question: {question} \n Context: {context}",
    input_variables=['context', 'question'])
    
    parser = StrOutputParser()
    model = ChatOpenAI(model='gpt-4o-mini')
    
    chain = prompt | model | parser
    
    result = chain.invoke({'question': state['question'], 'context': context_data})

    return {'answer': result}


#graph

graph = StateGraph(State)
graph.add_node('retreive', retrieve)
graph.add_node('generate', generate)

graph.add_edge(START, 'retreive')
graph.add_edge('retreive', 'generate')
graph.add_edge('generate', END)

workflow = graph.compile()

initial_state = {'question': 'who is the author of book 3?'}

print(workflow.invoke(initial_state)['answer'])



# print(doc1[0].page_content[:1000])
# print(doc2[0].page_content[:1000])
# print(doc3[0].page_content[:1000])