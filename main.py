from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
import os
load_dotenv()

envValue = os.getenv('HUGGING_FACE_API_KEY')
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    task="conversational",
    do_sample=False,
    repetition_penalty=1.03,
    huggingfacehub_api_token= envValue
)

model = ChatHuggingFace(llm = llm)

video_id = "106DaA8WdHg"

ytt = YouTubeTranscriptApi()

try:
    transcript = ytt.fetch(video_id)
    full_text = " ".join([snippet.text for snippet in transcript]) 
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=20)
    chunks = splitter.create_documents([full_text])
    #print(chunks)
    #print(len(chunks))

except TranscriptsDisabled:
    print("Transcripts are disabled for this video")
except Exception as e:
    print(f"Unexpected error: {e}")


vector_store = FAISS.from_documents(chunks, embedding)

#print(vector_store.index_to_docstore_id)
#print(vector_store.get_by_ids(['bc845927-12a0-4f52-bb31-f9d1e9488522']))

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={'k':5})
context_retriver = retriever.invoke("What is earnings?")

prompt = PromptTemplate(
    template="""
    You are a helpful assistant.    
    Answer only from provided transcript context
    if context is insufficient, just say Dont know.

    {context}
    Question: {question} 
    """,
    input_variables=['context', 'question']
)

question = "Is the topic life time earnings discussed in this topic?if yes, what is discussed"

retrieved_docs = retriever.invoke(question)

context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)


final_prompt = prompt.invoke({"context": context_text, "question": question })
answer = model.invoke(final_prompt)
#print(answer.content)

def format_docs(retrieved_docs):
  context_text = "\n\n".join(doc.page_content for doc in retrieved_docs)
  return context_text


parallel_chain = RunnableParallel({
    'context': retriever | RunnableLambda(format_docs),
    'question': RunnablePassthrough()    
})

parallel_chain.invoke('who is software developer')
parser = StrOutputParser()

main_chain = parallel_chain | prompt | model | parser

print(main_chain.invoke('Can you summarize the video'))