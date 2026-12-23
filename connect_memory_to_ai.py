import os


from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import RetrievalQA
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#Step 1:Setup LLM(local qwen 3.5 4b model)
llm= ChatOllama(model="qwen-heretic", temperature=0.5, reasoning=True
                )

#Step 2:Connect LLM with FAISS and create chain
DB_FAISS_PATH="vectorstore/db_faiss"
CUSTOM_PROMPT_TEMPLATE="""
Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say you dont know, dont try to make up an answer
Dont provide anything outside of the given context

Context:{context}
Question:{question}

Start the answer directly. No small talk please
"""
def set_custom_prompt(custom_prompt_template):
    prompt=PromptTemplate(template= custom_prompt_template, input_variable=["context","question"])
    return prompt

#load Db
embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                          model_kwargs={"device": "cpu"},
                                          encode_kwargs={"normalize_embeddings": True})
db=FAISS.load_local(DB_FAISS_PATH,embedding_model,allow_dangerous_deserialization=True)

#create QA chain

qa_chain=RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=db.as_retriever(
    search_type="mmr",
    search_kwargs={'k': 6, 'fetch_k': 300},),
    return_source_documents=True,
    chain_type_kwargs={'prompt':set_custom_prompt(CUSTOM_PROMPT_TEMPLATE)}
)

#Now invoke with a single query

user_query=input("write Query Here:")
response=qa_chain.invoke({'query':user_query})
print("Result", response["result"])
print("SOURCE DOCUMENTS: ", response["source_documents"])

# DEBUG: send the same prompt directly and show the raw reply
docs = response["source_documents"]
context = "\n\n".join(d.page_content for d in docs)
raw = llm.invoke(CUSTOM_PROMPT_TEMPLATE.format(context=context, question=user_query))

print("\nCONTENT:", repr(raw.content))
print("EXTRA:", raw.additional_kwargs)
print("META:", raw.response_metadata)