from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# step 1:load raw PDF(s)

DATA_PATH="data/"
def load_pdf_files(data):
    loader=DirectoryLoader(data,
                           glob='*.pdf',
                           loader_cls=PyPDFLoader)
    documents=loader.load()

    return documents

documents=load_pdf_files(data=DATA_PATH)
#print("length of PDF pages", len(documents))

#Step 2:Create Chunks

def create_chunks(extracted_data):
    text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,
                                                 chunk_overlap=50)
    text_chunks=text_splitter.split_documents(extracted_data)
    return text_chunks

text_chunks=create_chunks(extracted_data=documents)
print("length of text Chunks",len(text_chunks))

seen = set()
unique_chunks = []
for chunk in text_chunks:
   text = chunk.page_content.strip()
   if text not in seen:
       seen.add(text)
       unique_chunks.append(chunk)

print("Unique chunks:", len(unique_chunks))
text_chunks = unique_chunks

#step 3:Create Vector Embeddings

def get_embedding_model():
    embedding_model=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2",
                                          model_kwargs={"device": "cpu"},
                                          encode_kwargs={"normalize_embeddings": True})
    
    return embedding_model

embedding_model=get_embedding_model()

#Step 4:Store embeddings in FAISS
DB_FAISS_PATH="vectorstore/db_faiss"

BATCH = 5000
db = FAISS.from_documents(text_chunks[:BATCH], embedding_model)

for i in range(BATCH, len(text_chunks), BATCH):
    db.add_documents(text_chunks[i:i + BATCH])
    print("Embedded", min(i + BATCH, len(text_chunks)), "of", len(text_chunks))

db.save_local(DB_FAISS_PATH)

