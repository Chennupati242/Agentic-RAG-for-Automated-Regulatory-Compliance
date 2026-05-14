import pymupdf4llm
import re
import os        
import shutil
from langchain_chroma import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Convert PDF to Markdown
print("Scanning PDF")
md_text = pymupdf4llm.to_markdown("regulation.pdf") 

# 2. CLEANING: Remove the "rephrase" noise/metadata
# This regex removes those curly bracket fetch IDs and page headers
clean_text = re.sub(r'\{"contentFetchId":.*?\}', '', md_text)
clean_text = re.sub(r'--- PAGE \d+ ---', '', clean_text)
# Remove excessive newlines
clean_text = "\n".join([line for line in clean_text.split('\n') if line.strip()])

# 3. Chunking the cleaned text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, # Smaller chunks = more precise retrieval
    chunk_overlap=100
)
chunks = text_splitter.create_documents([clean_text])

# 4. Create the Vector Database
print("Creating Clean Vector Database")
# Important: We delete the old DB folder first to avoid mixing clean/dirty data
import shutil
if os.path.exists("./chroma_db"):
    shutil.rmtree("./chroma_db")

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=OllamaEmbeddings(model="llama3.2"),
    persist_directory="./chroma_db"
)

print(f"Ingested {len(chunks)} clean chunks.")