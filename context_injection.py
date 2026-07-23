from pyexpat.errors import messages

from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os
from langchain.messages import SystemMessage, HumanMessage
from pypdf import PdfReader
from pathlib import Path

#This is context injection.
#getting the responses from the llm model based on the injected context of the documents loaded in the system prompt.
#And the user input.
#System prompt and user query in one box called prompt box

#to load the environment variables from .env file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

#initialization of the llm model
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")


#loading the documents from the my_documents folder and extracting their content
def load_documents():
    documents = []
    directory=Path("my_documents")
    for file_path in directory.rglob('*'):
        #extracting the content of the file based on its extension
        if file_path.suffix in ('.txt', '.pdf', '.docx','.md','.PDF'):
            #extracting the pdf content using pypdf library
            if file_path.suffix in ('.pdf','.PDF'):
                content=""
                reader = PdfReader(file_path)
                #iterating through the pages of the pdf and extracting the text and adding to content variable
                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        content += text+"\n"
            else:
                #if extraction not in pdf format, then reading the text content of the file
                content = file_path.read_text() 
            #finally appending the path and content of the file to the documents list    
            documents.append({
                'path': str(file_path),
                'content': content
            })  
    return documents       


#Creating a context string from the list of documents, which will be used in the system prompt for the AI assistant
def create_context(doc_list):
    context=''
    for doc in doc_list:
        context=context+f'{doc["path"]}:----------\n{doc["content"]}------\n\n'                   
    return context  
        
documents = load_documents()
context = create_context(documents)

#taking continuos questions from the user,and providing answers based on the context of the documents loaded in the system prompt
while True:
    messages=[]
    user_input = input("Enter your prompt: ")
    if user_input.lower() in ['exit', 'quit']:
        break
    #system prompt for the AI assistant, which includes the context of the documents loaded in the system
    system_prompt = f'"""You are a helpful ai assistant that gives answers about these documents {context} """'

    #appending the system prompt and user input to the messages list, which will be passed to the llm model for generating a response
    messages.append(SystemMessage(content=system_prompt))
    messages.append(HumanMessage(content=user_input))
   #invoking the llm model with the messages list and printing the response content
    response=llm.invoke(messages)
    print(response)


