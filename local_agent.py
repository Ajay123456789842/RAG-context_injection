from pathlib import Path
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_groq import ChatGroq
import os
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
c=Console()

llm=ChatGroq(
     model="llama-3.3-70b-versatile",
    api_key=os.getenv("GROQ_API_KEY")
    )

def list_directory(path: str='.')-> str:
    """List the files in the current directory."""
    result=""
    items=os.listdir()
    files=[]
    folders=[]
    for item in items:
        if os.path.isdir(item):
            folders.append(item)
        else:   
            files.append(item)
    if folders:
        folders="Folders: "+result+"\n".join(folders)
    if files:
        files="Files: "+result+"\n".join(files)         
    return folders+"\n"+files

def write_file(filepath: str, content: str)-> str:
    """Write content to a file in the current directory."""
    with open(filepath, 'w') as f:
        f.write(content)
    return f"File '{filepath}' created successfully."

def read_file(filepath: str)-> str:
    """Read content from a file in the current directory."""
    if not os.path.exists(filepath):
        return f"File '{filepath}' does not exist."
    with open(filepath, 'r') as f:
        content = f.read()
    return content

def create_directory(path: str)-> str:
    """Create a new directory in the current directory."""
    os.makedirs(path, exist_ok=True)
    return f"Directory '{path}' created successfully."

def append_tofile(filepath: str, content: str)-> str:
    """Append content to a file in the current directory."""
    with open(filepath, 'a') as f:
        f.write(content)
    return f"Content appended to '{filepath}' successfully."

system_prompt="""
You are a coding assistant with access to file system tools.

Rules:
- Use list_directory whenever the user asks about files or folders.
- Use read_file whenever the user asks to inspect an existing file.
- Use write_file whenever the user asks to create a new file.
- Use append_tofile whenever the user asks to append to a file.
- Use create_directory whenever the user asks to create a folder.
- Never invent file contents. Always use the appropriate tool.
- After using a tool, explain what was done in plain English.
 """

agent=create_agent(
    model=llm,
    tools=[list_directory, write_file, read_file, create_directory, append_tofile],
    system_prompt=system_prompt,
)

messages = [
    {
        "role": "system",
        "content": system_prompt
    }
]
while True:
    user_input=input("\nEnter your question: ")
    messages.append({"role": "user", "content": user_input})
    chunks=list(agent.stream({"messages": messages}))
    for chunk in chunks:
        for step,data in chunk.items():
            if step=='model':
                msg=data['messages'][-1]
                print("Message tool call : ",msg.tool_calls)
                if msg.tool_calls:
                    tool=msg.tool_calls[0]['name']
                    message=F"[yellow]🔨 Using tool : [/yellow] [cyan]{tool}[/cyan]"
                    c.print(message)
                else:
                    ai_message=msg.content
                    messages.append({
                        "role":"ai",
                        "content":ai_message
                    })    
            elif step=='tools':
                result=data['messages'][-1].content
                c.print(f"[green]Tool result:[/green]\n [dim]{result}[/dim]")
    markdown=Markdown(ai_message)
    panel_output=Panel(markdown,
                       title="[bold green]AI Response[/bold green]",
                       border_style="green",
                       padding=(1, 2))
    c.print(panel_output)