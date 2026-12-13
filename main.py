import uvicorn 
import requests
import numpy as np
from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

# =======initialising models=======
OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"

#=======Using models=======
def embed(text):

    response = requests.post(f"{OLLAMA}/api/embed", json = {
                                                    "model" :EMBED_MODEL,
                                                    "input" : text  
                                                    })

    return np.array(response.json()["embeddings"])

def ask_llm(prompt):

    response = requests.post(f"{OLLAMA}/api/chat", json = {
                                                   "model" : CHAT_MODEL,
                                                   "stream": False,
                                                   "messages" : [{"role"    : "user",
                                                                  "content" : prompt}]
                                                    })

    return response.json()["message"]["content"]

#=======chunking=======

chunks = []

for file in Path("docs").glob("*.md"):

    chunks += [para.strip() 
               for para in file.read_text(encoding = "utf-8").split("\n\n")
               if para.strip()]

#=======embeding=======

chunk_vectors = embed(chunks)

print(f"indexed {len(chunks)} chunks\n")

#=======Searching=======

def retrieve(question, k = 5):

    ques = embed([question])[0]

    scores = chunk_vectors @ ques / (np.linalg.norm(chunk_vectors, axis = 1) * np.linalg.norm(ques))

    return [chunks[i] for i in np.argsort(scores)[::-1][:k]]

# ======= FastAPI endpoint=======
app = FastAPI()

class Query(BaseModel):

    question: str

@app.post("/query")
def query(q: Query):

    context = "\n\n".join(retrieve(q.question))

    prompt = f"""Answer the question using ONLY the context below. 
                If the answer isn't in the context say 'I don't Know'
                
                context:
                {context}

                question: {q.question}"""
    
    answer = ask_llm(prompt)

    return {"answer": answer}

# ======= Console menu =======
while True:

    print(""" 

            0.Exit
            1.Ask question
            2.Start API Server

        """)

    try:

        choice = int(input("Enter your choice: "))

    except ValueError:

        print("ValueError: Enter a int value and select from the above options")

        continue

    if choice < 0 or choice > 2:

        print("InvalidOption: Choose from the above option")

        continue

    match choice:

        case 0:

            print("Thanks for using my project!")

            print("Exiting....")

            break

        case 1:

            question = input("Ask: ")
            context = "\n\n".join(retrieve(question))

            prompt = f"""Answer the question using ONLY the context below. 
                        If the answer isn't in the context say 'I don't Know'
                        
                        context:
                        {context}

                        question: {question}"""
            
            print("\n" + ask_llm(prompt) + "\n")

        case 2:

            print("Starting API Server on http://localhost:8000")
            print("POST /query with JSON: {\"question\": \"your question\"}")

            uvicorn.run(app, host = "0.0.0.0", port = 8000)

            break


'''
notes

retrieve function explanation

ques = embed([question])[0] :- Ai model cannot calculate math with words, so we used the embed function
to break the question text into numbers. ember([question]) gives a list of 2D vector but for multiplying
it with chunk_vector which is also a 2D we need 1D vector because the inner dimension allign with each other

scores = chunk_vectors @ ques :- the @ is the symbol for dot products. If the dot product is in high +ve
value, it shows that chunk_vector and ques are pointing on a similar direction but if less or -ve then 
it means they are not pointing in a simillar direction.

(np.linalg.norm(chunk_vectors, axis = 1) * np.linalg.norm(ques)) :- the np.linalg.norm(...) calculate the magnitude of both vectors

dividing the dot product and the magnitude normalize the score between -1 to 1. This prevents longer vectors
to get unfairly high score just because they are long. **This formula is called cosine similarity**
axis = 1 is used to get the length of each individual chunk vector.

return [chunks[i] for i in np.argsort(scores)[::-1][:k]] :- the np.argsort(scores) return the list of
indices sorted from lower similarity score to highest similarity score.

[:k] This takes only the top k which was 5 chunks and return them as a list.

uvicorn is used as an ASGI server to host the fastapi server at /docs swagger ui of fast api
'''
