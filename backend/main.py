from fastapi import FastAPI, HTTPException, Form, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from models import ChatRequest, ChatSession, ChatMessage
from database import chat_collection
from llm import generate_chat_response
from bson import ObjectId
import json
from datetime import datetime
from typing import Optional
import io
import PyPDF2

app = FastAPI(title="AI Chatbot API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allow all origins for local dev
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Helper to format Mongo _id to string id
def session_helper(session) -> dict:
    session["id"] = str(session["_id"])
    del session["_id"]
    return session

@app.get("/api/sessions")
async def get_sessions():
    sessions = []
    async for session in chat_collection.find().sort("updated_at", -1):
        sessions.append(session_helper(session))
    return sessions

@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str):
    session = await chat_collection.find_one({"_id": ObjectId(session_id)})
    if session:
        return session_helper(session)
    raise HTTPException(status_code=404, detail="Session not found")

@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    result = await chat_collection.delete_one({"_id": ObjectId(session_id)})
    if result.deleted_count == 1:
        return {"status": "success"}
    raise HTTPException(status_code=404, detail="Session not found")


@app.post("/api/chat")
async def chat_endpoint(
    session_id: Optional[str] = Form(None),
    message: str = Form(...),
    model: str = Form("llama3"),
    file: Optional[UploadFile] = File(None)
):
    # Process file if present
    file_context = ""
    if file:
        if file.filename.endswith(".pdf"):
            pdf_reader = PyPDF2.PdfReader(io.BytesIO(await file.read()))
            for page in pdf_reader.pages:
                file_context += page.extract_text() + "\n"
            file_context = f"\n\n[Attached File: {file.filename}]\n{file_context}\n"
        elif file.filename.endswith(".txt") or file.filename.endswith(".md"):
            content = await file.read()
            file_context = f"\n\n[Attached File: {file.filename}]\n{content.decode('utf-8')}\n"

    final_message = message + file_context

    # 1. Fetch or create session
    if session_id and session_id != "null":
        session = await chat_collection.find_one({"_id": ObjectId(session_id)})
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        # Create new session
        title = message[:30] + "..." if len(message) > 30 else message
        new_session = {
            "title": title,
            "messages": [],
            "created_at": datetime.utcnow(),
            "updated_at": datetime.utcnow()
        }
        result = await chat_collection.insert_one(new_session)
        session = await chat_collection.find_one({"_id": result.inserted_id})
        session_id = str(result.inserted_id)

    # 2. Append user message to session
    user_message = ChatMessage(role="user", content=final_message)
    await chat_collection.update_one(
        {"_id": ObjectId(session_id)},
        {
            "$push": {"messages": user_message.dict()},
            "$set": {"updated_at": datetime.utcnow()}
        }
    )

    # 3. Stream LLM response
    # Re-fetch messages for LLM context
    updated_session = await chat_collection.find_one({"_id": ObjectId(session_id)})
    messages_for_llm = [ChatMessage(**msg) for msg in updated_session["messages"]]

    async def stream_generator():
        full_response = ""
        # stream tokens
        async for token in generate_chat_response(messages_for_llm, model):
            full_response += token
            yield json.dumps({"token": token}) + "\n"
        
        # after stream finishes, save assistant message
        assistant_message = ChatMessage(role="assistant", content=full_response)
        await chat_collection.update_one(
            {"_id": ObjectId(session_id)},
            {
                "$push": {"messages": assistant_message.dict()},
                "$set": {"updated_at": datetime.utcnow()}
            }
        )
        # Yield the session ID at the very end so frontend knows which session this is
        yield json.dumps({"session_id": session_id, "done": True}) + "\n"

    return StreamingResponse(stream_generator(), media_type="application/x-ndjson")

@app.put("/api/chat/edit")
async def edit_chat_endpoint(
    session_id: str = Form(...),
    message_index: int = Form(...),
    new_message: str = Form(...),
    model: str = Form("llama3")
):
    session = await chat_collection.find_one({"_id": ObjectId(session_id)})
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    
    # Truncate messages up to the index, then append new message
    messages = session.get("messages", [])
    if message_index < 0 or message_index >= len(messages):
        raise HTTPException(status_code=400, detail="Invalid message index")
    
    truncated_messages = messages[:message_index]
    
    user_msg = ChatMessage(role="user", content=new_message)
    truncated_messages.append(user_msg.dict())
    
    await chat_collection.update_one(
        {"_id": ObjectId(session_id)},
        {
            "$set": {
                "messages": truncated_messages,
                "updated_at": datetime.utcnow()
            }
        }
    )
    
    messages_for_llm = [ChatMessage(**msg) for msg in truncated_messages]

    async def stream_generator():
        full_response = ""
        async for token in generate_chat_response(messages_for_llm, model):
            full_response += token
            yield json.dumps({"token": token}) + "\n"
        
        assistant_message = ChatMessage(role="assistant", content=full_response)
        await chat_collection.update_one(
            {"_id": ObjectId(session_id)},
            {
                "$push": {"messages": assistant_message.dict()},
                "$set": {"updated_at": datetime.utcnow()}
            }
        )
        yield json.dumps({"session_id": session_id, "done": True}) + "\n"

    return StreamingResponse(stream_generator(), media_type="application/x-ndjson")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
