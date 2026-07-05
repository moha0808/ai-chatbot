from fastapi import FastAPI, HTTPException, Form, UploadFile, File, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from models import ChatRequest, ChatSession, ChatMessage, UserCreate, UserResponse, Token
from database import chat_collection, user_collection
from llm import generate_chat_response
from bson import ObjectId
import json
from datetime import datetime, timedelta
from typing import Optional
import io
import PyPDF2
from auth import get_password_hash, verify_password, create_access_token, get_current_user, ACCESS_TOKEN_EXPIRE_MINUTES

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

@app.post("/api/auth/signup", response_model=UserResponse)
async def signup(user: UserCreate):
    existing_user = await user_collection.find_one({"email": user.email})
    if existing_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    
    user_dict = user.model_dump() if hasattr(user, "model_dump") else user.dict()
    user_dict["hashed_password"] = get_password_hash(user_dict.pop("password"))
    user_dict["created_at"] = datetime.utcnow()
    
    result = await user_collection.insert_one(user_dict)
    new_user = await user_collection.find_one({"_id": result.inserted_id})
    new_user["id"] = str(new_user["_id"])
    return new_user

@app.post("/api/auth/login", response_model=Token)
async def login(form_data: OAuth2PasswordRequestForm = Depends()):
    user = await user_collection.find_one({"email": form_data.username})
    if not user or not verify_password(form_data.password, user["hashed_password"]):
        raise HTTPException(status_code=401, detail="Incorrect email or password")
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": str(user["_id"])}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/api/auth/me", response_model=UserResponse)
async def read_users_me(current_user: dict = Depends(get_current_user)):
    return current_user

@app.get("/api/sessions")
async def get_sessions(current_user: dict = Depends(get_current_user)):
    sessions = []
    async for session in chat_collection.find({"user_id": current_user["id"]}).sort("updated_at", -1):
        sessions.append(session_helper(session))
    return sessions

@app.get("/api/sessions/{session_id}")
async def get_session(session_id: str, current_user: dict = Depends(get_current_user)):
    session = await chat_collection.find_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
    if session:
        return session_helper(session)
    raise HTTPException(status_code=404, detail="Session not found")

@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str, current_user: dict = Depends(get_current_user)):
    result = await chat_collection.delete_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
    if result.deleted_count == 1:
        return {"status": "success"}
    raise HTTPException(status_code=404, detail="Session not found")


@app.post("/api/chat")
async def chat_endpoint(
    session_id: Optional[str] = Form(None),
    message: str = Form(...),
    model: str = Form("llama3"),
    file: Optional[UploadFile] = File(None),
    current_user: dict = Depends(get_current_user)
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
        session = await chat_collection.find_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
        if not session:
            raise HTTPException(status_code=404, detail="Session not found")
    else:
        # Create new session
        title = message[:30] + "..." if len(message) > 30 else message
        new_session = {
            "title": title,
            "user_id": current_user["id"],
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
    model: str = Form("llama3"),
    current_user: dict = Depends(get_current_user)
):
    session = await chat_collection.find_one({"_id": ObjectId(session_id), "user_id": current_user["id"]})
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
