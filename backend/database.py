# pyrefly: ignore [missing-import]
from motor.motor_asyncio import AsyncIOMotorClient
import os

MONGO_DETAILS = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
client = AsyncIOMotorClient(MONGO_DETAILS)
database = client.chatbot_db
chat_collection = database.get_collection("sessions")
user_collection = database.get_collection("users")
