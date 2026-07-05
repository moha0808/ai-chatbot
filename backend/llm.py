import ollama

async def generate_chat_response(messages: list, model: str = "llama3"):
    """
    Sends the chat history to Ollama and yields the response stream.
    """
    try:
        formatted_messages = [{"role": msg.role, "content": msg.content} for msg in messages]
        
        response = ollama.chat(
            model=model,
            messages=formatted_messages,
            stream=True
        )
        
        for chunk in response:
            if 'message' in chunk and 'content' in chunk['message']:
                yield chunk['message']['content']
    except Exception as e:
        yield f"Error communicating with Ollama: {str(e)}"
