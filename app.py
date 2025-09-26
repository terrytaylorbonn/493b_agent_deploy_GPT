
# app.py (Phase 4-2: FastAPI Agent Backend)
# updated version from GPT for P4-3b

import os
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI()

# --- TOOLS ---
def get_weather(city: str) -> str:
    demo_data = {
        "boston": "🌤️ 72°F, partly cloudy",
        "new york": "☔ 65°F, light rain",
        "san francisco": "☀️ 68°F, sunny",
    }
    return demo_data.get(city.lower(), f"Weather data not found for {city}")

def calculator(expression: str) -> str:
    try:
        result = eval(expression, {"__builtins__": {}})
        return str(result)
    except Exception as e:
        return f"Calculator error: {e}"

def read_file(path: str) -> str:
    try:
        with open(path, "r") as f:
            return f.read()[:500] + "..."
    except Exception as e:
        return f"File error: {e}"

def web_search_ddg(query: str) -> str:
    try:
        url = "https://api.duckduckgo.com/"
        params = {"q": query, "format": "json", "no_redirect": 1, "no_html": 1}
        resp = requests.get(url, params=params, timeout=10).json()
        if resp.get("AbstractText"):
            return resp["AbstractText"]
        elif resp.get("RelatedTopics"):
            topics = [t.get("Text", "") for t in resp["RelatedTopics"][:3] if t.get("Text")]
            return " | ".join(topics) if topics else "No detailed results."
        return f"No results found for {query}"
    except Exception as e:
        return f"DuckDuckGo error: {e}"

def web_search_tavily(query: str) -> str:
    try:
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            return "Tavily API key not set."
        url = "https://api.tavily.com/search"
        headers = {"Authorization": f"Bearer {api_key}"}
        data = {"query": query, "num_results": 3}
        resp = requests.post(url, headers=headers, json=data).json()
        if "results" in resp:
            return "\n".join([r.get("content", "") for r in resp["results"]])
        return f"No results found for {query}"
    except Exception as e:
        return f"Tavily error: {e}"

TOOLS = {
    "get_weather": get_weather,
    "calculator": calculator,
    "read_file": read_file,
    "web_search_ddg": web_search_ddg,
    "web_search_tavily": web_search_tavily,
}

# --- Agent logic ---
def agent_reply(user_message, history, max_steps=4):
    messages = [
        {"role": "system", "content": "You are a helpful assistant with access to tools.\n\n"
                                      "Available tools:\n"
                                      "- get_weather | <city>\n"
                                      "- calculator | <expression>\n"
                                      "- read_file | <path>\n"
                                      "- web_search_ddg | <query>\n"
                                      "- web_search_tavily | <query>\n"
                                      "When you want to use a tool, respond EXACTLY as:\n"
                                      "TOOL: tool_name | argument"}
    ]
    for human, bot in history:
        if human is not None and bot is not None:
            messages.append({"role": "user", "content": human})
            messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": user_message})

    steps = []
    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
        )
        reply = response.choices[0].message.content

        if reply.startswith("TOOL:"):
            try:
                tool_call = reply.replace("TOOL:", "").strip()
                tool_name, arg = [x.strip() for x in tool_call.split("|", 1)]
                if tool_name in TOOLS:
                    result = TOOLS[tool_name](arg)
                    steps.append(f"[Step {step+1}] {tool_name}('{arg}') → {result}")
                    messages.append({"role": "assistant", "content": reply})
                    messages.append({"role": "system", "content": f"The tool {tool_name} returned: {result}"})
                    continue
                else:
                    steps.append(f"[Error] Unknown tool: {tool_name}")
                    return steps
            except Exception as e:
                steps.append(f"[Error] Tool parse error: {e}")
                return steps

        # Final answer
        steps.append(f"[Step {step+1}] Final answer: {reply}")
        return steps

    steps.append("[Warning] Agent stopped without final answer.")
    return steps

# --- FastAPI app ---
app = FastAPI()

# Add CORS middleware
# OLD (local only):
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# NEW (local + deployed frontend):
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # ⚠️ in production, replace "*" with your Vercel/Render frontend URLs
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# P4-3c CORS

ALLOW_ORIGINS = os.getenv("ALLOW_ORIGINS", "https://four93b-frontend.onrender.com").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOW_ORIGINS],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



class ChatRequest(BaseModel):
    message: str
    history: list[list[str]] = []

class ChatResponse(BaseModel):
    steps: list[str]

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    print(f"Received request: message='{req.message}', history={req.history}")
    steps = agent_reply(req.message, req.history)
    return {"steps": steps}

@app.get("/")
def root():
   return {"message": "🤖 Multi-Tool Agent API is running!"}





# # app.py (Phase 3-1 Multi-Tool Agent)

# import os
# import gradio as gr
# from openai import OpenAI
# import requests

# # Initialize OpenAI client
# client = OpenAI()

# # --- TOOLS ---

# def get_weather(city: str) -> str:
#     demo_data = {
#         "boston": "🌤️ 72°F, partly cloudy",
#         "new york": "☔ 65°F, light rain",
#         "san francisco": "☀️ 68°F, sunny",
#     }
#     return demo_data.get(city.lower(), f"Weather data not found for {city}")

# def calculator(expression: str) -> str:
#     try:
#         result = eval(expression, {"__builtins__": {}})
#         return str(result)
#     except Exception as e:
#         return f"Calculator error: {e}"

# def read_file(path: str) -> str:
#     try:
#         with open(path, "r") as f:
#             return f.read()[:500] + "..."
#     except Exception as e:
#         return f"File error: {e}"

# def web_search_ddg(query: str) -> str:
#     """Search using DuckDuckGo instant answer API"""
#     try:
#         url = "https://api.duckduckgo.com/"
#         params = {
#             "q": query, 
#             "format": "json", 
#             "no_redirect": 1, 
#             "no_html": 1,
#             "skip_disambig": 1
#         }
#         resp = requests.get(url, params=params, timeout=10)
#         resp.raise_for_status()
#         data = resp.json()
        
#         # Try multiple fields for results
#         if data.get("AbstractText"):
#             return f"📄 {data['AbstractText']}"
#         elif data.get("Abstract"):
#             return f"📄 {data['Abstract']}"
#         elif data.get("Definition"):
#             return f"📚 {data['Definition']}"
#         elif data.get("DefinitionText"):
#             return f"📚 {data['DefinitionText']}"
#         elif data.get("RelatedTopics") and len(data["RelatedTopics"]) > 0:
#             topics = [topic.get("Text", "") for topic in data["RelatedTopics"][:3] if topic.get("Text")]
#             if topics:
#                 return f"🔍 Related info: " + " | ".join(topics)
        
#         return f"⚠️ No detailed results found for '{query}' via DuckDuckGo API. This API has limited coverage for general searches."
#     except Exception as e:
#         return f"❌ DuckDuckGo search error: {str(e)}"

# def web_search_tavily(query: str) -> str:
#     try:
#         api_key = os.environ.get("TAVILY_API_KEY")
#         if not api_key:
#             return "Tavily API key not set. Please set TAVILY_API_KEY env variable."
#         url = "https://api.tavily.com/search"
#         headers = {"Authorization": f"Bearer {api_key}"}
#         data = {"query": query, "num_results": 3}
#         resp = requests.post(url, headers=headers, json=data).json()
#         if "results" in resp:
#             return "\n".join([r.get("content", "") for r in resp["results"]])
#         return f"No results found for {query}"
#     except Exception as e:
#         return f"Tavily error: {e}"

# # Tool registry
# TOOLS = {
#     "get_weather": get_weather,
#     "calculator": calculator,
#     "read_file": read_file,
#     "web_search_ddg": web_search_ddg,
#     "web_search_tavily": web_search_tavily,
# }

# # --- Agent logic with loop + multiple tools ---
# def agent_reply(user_message, history, max_steps=4):
#     messages = [
#         {"role": "system", "content": "You are a helpful assistant with access to tools. "
#                                       "When users ask for information, searches, or need tools, use them appropriately.\n\n"
#                                       "Available tools:\n"
#                                       "- get_weather | <city> (for weather information)\n"
#                                       "- calculator | <math expression> (for calculations)\n"
#                                       "- read_file | <path> (to read local files)\n"
#                                       "- web_search_ddg | <query> (to search for information online)\n"
#                                       "- web_search_tavily | <query> (alternative web search)\n\n"
#                                       "When you want to use a tool, respond EXACTLY in this format:\n"
#                                       "TOOL: tool_name | argument\n\n"
#                                       "Examples:\n"
#                                       "- User: 'Search for Albert Einstein' → TOOL: web_search_ddg | Albert Einstein\n"
#                                       "- User: 'What's 25 * 34?' → TOOL: calculator | 25 * 34\n"
#                                       "- User: 'Weather in Boston?' → TOOL: get_weather | Boston"}
#     ]
#     for human, bot in history:
#         if human is not None and bot is not None:
#             messages.append({"role": "user", "content": human})
#             messages.append({"role": "assistant", "content": bot})
#     messages.append({"role": "user", "content": user_message})

#     steps = []
#     for step in range(max_steps):
#         response = client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=messages,
#         )
#         reply = response.choices[0].message.content
        
#         # Debug: Log what the agent is thinking
#         if not reply:
#             steps.append((f"[Step {step+1}] Error", "GPT returned empty response"))
#             return steps

#         if reply.startswith("TOOL:"):
#             try:
#                 tool_call = reply.replace("TOOL:", "").strip()
#                 tool_name, arg = [x.strip() for x in tool_call.split("|", 1)]
#                 if tool_name in TOOLS:
#                     result = TOOLS[tool_name](arg)
#                     steps.append((f"[Step {step+1}] Agent action",
#                                   f"{tool_name}('{arg}') → {result}"))
#                     # Add tool result to GPT context
#                     messages.append({"role": "assistant", "content": reply})
#                     messages.append({"role": "system", "content": f"The tool {tool_name} returned: {result}"})
#                     continue
#                 else:
#                     steps.append((f"[Step {step+1}] Error", f"Unknown tool: {tool_name}"))
#                     return steps
#             except Exception as e:
#                 steps.append((f"[Step {step+1}] Error", f"Tool parse error: {e}"))
#                 return steps

#         # Final answer
#         steps.append((f"[Step {step+1}] Final answer", reply))
#         return steps

#     steps.append(("[Warning]", "Agent stopped without final answer."))
#     return steps

# # --- Gradio UI ---
# with gr.Blocks() as demo:
#     gr.Markdown("## 🤖 Multi-Tool GPT Agent (Phase 3)")
#     chatbot = gr.Chatbot()
#     msg = gr.Textbox(label="Your message")
#     clear = gr.Button("Clear")

#     def user(user_message, history):
#         return "", history + [[user_message, None]]

#     def bot(history):
#         user_message = history[-1][0]
#         steps = agent_reply(user_message, history[:-1])
#         for step in steps:
#             history.append(step)
#         return history

#     msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
#         bot, chatbot, chatbot
#     )
#     clear.click(lambda: None, None, chatbot, queue=False)

# # --- Render compatibility ---
# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 7860))
#     demo.launch(server_name="0.0.0.0", server_port=port)



# # # app.py phase 2-2: structure as a loop
# import os
# import gradio as gr
# from openai import OpenAI

# # Initialize OpenAI client
# client = OpenAI()

# # --- Tool: simple fake weather lookup ---
# def get_weather(city: str) -> str:
#     demo_data = {
#         "boston": "🌤️ 72°F, partly cloudy",
#         "new york": "☔ 65°F, light rain",
#         "san francisco": "☀️ 68°F, sunny",
#     }
#     return demo_data.get(city.lower(), f"Weather data not found for {city}")

# # --- Agent logic with loop + step logging ---
# def agent_reply(user_message, history, max_steps=3):
#     messages = [
#         {"role": "system", "content": "You are a helpful assistant. "
#                                       "If you want to use a tool, respond with 'TOOL:' and the city. "
#                                       "Otherwise, provide the final answer."}
#     ]
#     for human, bot in history:
#         messages.append({"role": "user", "content": human})
#         messages.append({"role": "assistant", "content": bot})
#     messages.append({"role": "user", "content": user_message})

#     steps = []
#     for step in range(max_steps):
#         response = client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=messages,
#         )
#         reply = response.choices[0].message.content

#         if reply.startswith("TOOL:"):
#             city = reply.replace("TOOL:", "").strip()
#             tool_result = get_weather(city)

#             # Log this step as visible chat message
#             steps.append((f"[Step {step+1}] Agent action",
#                           f"TOOL call: get_weather('{city}') → {tool_result}"))

#             # Feed tool result back to GPT
#             messages.append({"role": "assistant", "content": reply})
#             messages.append({"role": "system", "content": f"The weather tool says: {tool_result}"})
#             continue

#         # Final answer
#         steps.append((f"[Step {step+1}] Final answer", reply))
#         return steps

#     # If no final answer produced
#     steps.append(("[Warning]", "Agent stopped without final answer."))
#     return steps

# # --- Gradio UI ---
# with gr.Blocks() as demo:
#     gr.Markdown("## 🤖 GPT Agent with Loop + Step Logs")
#     chatbot = gr.Chatbot()
#     msg = gr.Textbox(label="Your message")
#     clear = gr.Button("Clear")

#     def user(user_message, history):
#         return "", history + [[user_message, None]]

#     def bot(history):
#         user_message = history[-1][0]
#         steps = agent_reply(user_message, history[:-1])
#         # Add each step log into the chat
#         for step in steps:
#             history.append(step)
#         return history

#     msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
#         bot, chatbot, chatbot
#     )
#     clear.click(lambda: None, None, chatbot, queue=False)

# # --- Render compatibility: dynamic $PORT ---
# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 7860))
#     demo.launch(server_name="0.0.0.0", server_port=port)






# # # app.py phase 2: GPT agent with a simple weather tool
# # import gradio as gr
# # from openai import OpenAI
# import os
# import gradio as gr
# from openai import OpenAI

# # Initialize OpenAI client
# client = OpenAI()

# # --- Tool: simple fake weather lookup (replace with API later) ---
# def get_weather(city: str) -> str:
#     # In a real case, you’d call an API like OpenWeatherMap
#     demo_data = {
#         "boston": "🌤️ 72°F, partly cloudy",
#         "new york": "☔ 65°F, light rain",
#         "san francisco": "☀️ 68°F, sunny",
#     }
#     return demo_data.get(city.lower(), f"Weather data not found for {city}")

# # --- Agent logic ---
# def agent_reply(user_message, history):
#     # Build conversation context
#     messages = [{"role": "system", "content": "You are a helpful assistant. "
#                                               "If asked about weather, respond with 'TOOL:' and the city."}]
#     for human, bot in history:
#         messages.append({"role": "user", "content": human})
#         messages.append({"role": "assistant", "content": bot})
#     messages.append({"role": "user", "content": user_message})

#     # Ask GPT what to do
#     response = client.chat.completions.create(
#         model="gpt-4o-mini",
#         messages=messages,
#     )
#     reply = response.choices[0].message.content

#     # --- Tool calling convention ---
#     if reply.startswith("TOOL:"):
#         city = reply.replace("TOOL:", "").strip()
#         tool_result = get_weather(city)

#         # Let GPT turn the tool result into a final answer
#         followup = client.chat.completions.create(
#             model="gpt-4o-mini",
#             messages=messages + [
#                 {"role": "assistant", "content": reply},
#                 {"role": "system", "content": f"The weather tool says: {tool_result}"}
#             ],
#         )
#         return followup.choices[0].message.content

#     return reply

# # --- Gradio UI ---
# with gr.Blocks() as demo:
#     gr.Markdown("## 🌐 GPT Agent with Weather Tool")
#     chatbot = gr.Chatbot()
#     msg = gr.Textbox(label="Your message")
#     clear = gr.Button("Clear")

#     def user(user_message, history):
#         return "", history + [[user_message, None]]

#     def bot(history):
#         user_message = history[-1][0]
#         reply = agent_reply(user_message, history[:-1])
#         history[-1][1] = reply
#         return history

#     msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
#         bot, chatbot, chatbot
#     )
#     clear.click(lambda: None, None, chatbot, queue=False)

# # --- Render compatibility: bind to dynamic $PORT ---
# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 7860))
# demo.launch(server_name="0.0.0.0", server_port=port)



# # Make sure you set: export OPENAI_API_KEY="your-key" (in WSL2 shell)
# client = OpenAI()

# def chat_with_gpt(user_message, history):
#     # Convert Gradio history to OpenAI format
#     messages = [{"role": "system", "content": "You are a helpful assistant."}]
#     for human, bot in history:
#         messages.append({"role": "user", "content": human})
#         messages.append({"role": "assistant", "content": bot})
#     messages.append({"role": "user", "content": user_message})

#     response = client.chat.completions.create(
#         model="gpt-4o-mini",  # lightweight hosted GPT model
#         messages=messages,
#     )
#     reply = response.choices[0].message.content
#     return reply

# with gr.Blocks() as demo:
#     gr.Markdown("## 🚀 Simple GPT Agent Demo")
#     chatbot = gr.Chatbot()
#     msg = gr.Textbox(label="Your message")
#     clear = gr.Button("Clear")

#     def user(user_message, history):
#         return "", history + [[user_message, None]]

#     def bot(history):
#         user_message = history[-1][0]
#         reply = chat_with_gpt(user_message, history[:-1])
#         history[-1][1] = reply
#         return history

#     msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
#         bot, chatbot, chatbot
#     )
#     clear.click(lambda: None, None, chatbot, queue=False)

# # Get port from environment variable for Render deployment
# port = int(os.environ.get("PORT", 7860))
# demo.launch(server_name="0.0.0.0", server_port=port)
