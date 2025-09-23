
# # app.py phase 2-2: structure as a loop
import os
import gradio as gr
from openai import OpenAI

# Initialize OpenAI client
client = OpenAI()

# --- Tool: simple fake weather lookup ---
def get_weather(city: str) -> str:
    demo_data = {
        "boston": "🌤️ 72°F, partly cloudy",
        "new york": "☔ 65°F, light rain",
        "san francisco": "☀️ 68°F, sunny",
    }
    return demo_data.get(city.lower(), f"Weather data not found for {city}")

# --- Agent logic with loop + step logging ---
def agent_reply(user_message, history, max_steps=3):
    messages = [
        {"role": "system", "content": "You are a helpful assistant. "
                                      "If you want to use a tool, respond with 'TOOL:' and the city. "
                                      "Otherwise, provide the final answer."}
    ]
    for human, bot in history:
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
            city = reply.replace("TOOL:", "").strip()
            tool_result = get_weather(city)

            # Log this step as visible chat message
            steps.append((f"[Step {step+1}] Agent action",
                          f"TOOL call: get_weather('{city}') → {tool_result}"))

            # Feed tool result back to GPT
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "system", "content": f"The weather tool says: {tool_result}"})
            continue

        # Final answer
        steps.append((f"[Step {step+1}] Final answer", reply))
        return steps

    # If no final answer produced
    steps.append(("[Warning]", "Agent stopped without final answer."))
    return steps

# --- Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("## 🤖 GPT Agent with Loop + Step Logs")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [[user_message, None]]

    def bot(history):
        user_message = history[-1][0]
        steps = agent_reply(user_message, history[:-1])
        # Add each step log into the chat
        for step in steps:
            history.append(step)
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, chatbot, chatbot
    )
    clear.click(lambda: None, None, chatbot, queue=False)

# --- Render compatibility: dynamic $PORT ---
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)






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
