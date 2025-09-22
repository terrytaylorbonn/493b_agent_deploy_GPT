# app.py
import os
import gradio as gr
from openai import OpenAI

# Make sure you set: export OPENAI_API_KEY="your-key" (in WSL2 shell)
client = OpenAI()

def chat_with_gpt(user_message, history):
    # Convert Gradio history to OpenAI format
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for human, bot in history:
        messages.append({"role": "user", "content": human})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # lightweight hosted GPT model
        messages=messages,
    )
    reply = response.choices[0].message.content
    return reply

with gr.Blocks() as demo:
    gr.Markdown("## 🚀 Simple GPT Agent Demo")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your message")
    clear = gr.Button("Clear")

    def user(user_message, history):
        return "", history + [[user_message, None]]

    def bot(history):
        user_message = history[-1][0]
        reply = chat_with_gpt(user_message, history[:-1])
        history[-1][1] = reply
        return history

    msg.submit(user, [msg, chatbot], [msg, chatbot], queue=False).then(
        bot, chatbot, chatbot
    )
    clear.click(lambda: None, None, chatbot, queue=False)

# Get port from environment variable for Render deployment
port = int(os.environ.get("PORT", 7860))
demo.launch(server_name="0.0.0.0", server_port=port)
