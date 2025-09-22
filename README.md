# 🚀 Simple GPT Agent Demo

A simple web-based chat application powered by OpenAI's GPT model and built with Gradio.

## Features

- Interactive chat interface using Gradio
- Integration with OpenAI's GPT-4o-mini model
- Chat history preservation during conversation
- Clean and simple web UI

## Prerequisites

- Python 3.7+
- OpenAI API key

## Installation

1. Clone this repository:
   ```bash
   git clone <your-repo-url>
   cd 493b_agent_GPT_2
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Set up your OpenAI API key:
   ```bash
   export OPENAI_API_KEY="your-openai-api-key-here"
   ```

## Usage

1. Make sure your virtual environment is activated
2. Set your OpenAI API key as an environment variable
3. Run the application:
   ```bash
   python3 app.py
   ```
4. Open your web browser and navigate to the provided local URL (usually `http://127.0.0.1:7860`)
5. Start chatting with the GPT agent!

## Configuration

The application uses the `gpt-4o-mini` model by default. You can modify the model in `app.py` if needed.

## Project Structure

```
493b_agent_GPT_2/
├── app.py              # Main application file
├── requirements.txt    # Python dependencies
├── .gitignore         # Git ignore file
├── .venv/             # Virtual environment (not tracked)
└── README.md          # This file
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is open source and available under the [MIT License](LICENSE).