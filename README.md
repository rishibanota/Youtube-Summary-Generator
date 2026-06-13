# 🎬 YouTube Summary Generator

Generate concise, structured summaries of any YouTube video directly from its transcript — powered by your choice of LLM provider.

## ✨ Features

- **Multi-Provider Support** — Works with **OpenRouter** (free), **OpenAI**, **Google Gemini**, **Anthropic Claude**, **DeepSeek**, and **Qwen**. Just set a key — the script auto-detects which one to use.
- **Instant Summaries** — Get a well-structured summary (overview, key points, detailed breakdown, takeaways) from any YouTube video.
- **Large Video Support** — Automatically chunks long transcripts that exceed model input limits and merges partial summaries into one cohesive result.
- **Flexible Input** — Pass a video ID or a full YouTube URL.
- **Multi-language** — Supports any transcript language available on YouTube (defaults to English & Hindi).

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/rishibanota/Youtube-Summary-Generator.git
cd Youtube-Summary-Generator
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up your API key

Create a `.env` file in the project root with **at least one** API key:

```env
# Set any ONE (or more) of these — the first available key is auto-selected.
OPENROUTER_API_KEY=your_key      # Free tier available — https://openrouter.ai/
OPENAI_API_KEY=your_key          # https://platform.openai.com/api-keys
GEMINI_API_KEY=your_key          # Free tier — https://aistudio.google.com/apikey
ANTHROPIC_API_KEY=your_key       # https://console.anthropic.com/
DEEPSEEK_API_KEY=your_key        # https://platform.deepseek.com/
QWEN_API_KEY=your_key            # https://dashscope.aliyun.com/
```

### 4. Run it

```bash
# Auto-select provider (uses the first key found)
python main.py -v dQw4w9WgXcQ

# Use a full YouTube URL
python main.py -v "https://www.youtube.com/watch?v=dQw4w9WgXcQ"

# Force a specific provider
python main.py -v dQw4w9WgXcQ -m gemini

# Specify transcript languages
python main.py -v dQw4w9WgXcQ -l en,es,fr -m openai
```

## 📖 Usage

```
usage: main.py [-h] -v VIDEO [-l LANGUAGES] [-m MODEL]

Generate a concise summary of any YouTube video from its transcript.

options:
  -h, --help            show this help message and exit
  -v VIDEO, --video VIDEO
                        YouTube video ID or full URL
  -l LANGUAGES, --languages LANGUAGES
                        Comma-separated language codes (default: en,hi)
  -m MODEL, --model MODEL
                        Force a specific provider: OpenRouter, OpenAI, Gemini,
                        Anthropic, DeepSeek, Qwen

Examples:
  python main.py -v dQw4w9WgXcQ
  python main.py -v 'https://youtu.be/dQw4w9WgXcQ' -m gemini
  python main.py -v dQw4w9WgXcQ -l en,es -m openai
```

## 🤖 Supported Providers

| Provider   | Env Variable        | Default Model              | Free Tier? |
| ---------- | ------------------- | -------------------------- | ---------- |
| OpenRouter | `OPENROUTER_API_KEY` | `openai/gpt-oss-120b:free` | ✅ Yes      |
| OpenAI     | `OPENAI_API_KEY`     | `gpt-4o-mini`              | ❌ Paid     |
| Gemini     | `GEMINI_API_KEY`     | `gemini-2.0-flash`         | ✅ Yes      |
| Anthropic  | `ANTHROPIC_API_KEY`  | `claude-sonnet-4-20250514`        | ❌ Paid     |
| DeepSeek   | `DEEPSEEK_API_KEY`   | `deepseek-chat`            | ❌ Paid     |
| Qwen       | `QWEN_API_KEY`      | `qwen-plus`                | ❌ Paid     |

> **Auto-detection priority** follows the order shown above. Set multiple keys and the first one found is used — or override with `-m`.

## 🧠 How It Works

1. **Fetch Transcript** — Uses `youtube-transcript-api` to pull the video's transcript.
2. **Chunk (if needed)** — If the transcript exceeds ~100k characters, it's split into manageable chunks at sentence boundaries.
3. **Summarise** — Each chunk is sent to the selected LLM with a structured prompt.
4. **Merge** — For multi-chunk transcripts, partial summaries are merged into one final summary via a second LLM pass.

## 📁 Project Structure

```
Youtube-Summary-Generator/
├── main.py              # Main script
├── requirements.txt     # Python dependencies
├── .env                 # API keys (not tracked by git)
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## ⚙️ Configuration

You can tweak constants at the top of `main.py`:

| Constant              | Default    | Description                                    |
| ---------------------- | ---------- | ---------------------------------------------- |
| `MAX_CHARS_PER_CHUNK`  | `100,000`  | Max characters per transcript chunk (~25k tokens) |
| `REQUEST_TIMEOUT`      | `120`      | HTTP request timeout in seconds                |

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or submit pull requests.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
