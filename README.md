# Highlight Read Browser

Python program to make long blog posts easier to read by highlighting key text in yellow.

It supports:
- Launching its own browser with Playwright.
- AI-based selection using OpenAI Responses API

## Preview

![Placeholder preview](static/img/image.png)

## 1) Setup

Make a .env file with your OpenAI API key:

```bash
OPENAI_API_KEY=your-api-key-here
```

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

## 2) Run (own browser)

```bash
python highlight_blog.py
```

You can also pass a URL directly:

```bash
python highlight_blog.py "https://example.com/blog-post" --ai-timeout 20
```


## Notes

- The script injects `<mark>` tags and CSS on the page (DevTools-style DOM edit).
- If exact quote matching fails, it falls back to highlighting the paragraph block.
- In AI mode, the script sends the full extracted article in one API call.
- AI extraction uses OpenAI Structured Outputs (`responses.parse` + Pydantic schema).
- Running `python highlight_blog.py` with no URL prompts you to enter the URL.
