#!/usr/bin/env python3
"""
Highlight key parts of long-form blog posts in yellow for easier reading.

- Launch its own Chromium browser via Playwright.

AI selection uses OpenAI Responses API when configured; otherwise a local heuristic
selects salient sentences.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List

from dotenv import load_dotenv
from playwright.sync_api import Browser, BrowserContext, Page, sync_playwright


MIN_BLOCK_CHARS = 80
MAX_BLOCKS_FOR_MODEL = 140
DEFAULT_MAX_HIGHLIGHTS = 12
MODEL_OPTIONS = ["gpt-5-mini", "gpt-5.1", "gpt-5.2"]

STOPWORDS = {
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
}


@dataclass
class Block:
    id: str
    text: str


@dataclass
class Highlight:
    quote: str
    block_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Highlight key text in long-form pages. "
            "Use --connect-cdp to edit a page in an existing browser."
        )
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="Target page URL. Optional in --connect-cdp mode if a page is already open.",
    )
    parser.add_argument(
        "--connect-cdp",
        help="CDP endpoint for an already running Chromium/Chrome (example: http://127.0.0.1:9222).",
    )
    parser.add_argument(
        "--strategy",
        choices=["auto", "ai", "heuristic"],
        default="auto",
        help="How highlights are selected (default: auto).",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_OPTIONS,
        default=None,
        help="OpenAI model for AI highlighting. If omitted, you'll be prompted in AI mode.",
    )
    parser.add_argument(
        "--ai-timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds for AI selection requests (default: 30).",
    )
    parser.add_argument(
        "--max-highlights",
        type=int,
        default=DEFAULT_MAX_HIGHLIGHTS,
        help=f"Maximum number of highlights (default: {DEFAULT_MAX_HIGHLIGHTS}).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run browser headless. Defaults to headed mode.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Wait for Enter before closing when launching its own browser.",
    )
    return parser.parse_args()


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def prompt_for_url() -> str:
    while True:
        try:
            url = input("Enter target URL: ").strip()
        except EOFError as exc:
            raise SystemExit("URL is required when not using --connect-cdp.") from exc
        if url:
            return url
        print("URL cannot be empty.", file=sys.stderr)


def prompt_for_model(default_model: str) -> str:
    print("Choose model:")
    for idx, name in enumerate(MODEL_OPTIONS, start=1):
        suffix = " (default)" if name == default_model else ""
        print(f"  {idx}) {name}{suffix}")

    while True:
        try:
            value = input(
                f"Model [1-{len(MODEL_OPTIONS)}] (default {default_model}): "
            ).strip()
        except EOFError:
            return default_model

        if not value:
            return default_model
        if value.isdigit():
            index = int(value)
            if 1 <= index <= len(MODEL_OPTIONS):
                return MODEL_OPTIONS[index - 1]
        if value in MODEL_OPTIONS:
            return value
        print("Invalid selection. Choose 1, 2, or 3.", file=sys.stderr)


def collect_blocks(page: Page, min_chars: int) -> List[Block]:
    raw_blocks = page.evaluate(
        """
        ({ minChars }) => {
          const selectors = [
            "article p",
            "main p",
            "[role='main'] p",
            ".post-content p",
            ".entry-content p",
            ".article-content p",
            "p"
          ];
          const seen = new Set();
          const nodes = [];

          for (const selector of selectors) {
            for (const el of document.querySelectorAll(selector)) {
              if (!seen.has(el)) {
                seen.add(el);
                nodes.push(el);
              }
            }
          }

          const result = [];
          let idx = 0;
          for (const el of nodes) {
            const style = window.getComputedStyle(el);
            if (style.display === "none" || style.visibility === "hidden") {
              continue;
            }
            const text = (el.innerText || el.textContent || "").replace(/\\s+/g, " ").trim();
            if (text.length < minChars) continue;
            const id = `hl-block-${idx++}`;
            el.setAttribute("data-hl-block-id", id);
            result.push({ id, text });
            if (result.length >= 300) break;
          }
          return result;
        }
        """,
        {"minChars": min_chars},
    )
    return [Block(id=it["id"], text=normalize_space(it["text"])) for it in raw_blocks]


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    if len(parts) == 1:
        parts = re.split(r"(?<=\.)\s+", text)
    return [normalize_space(p) for p in parts if normalize_space(p)]


def heuristic_highlights(blocks: List[Block], max_highlights: int) -> List[Highlight]:
    candidates: List[Highlight] = []
    for block in blocks:
        for sentence in split_sentences(block.text):
            if 40 <= len(sentence) <= 300:
                candidates.append(Highlight(quote=sentence, block_id=block.id))

    if not candidates:
        return []

    token_counts: Counter = Counter()
    for c in candidates:
        words = re.findall(r"[a-z]{3,}", c.quote.lower())
        token_counts.update(w for w in words if w not in STOPWORDS)

    scored = []
    for idx, c in enumerate(candidates):
        words = [w for w in re.findall(r"[a-z]{3,}", c.quote.lower()) if w not in STOPWORDS]
        if not words:
            continue
        score = sum(token_counts[w] for w in words) / (len(words) ** 0.6)
        score += min(len(c.quote), 220) / 500.0
        scored.append((score, idx, c))

    if not scored:
        return []

    scored.sort(key=lambda item: item[0], reverse=True)
    selected = sorted(scored[:max_highlights], key=lambda item: item[1])
    return [item[2] for item in selected]


def ai_highlights(
    blocks: List[Block],
    max_highlights: int,
    model: str,
    api_key: str,
    timeout_seconds: float,
) -> tuple[List[Highlight], int]:
    # Lazy imports so heuristic-only usage does not require these packages at runtime.
    from openai import OpenAI
    from pydantic import BaseModel, Field

    client = OpenAI(api_key=api_key)
    if not hasattr(client.responses, "parse"):
        raise RuntimeError(
            "OpenAI SDK does not support structured outputs via responses.parse. "
            "Please upgrade the openai package."
        )

    class ParsedHighlight(BaseModel):
        block_id: str = ""
        quote: str = ""

    class ParsedResponse(BaseModel):
        highlights: List[ParsedHighlight] = Field(default_factory=list)

    model_blocks = blocks[:MAX_BLOCKS_FOR_MODEL]
    if not model_blocks:
        return [], 0

    system_prompt = (
        "You identify high-value passages in long-form articles for easier reading. "
        "Pick concrete, informative excerpts."
    )
    print(f"AI single-call mode: sending {len(model_blocks)} paragraphs in one request.", flush=True)
    model_input = [{"id": b.id, "text": b.text[:900]} for b in model_blocks]
    user_prompt = (
        f"From the paragraphs below, select up to {max_highlights} highlights.\n"
        "Rules:\n"
        "1) Each highlight must include block_id.\n"
        "2) quote should be an exact contiguous substring from that block's text.\n"
        "3) Keep each quote 8-35 words.\n"
        "4) Prefer key claims, definitions, numbers, or important conclusions.\n"
        f"Paragraphs:\n{json.dumps(model_input, ensure_ascii=True)}"
    )

    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": [{"type": "input_text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "input_text", "text": user_prompt}]},
        ],
        text_format=ParsedResponse,
        timeout=timeout_seconds,
    )
    parsed = getattr(response, "output_parsed", None)
    if parsed is None:
        raise ValueError("Model returned no structured output.")

    highlights: List[Highlight] = []
    for item in parsed.highlights:
        block_id = item.block_id.strip()
        quote = normalize_space(item.quote)
        if not block_id and not quote:
            continue
        highlights.append(Highlight(quote=quote, block_id=block_id))
        if len(highlights) >= max_highlights:
            break
    return highlights, 1


def recover_quote_from_block(block: Block, quote: str) -> str:
    quote = normalize_space(quote)
    if quote and quote.lower() in block.text.lower():
        return quote

    quote_terms = {
        w for w in re.findall(r"[a-z]{4,}", quote.lower()) if w not in STOPWORDS
    }
    best_sentence = ""
    best_overlap = 0
    for sentence in split_sentences(block.text):
        if len(sentence) < 25:
            continue
        sentence_terms = {
            w for w in re.findall(r"[a-z]{4,}", sentence.lower()) if w not in STOPWORDS
        }
        overlap = len(quote_terms & sentence_terms)
        if overlap > best_overlap:
            best_overlap = overlap
            best_sentence = sentence
    if best_sentence:
        return best_sentence

    for sentence in split_sentences(block.text):
        if 25 <= len(sentence) <= 280:
            return sentence
    return ""


def sanitize_highlights(
    highlights: List[Highlight],
    blocks: List[Block],
    max_highlights: int,
) -> List[Highlight]:
    block_by_id = {block.id: block for block in blocks}
    normalized_blocks = [(block.id, block.text.lower()) for block in blocks]
    cleaned: List[Highlight] = []
    seen = set()

    for highlight in highlights:
        block_id = highlight.block_id.strip()
        quote = normalize_space(highlight.quote)

        block = block_by_id.get(block_id)
        if block is None and quote:
            quote_lower = quote.lower()
            for candidate_id, candidate_text in normalized_blocks:
                if quote_lower in candidate_text:
                    block_id = candidate_id
                    block = block_by_id[candidate_id]
                    break
        if block is None:
            continue

        quote = recover_quote_from_block(block, quote)
        key = (block_id, quote.lower() if quote else "__block__")
        if key in seen:
            continue
        seen.add(key)

        cleaned.append(Highlight(quote=quote, block_id=block_id))
        if len(cleaned) >= max_highlights:
            break
    return cleaned


def apply_highlights(page: Page, highlights: List[Highlight]) -> Dict[str, int]:
    payload = [{"quote": h.quote, "block_id": h.block_id} for h in highlights if h.quote or h.block_id]
    return page.evaluate(
        """
        ({ highlights }) => {
          const styleId = "ai-highlight-style";
          if (!document.getElementById(styleId)) {
            const style = document.createElement("style");
            style.id = styleId;
            style.textContent = `
              mark.ai-highlight {
                background: #fff176;
                color: inherit;
                padding: 0.03em 0.05em;
                border-radius: 0.15em;
              }
              .ai-highlight-block {
                background: #fff8b0;
                border-radius: 0.2em;
              }
            `;
            document.head.appendChild(style);
          }

          const forbiddenParents = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "MARK", "TEXTAREA", "INPUT"]);

          const markInRoot = (root, quote) => {
            if (!root || !quote) return 0;
            const cleanQuote = quote.trim();
            if (!cleanQuote) return 0;

            const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
            const textNodes = [];
            while (walker.nextNode()) {
              textNodes.push(walker.currentNode);
            }

            let hits = 0;
            for (const node of textNodes) {
              const parent = node.parentElement;
              if (!parent || forbiddenParents.has(parent.tagName)) continue;
              const original = node.nodeValue || "";
              if (!original.trim()) continue;

              const lower = original.toLowerCase();
              const target = cleanQuote.toLowerCase();
              if (!lower.includes(target)) continue;

              let start = 0;
              let idx = lower.indexOf(target, start);
              const frag = document.createDocumentFragment();
              while (idx !== -1) {
                frag.appendChild(document.createTextNode(original.slice(start, idx)));
                const mark = document.createElement("mark");
                mark.className = "ai-highlight";
                mark.textContent = original.slice(idx, idx + cleanQuote.length);
                frag.appendChild(mark);
                hits += 1;
                start = idx + cleanQuote.length;
                idx = lower.indexOf(target, start);
              }
              frag.appendChild(document.createTextNode(original.slice(start)));
              parent.replaceChild(frag, node);
            }
            return hits;
          };

          let quoteMatches = 0;
          let blockFallbacks = 0;

          for (const h of highlights) {
            const root =
              h.block_id
                ? document.querySelector(`[data-hl-block-id="${CSS.escape(h.block_id)}"]`)
                : (document.querySelector("article, main, [role='main']") || document.body);

            const hits = markInRoot(root, h.quote);
            quoteMatches += hits;

            if (hits === 0 && root) {
              root.classList.add("ai-highlight-block");
              blockFallbacks += 1;
            }
          }
          return { quoteMatches, blockFallbacks, requested: highlights.length };
        }
        """,
        {"highlights": payload},
    )


def pick_page_for_cdp(browser: Browser, url: str | None) -> Page:
    existing_pages: List[Page] = []
    for context in browser.contexts:
        existing_pages.extend(context.pages)

    if url:
        for page in existing_pages:
            if page.url == url or url in page.url:
                return page

    for page in existing_pages:
        if page.url and not page.url.startswith("about:blank"):
            return page

    context: BrowserContext
    if browser.contexts:
        context = browser.contexts[0]
    else:
        context = browser.new_context()
    page = context.new_page()
    if url:
        page.goto(url, wait_until="domcontentloaded", timeout=60000)
    return page


def resolve_url(args: argparse.Namespace) -> str | None:
    if args.url:
        return args.url
    if args.connect_cdp:
        return None
    if not sys.stdin.isatty():
        raise SystemExit("URL is required when not using --connect-cdp.")
    return prompt_for_url()


def resolve_model(args: argparse.Namespace, strategy: str) -> str:
    if strategy != "ai":
        return MODEL_OPTIONS[0]
    if args.model:
        return args.model

    env_model = os.getenv("OPENAI_MODEL", "").strip()
    default_model = env_model if env_model in MODEL_OPTIONS else MODEL_OPTIONS[0]
    if sys.stdin.isatty():
        return prompt_for_model(default_model)
    return default_model


def main() -> int:
    load_dotenv()
    args = parse_args()
    args.url = resolve_url(args)

    api_key = os.getenv("OPENAI_API_KEY", "").strip()

    if args.strategy == "ai" and not api_key:
        raise SystemExit("OPENAI_API_KEY is required for --strategy ai.")

    strategy = args.strategy
    if strategy == "auto":
        strategy = "ai" if api_key else "heuristic"
    selected_model = resolve_model(args, strategy)

    launched_local_browser = False

    with sync_playwright() as playwright:
        if args.connect_cdp:
            browser = playwright.chromium.connect_over_cdp(args.connect_cdp)
            page = pick_page_for_cdp(browser, args.url)
            if args.url and page.url != args.url:
                page.goto(args.url, wait_until="domcontentloaded", timeout=60000)
        else:
            browser = playwright.chromium.launch(headless=args.headless)
            launched_local_browser = True
            context = browser.new_context(viewport={"width": 1280, "height": 920})
            page = context.new_page()
            page.goto(args.url, wait_until="domcontentloaded", timeout=60000)

        page.wait_for_timeout(1200)

        print("Collecting page text blocks...", flush=True)
        blocks = collect_blocks(page, MIN_BLOCK_CHARS)
        if not blocks:
            if launched_local_browser:
                browser.close()
            raise SystemExit("No long text blocks found. Try a blog/article page.")
        print(f"Found {len(blocks)} candidate blocks.", flush=True)

        highlights: List[Highlight]
        mode_used = strategy
        api_calls_total = 0
        print(f"Selecting highlights with strategy={strategy}...", flush=True)
        if strategy == "ai":
            print(f"Using model={selected_model}", flush=True)
            try:
                highlights, api_calls_total = ai_highlights(
                    blocks=blocks,
                    max_highlights=max(1, args.max_highlights),
                    model=selected_model,
                    api_key=api_key,
                    timeout_seconds=max(1.0, args.ai_timeout),
                )
                if not highlights:
                    print(
                        "AI produced no usable highlights; falling back to heuristic selection.",
                        file=sys.stderr,
                    )
                    mode_used = "heuristic"
                    highlights = heuristic_highlights(
                        blocks, max_highlights=max(1, args.max_highlights)
                    )
            except Exception as exc:  # noqa: BLE001
                print(
                    f"AI selection failed ({exc}). Falling back to heuristic selection.",
                    file=sys.stderr,
                )
                mode_used = "heuristic"
                highlights = heuristic_highlights(blocks, max_highlights=max(1, args.max_highlights))
        else:
            highlights = heuristic_highlights(blocks, max_highlights=max(1, args.max_highlights))

        highlights = sanitize_highlights(
            highlights=highlights,
            blocks=blocks,
            max_highlights=max(1, args.max_highlights),
        )
        if not highlights:
            if launched_local_browser:
                browser.close()
            raise SystemExit("No highlight candidates were produced.")

        print("Applying highlights to page...", flush=True)
        result = apply_highlights(page, highlights)
        print(
            "Highlights applied.",
            f"mode={mode_used}",
            f"api_calls={api_calls_total}",
            f"requested={result['requested']}",
            f"quote_matches={result['quoteMatches']}",
            f"block_fallbacks={result['blockFallbacks']}",
        )

        # Keep launched browser open for reading if requested or when headed.
        if launched_local_browser:
            should_wait = args.wait or not args.headless
            if should_wait:
                try:
                    input("Press Enter to close the browser...")
                except EOFError:
                    print(
                        "No interactive stdin detected; keeping browser open for 20 seconds.",
                        file=sys.stderr,
                    )
                    page.wait_for_timeout(20000)
            browser.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
