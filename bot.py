"""RSS -> AI rewrite -> Telegram channel.

Same flow as the Make scenario:
  1. RSS: new feed items (one or several feeds)
  2. Text parser: HTML description -> plain text
  3. Text parser: picture of the item
  4. AI: system prompt (prompt.txt) + user message
  5. Router: image found -> photo + text, otherwise text only

Settings come from environment variables (GitHub Secrets / Variables).
"""

import calendar
import json
import os
import re
import sys
import time
from pathlib import Path

import feedparser
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
STATE_FILE = ROOT / "seen.json"
PROMPT_FILE = ROOT / "prompt.txt"

# One or several feeds, separated by spaces, commas or new lines.
RSS_URLS = (os.environ.get("RSS_URL") or "https://kyivindependent.com/news-archive/rss/").replace(",", " ").split()
CHAT_ID = os.environ.get("CHAT_ID") or "@translatedUkraine"
BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")

# Any OpenAI-compatible chat API. Default: Google Gemini free tier.
# Groq: LLM_BASE_URL=https://api.groq.com/openai/v1  LLM_MODEL=llama-3.3-70b-versatile
LLM_BASE_URL = os.environ.get("LLM_BASE_URL") or "https://generativelanguage.googleapis.com/v1beta/openai"
LLM_MODEL = os.environ.get("LLM_MODEL") or "gemini-3.5-flash"
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
IS_GEMINI = "googleapis.com" in LLM_BASE_URL
# If the main model hits its free daily limit or is retired, try these.
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-flash-latest"] if IS_GEMINI else []
MAX_TOKENS = int(os.environ.get("MAX_TOKENS") or 4000)

MAX_POSTS_PER_RUN = int(os.environ.get("MAX_POSTS_PER_RUN") or 5)
MAX_AGE_HOURS = float(os.environ.get("MAX_AGE_HOURS") or 6)  # never post older news
DRY_RUN = os.environ.get("DRY_RUN") == "1"  # print instead of sending to Telegram
DRY_RUN_AI = os.environ.get("DRY_RUN_AI") == "1"  # in DRY_RUN, also call the AI

USER_TEMPLATE = (
    "Ось {text}. Видай мені одразу без зайвих слів готовий пост для телеграм каналу."
    "Джерело інформації ось {link} . Не додавай хештеги."
)

CAPTION_LIMIT = 1024  # Telegram limit for photo captions
MESSAGE_LIMIT = 4096


def load_seen() -> list[str] | None:
    if not STATE_FILE.exists():
        return None
    return json.loads(STATE_FILE.read_text(encoding="utf-8"))


def save_seen(seen: list[str]) -> None:
    STATE_FILE.write_text(json.dumps(seen[-1000:], ensure_ascii=False, indent=1), encoding="utf-8")


def item_id(entry) -> str:
    return entry.get("link") or entry.get("id") or entry.get("title", "")


# Podcasts, videos and opinion pieces are not news: skip them.
SKIP_URL_PARTS = ("/audio/", "/video/", "/videos/", "/podcast", "/commentisfree/", "/opinion/")
SKIP_TAGS = {"opinion", "op-ed", "editorial", "comment", "video", "podcast", "podcasts"}
SKIP_TITLE_PARTS = ("the guardian view", "| editorial", "- the latest", "– the latest", "podcast")


def skip_reason(entry) -> str | None:
    link = entry.get("link", "").lower()
    for part in SKIP_URL_PARTS:
        if part in link:
            return f"url {part}"
    tags = {(t.get("term") or "").strip().lower() for t in entry.get("tags", [])}
    if tags & SKIP_TAGS:
        return f"tag {', '.join(sorted(tags & SKIP_TAGS))}"
    title = entry.get("title", "").lower()
    for part in SKIP_TITLE_PARTS:
        if part in title:
            return f"title '{part}'"
    return None


def item_time(entry) -> float | None:
    t = entry.get("published_parsed") or entry.get("updated_parsed")
    return calendar.timegm(t) if t else None


def item_html(entry) -> str:
    if entry.get("content"):
        return entry.content[0].get("value", "")
    return entry.get("description", "") or entry.get("summary", "")


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for p in soup.find_all(["p", "div", "li", "h1", "h2", "h3"]):
        p.append("\n\n")
    text = re.sub(r"[ \t]+", " ", soup.get_text())
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def bigger_image(url: str) -> str:
    # BBC gives 240px thumbnails; the same picture exists in 976px.
    return re.sub(r"(ichef\.bbci\.co\.uk/ace/standard)/\d+/", r"\1/976/", url)


def find_image(entry, html: str) -> str | None:
    img = BeautifulSoup(html, "html.parser").find("img")
    if img and img.get("src", "").startswith("http"):
        return bigger_image(img["src"])
    media = [m for m in entry.get("media_content", []) + entry.get("media_thumbnail", []) if m.get("url")]
    if media:
        best = max(media, key=lambda m: int(m.get("width") or 0))  # largest size offered
        return bigger_image(best["url"])
    for enc in entry.get("enclosures", []):
        if enc.get("type", "").startswith("image") and enc.get("href"):
            return enc["href"]
    return None


def ask_ai(model: str, system: str, user: str) -> requests.Response:
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_tokens": MAX_TOKENS,
    }
    if IS_GEMINI:
        body["reasoning_effort"] = "low"  # thinking tokens also count towards max_tokens
    return requests.post(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json=body,
        timeout=180,
    )


def rewrite(text: str, link: str) -> str:
    system = PROMPT_FILE.read_text(encoding="utf-8").replace("{link}", link)
    user = USER_TEMPLATE.format(text=text, link=link)
    errors = []
    for model in [LLM_MODEL] + FALLBACK_MODELS:
        for attempt in range(3):
            r = ask_ai(model, system, user)
            if r.status_code >= 500 or (r.status_code == 429 and attempt < 2 and "day" not in r.text.lower()):
                time.sleep(15 * (attempt + 1))  # per-minute limit or outage: wait and retry
                continue
            break
        if r.ok:
            content = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if content:
                return content
            errors.append(f"{model}: empty answer")
            continue
        errors.append(f"{model}: {r.status_code} {r.text[:300]}")
        if r.status_code not in (404, 429):
            break  # bad key etc.: other models won't help
    raise RuntimeError("AI request failed: " + " | ".join(errors))


def to_telegram_markdown(text: str) -> str:
    # Models write **bold**; Telegram's legacy Markdown uses *bold*.
    return re.sub(r"\*\*(.+?)\*\*", r"*\1*", text)


def tg(method: str, payload: dict) -> dict:
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/{method}"
    md = dict(payload, parse_mode="Markdown")
    for key in ("text", "caption"):
        if key in md:
            md[key] = to_telegram_markdown(md[key])
    r = requests.post(url, json=md, timeout=60)
    if r.status_code == 400 and "parse" in r.text.lower():
        # Broken Markdown from the model: send as plain text instead.
        r = requests.post(url, json=payload, timeout=60)
    if r.status_code == 429:
        time.sleep(r.json().get("parameters", {}).get("retry_after", 5) + 1)
        r = requests.post(url, json=payload, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Telegram {method}: {r.status_code} {r.text}")
    return r.json()


def publish(post: str, image: str | None) -> None:
    post = post[:MESSAGE_LIMIT]
    if image:
        try:
            if len(post) <= CAPTION_LIMIT:
                tg("sendPhoto", {"chat_id": CHAT_ID, "photo": image, "caption": post})
                return
            tg("sendPhoto", {"chat_id": CHAT_ID, "photo": image})
        except RuntimeError as e:
            print(f"  photo failed, sending text only: {e}")
    tg("sendMessage", {"chat_id": CHAT_ID, "text": post})


def read_feeds() -> list:
    entries = []
    for url in RSS_URLS:
        feed = feedparser.parse(url, agent="Mozilla/5.0 rss-telegram-bot")
        status = getattr(feed, "status", 200)
        if status >= 400 or (feed.bozo and not feed.entries):
            print(f"Cannot read {url}: HTTP {status} {feed.get('bozo_exception', '')}")
            continue
        print(f"{url}: {len(feed.entries)} items")
        entries += feed.entries
    return entries


def main() -> int:
    entries = read_feeds()
    if not entries:
        return 1

    seen = load_seen()
    if seen is None and not DRY_RUN:
        # First run: remember what is already in the feeds, post only future news
        # (Make's "Watch RSS feed items" starts "from now on" the same way).
        save_seen([item_id(e) for e in entries])
        print(f"First run: marked {len(entries)} existing items as seen.")
        return 0
    seen = seen or []
    seen_set = set(seen)

    now = time.time()
    new, skipped_old, skipped_type = [], 0, 0
    for e in entries:
        if item_id(e) in seen_set:
            continue
        reason = skip_reason(e)
        if reason:
            print(f"  skip ({reason}): {e.get('title', '')[:80]}")
            seen.append(item_id(e))
            seen_set.add(item_id(e))
            skipped_type += 1
            continue
        t = item_time(e)
        if t and now - t > MAX_AGE_HOURS * 3600:
            seen.append(item_id(e))  # e.g. a feed added later: don't post its archive
            skipped_old += 1
            continue
        seen_set.add(item_id(e))
        new.append(e)
    new.sort(key=lambda e: item_time(e) or now)  # oldest first
    if (skipped_old or skipped_type) and not DRY_RUN:
        save_seen(seen)
    print(f"{len(new)} new, {skipped_old} skipped as older than {MAX_AGE_HOURS}h, "
          f"{skipped_type} skipped as podcast/video/opinion.")

    failed = False
    for entry in new[:MAX_POSTS_PER_RUN]:
        html = item_html(entry)
        text = html_to_text(html) or entry.get("title", "")
        title = entry.get("title", "")
        if title and title not in text:
            text = f"{title}\n\n{text}"
        image = find_image(entry, html)
        link = entry.get("link", "")
        print(f"- {title[:90]}\n  image: {image}")

        try:
            if DRY_RUN:
                print("  ---\n" + (rewrite(text, link) if DRY_RUN_AI else text[:300]) + "\n  ---")
                continue
            publish(rewrite(text, link), image)
        except Exception as e:  # keep the item unseen, retry next run
            print(f"  FAILED: {e}")
            failed = True
            break
        seen.append(item_id(entry))
        save_seen(seen)
        time.sleep(3)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
