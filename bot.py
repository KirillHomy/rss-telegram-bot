"""RSS -> AI rewrite -> Telegram channel.

Same flow as the Make scenario:
  1. RSS: new items from the feeds in feeds.txt
  2. Text parser: HTML description -> plain text
  3. Text parser: picture of the item (or the article's og:image)
  4. AI: system prompt (prompt.txt) + user message, written in Ukrainian
  5. Router: image found -> photo + text, otherwise text only

Extra on top of Make: only-Ukraine filter for general feeds, skip of podcasts /
videos / opinion, skip of stories the channel already covered, daily post cap.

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
RECENT_FILE = ROOT / "recent.json"  # what was posted lately: for duplicates and the daily cap
PROMPT_FILE = ROOT / "prompt.txt"
FEEDS_FILE = ROOT / "feeds.txt"

# RSS_URL (space separated) overrides feeds.txt; every feed there is taken whole.
RSS_URL = os.environ.get("RSS_URL", "").replace(",", " ").split()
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
MAX_POSTS_PER_DAY = int(os.environ.get("MAX_POSTS_PER_DAY") or 40)
MAX_AGE_HOURS = float(os.environ.get("MAX_AGE_HOURS") or 6)  # never post older news
DEDUP_HOURS = 24  # compare with what was posted in this window
DRY_RUN = os.environ.get("DRY_RUN") == "1"  # print instead of sending to Telegram
DRY_RUN_AI = os.environ.get("DRY_RUN_AI") == "1"  # in DRY_RUN, also call the AI

USER_TEMPLATE = (
    "Ось {text}. Видай мені одразу без зайвих слів готовий пост для телеграм каналу."
    "Джерело інформації ось {link} . Не додавай хештеги."
)
DEDUP_TEMPLATE = (
    "\n\nЗа останню добу в каналі вже були пости на ці теми:\n{recent}\n"
    "Якщо ця новість про ту саму подію, що й один з цих постів, і не додає суттєво нових фактів, "
    "відповідай лише одним словом SKIP і більше нічого."
)

# Mentions of Ukraine in English, Ukrainian, Russian, German, French, Spanish, Italian, Polish.
UKRAINE_RE = re.compile(
    r"ukrain|ucrain|україн|украин|kyiv|kiev|kiew|kijów|kyjiw|zelensk|selensk|zelensky|зеленськ|зеленск",
    re.I,
)

# Podcasts, videos and opinion pieces are not news: skip them.
SKIP_URL_PARTS = ("/audio/", "/video/", "/videos/", "/podcast", "/commentisfree/", "/opinion/", "/opinions/")
SKIP_TAGS = {"opinion", "op-ed", "editorial", "comment", "video", "podcast", "podcasts", "meinung", "kommentar"}
SKIP_TITLE_PARTS = ("the guardian view", "| editorial", "- the latest", "– the latest", "podcast")

CAPTION_LIMIT = 1024  # Telegram limit for photo captions
MESSAGE_LIMIT = 4096
UA = "Mozilla/5.0 (compatible; rss-telegram-bot)"


# ---------- state ----------

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_seen(seen: list[str]) -> None:
    STATE_FILE.write_text(json.dumps(seen[-3000:], ensure_ascii=False, indent=1), encoding="utf-8")


def load_recent() -> list[dict]:
    cutoff = time.time() - DEDUP_HOURS * 3600
    return [r for r in (load_json(RECENT_FILE) or []) if r["t"] > cutoff]


def save_recent(recent: list[dict]) -> None:
    RECENT_FILE.write_text(json.dumps(recent, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- feeds ----------

def load_feeds() -> list[tuple[str, bool]]:
    """[(url, only_ukraine)]"""
    if RSS_URL:
        return [(u, False) for u in RSS_URL]
    feeds = []
    for line in FEEDS_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.split("#")[0].split()
        if not parts:
            continue
        mode = parts[1].lower() if len(parts) > 1 else "все"
        feeds.append((parts[0], mode in ("украина", "україна", "ukraine", "фильтр")))
    return feeds


def read_feeds() -> list:
    entries = []
    for url, only_ukraine in load_feeds():
        try:
            feed = feedparser.parse(url, agent=UA)
        except Exception as e:
            print(f"Cannot read {url}: {e}")
            continue
        status = getattr(feed, "status", 200)
        if status >= 400 or (feed.bozo and not feed.entries):
            print(f"Cannot read {url}: HTTP {status} {feed.get('bozo_exception', '')}")
            continue
        print(f"{url}: {len(feed.entries)} items{' (only Ukraine)' if only_ukraine else ''}")
        for e in feed.entries:
            e["_only_ukraine"] = only_ukraine
        entries += feed.entries
    return entries


def item_id(entry) -> str:
    return entry.get("link") or entry.get("id") or entry.get("title", "")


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
    if entry.get("_only_ukraine"):
        text = entry.get("title", "") + " " + html_to_text(item_html(entry))
        if not UKRAINE_RE.search(text):
            return "not about Ukraine"
    return None


# ---------- picture ----------

def bigger_image(url: str) -> str:
    # BBC gives 240px thumbnails; the same picture exists in 976px.
    return re.sub(r"(ichef\.bbci\.co\.uk/ace/standard)/\d+/", r"\1/976/", url)


def page_image(link: str) -> str | None:
    """og:image of the article itself, for feeds without pictures."""
    if not link.startswith("http"):
        return None
    try:
        r = requests.get(link, headers={"User-Agent": UA}, timeout=10)
        if not r.ok:
            return None
        soup = BeautifulSoup(r.text[:300_000], "html.parser")
        for attrs in ({"property": "og:image"}, {"name": "twitter:image"}):
            tag = soup.find("meta", attrs=attrs)
            if tag and tag.get("content", "").startswith("http"):
                return tag["content"]
    except requests.RequestException:
        pass
    return None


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
    return page_image(entry.get("link", ""))


# ---------- AI ----------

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


def rewrite(text: str, link: str, recent: list[dict]) -> str:
    """Ukrainian post, or "SKIP" if the channel already covered this story."""
    system = PROMPT_FILE.read_text(encoding="utf-8").replace("{link}", link)
    user = USER_TEMPLATE.format(text=text, link=link)
    if recent:
        user += DEDUP_TEMPLATE.format(recent="\n".join(f"- {r['headline']}" for r in recent[-40:]))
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


def headline(post: str) -> str:
    first = next((line for line in post.splitlines() if line.strip()), post)
    return re.sub(r"[*_`]", "", first).strip()[:160]


# ---------- Telegram ----------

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


# ---------- main ----------

def main() -> int:
    entries = read_feeds()
    if not entries:
        return 1

    seen = load_json(STATE_FILE)
    if seen is None and not DRY_RUN:
        # First run: remember what is already in the feeds, post only future news
        # (Make's "Watch RSS feed items" starts "from now on" the same way).
        save_seen([item_id(e) for e in entries])
        print(f"First run: marked {len(entries)} existing items as seen.")
        return 0
    seen = seen or []
    seen_set = set(seen)

    now = time.time()
    new, skipped = [], {}
    for e in entries:
        iid = item_id(e)
        if iid in seen_set:
            continue
        seen_set.add(iid)
        t = item_time(e)
        reason = "older than %gh" % MAX_AGE_HOURS if t and now - t > MAX_AGE_HOURS * 3600 else skip_reason(e)
        if reason:
            if not reason.startswith("older"):
                print(f"  skip ({reason}): {e.get('title', '')[:80]}")
            key = "podcast/video/opinion" if reason.startswith(("url", "tag", "title")) else reason
            skipped[key] = skipped.get(key, 0) + 1
            seen.append(iid)
            continue
        new.append(e)
    new.sort(key=lambda e: item_time(e) or now)  # oldest first
    if skipped and not DRY_RUN:
        save_seen(seen)
    print(f"{len(new)} new; skipped: {skipped or 'none'}")

    recent = load_recent()
    budget = min(MAX_POSTS_PER_RUN, MAX_POSTS_PER_DAY - len([r for r in recent if r.get("posted")]))
    if budget <= 0:
        print(f"Daily limit of {MAX_POSTS_PER_DAY} posts reached, waiting.")
        return 0

    failed, posted = False, 0
    for entry in new:
        if posted >= budget:
            break
        html = item_html(entry)
        text = html_to_text(html) or entry.get("title", "")
        title = entry.get("title", "")
        if title and title not in text:
            text = f"{title}\n\n{text}"
        link = entry.get("link", "")
        print(f"- {title[:90]}")

        try:
            if DRY_RUN and not DRY_RUN_AI:
                print(f"  image: {find_image(entry, html)}\n  text: {text[:200]!r}")
                continue
            post = rewrite(text, link, [r for r in recent if r.get("posted")])
            if post.strip().strip(".").upper() == "SKIP":
                print("  skip: already covered in the channel")
                recent.append({"t": time.time(), "headline": f"(skip) {title[:150]}", "posted": False})
            else:
                image = find_image(entry, html)
                if DRY_RUN:
                    print(f"  image: {image}\n  ---\n{post}\n  ---")
                else:
                    publish(post, image)
                recent.append({"t": time.time(), "headline": headline(post), "posted": True})
                posted += 1
        except Exception as e:  # keep the item unseen, retry next run
            print(f"  FAILED: {e}")
            failed = True
            break
        if not DRY_RUN:
            seen.append(item_id(entry))
            save_seen(seen)
            save_recent(recent)
            time.sleep(3)

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
