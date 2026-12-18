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
POST_INTERVAL = int(os.environ.get("POST_INTERVAL") or 120)  # seconds between channel posts
MAX_POSTS_PER_DAY = int(os.environ.get("MAX_POSTS_PER_DAY") or 40)
MAX_AGE_HOURS = float(os.environ.get("MAX_AGE_HOURS") or 6)  # never post older news
DEDUP_HOURS = 36  # compare with what was posted in this window
DRY_RUN = os.environ.get("DRY_RUN") == "1"  # print instead of sending to Telegram
DRY_RUN_AI = os.environ.get("DRY_RUN_AI") == "1"  # in DRY_RUN, also call the AI

USER_TEMPLATE = (
    "Ось {text}. Видай мені одразу без зайвих слів готовий пост для телеграм каналу."
    "Джерело інформації ось {link} . Не додавай хештеги."
)
DEDUP_SYSTEM = (
    "Ти перевіряєш дублікати для новинного телеграм-каналу. Тобі дають нову новість (будь-якою мовою) "
    "і список уже опублікованих постів. Дубль — це та сама подія або та сама заява, навіть якщо "
    "про неї пише інше видання, іншою мовою, з іншим заголовком чи з дрібними уточненнями "
    "(трохи інші цифри, нова цитата, інший ракурс). Не дубль — інша подія, або продовження історії "
    "з суттєво новим фактом (наприклад, обмін завершився, з'явились офіційні підсумки, "
    "нове рішення). Спільна загальна тема (саміт, вербування, ППО, обстріли) — ще не дубль: "
    "дубль лише тоді, коли головний факт новини той самий (хто, що зробив, де). "
    "Якщо сумніваєшся — NEW. Відповідай одним рядком: DUP <номер поста> або NEW."
)
DEDUP_USER = "Опубліковані пости:\n{recent}\n\nНова новість:\n{item}"

# Mentions of Ukraine in English, Ukrainian, Russian, German, French, Spanish, Italian, Polish.
UKRAINE_RE = re.compile(
    r"ukrain|ucrain|україн|украин|kyiv|kiev|kiew|kijów|kyjiw|zelensk|selensk|zelensky|зеленськ|зеленск",
    re.I,
)

# Podcasts, videos and opinion pieces are not news: skip them.
# Live blogs and daily digests retell news the channel already has: skip them too.
SKIP_URL_PARTS = ("/audio/", "/video/", "/videos/", "/podcast", "/commentisfree/", "/opinion/", "/opinions/",
                  "/live/", "/liveblog", "/live-", "/ticker")
SKIP_TAGS = {"opinion", "op-ed", "editorial", "comment", "video", "podcast", "podcasts", "meinung", "kommentar",
             "live", "liveblog"}
SKIP_TITLE_PARTS = ("the guardian view", "| editorial", "- the latest", "– the latest", "podcast",
                    "live:", "live updates", "as it happened", "en direct", "war latest", "liveblog",
                    "live-ticker", "liveticker", "news-ticker", "– live", "- live",
                    "war briefing", "war updates")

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

AI_TIMEOUT = 60  # seconds; Gemini sometimes hangs, better to retry than wait


class TemporaryError(RuntimeError):
    """The AI is down or hangs: try the item again next run, not a real bug."""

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
        timeout=AI_TIMEOUT,
    )


def chat(system: str, user: str, models: list[str]) -> str:
    errors, temporary = [], True
    for model in models:
        r = None
        for attempt in range(3):
            try:
                r = ask_ai(model, system, user)
            except (requests.Timeout, requests.ConnectionError) as e:
                print(f"  {model}: no answer ({type(e).__name__}), retrying")
                r = None
                if attempt < 1:
                    continue
                break  # hung twice: try the next model
            if r.status_code >= 500 or (r.status_code == 429 and attempt < 2 and "day" not in r.text.lower()):
                time.sleep(15 * (attempt + 1))  # per-minute limit or outage: wait and retry
                continue
            break
        if r is None:
            errors.append(f"{model}: timed out")
            continue
        if r.ok:
            content = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if content:
                return content
            errors.append(f"{model}: empty answer")
            continue
        errors.append(f"{model}: {r.status_code} {r.text[:300]}")
        if r.status_code < 500 and r.status_code != 429:
            temporary = False
        if r.status_code not in (404, 429) and r.status_code < 500:
            break  # bad key etc.: other models won't help
    raise (TemporaryError if temporary else RuntimeError)("AI request failed: " + " | ".join(errors))


def rewrite(text: str, link: str) -> str:
    system = PROMPT_FILE.read_text(encoding="utf-8").replace("{link}", link)
    return chat(system, USER_TEMPLATE.format(text=text, link=link), [LLM_MODEL] + FALLBACK_MODELS)


def headline(post: str) -> str:
    first = next((line for line in post.splitlines() if line.strip()), post)
    return re.sub(r"[*_`]", "", first).strip()[:160]


def summary(post: str) -> str:
    """Headline + first paragraph of a post: enough for the duplicate check."""
    lines = [l.strip() for l in post.splitlines() if l.strip() and not l.strip().startswith("🔗")]
    return re.sub(r"[*_`]", "", " ".join(lines[:2]))[:400]


# ---------- duplicates ----------

WORD_RE = re.compile(r"[\w'’-]{4,}", re.U)


def words(title: str) -> set[str]:
    return {w.lower().strip("'’-") for w in WORD_RE.findall(title)}


def similar_title(title: str, others: list[str]) -> str | None:
    """Same story with (almost) the same title, e.g. one outlet in two feeds."""
    a = words(title)
    if len(a) < 3:
        return None
    for other in others:
        b = words(other)
        if b and len(a & b) / len(a | b) >= 0.6:
            return other
    return None


def is_duplicate(text: str, posted: list[dict]) -> str | None:
    """Asks the AI whether this news is already in the channel. Returns the matching post."""
    if not posted:
        return None
    posted = posted[-40:]
    listing = "\n".join(f"{i + 1}. {p.get('summary') or p['headline']}" for i, p in enumerate(posted))
    answer = chat(DEDUP_SYSTEM, DEDUP_USER.format(recent=listing, item=text[:1500]),
                  FALLBACK_MODELS[:1] + [LLM_MODEL] if FALLBACK_MODELS else [LLM_MODEL])
    m = re.search(r"\bDUP\D*(\d+)", answer.upper())
    if m and 1 <= int(m.group(1)) <= len(posted):
        return posted[int(m.group(1)) - 1]["headline"]
    return "?" if answer.upper().startswith("DUP") else None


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


def publish(post: str, image: str | None) -> int | None:
    """Sends the post; returns the channel message id (for links in the digest)."""
    post = post[:MESSAGE_LIMIT]
    if image:
        try:
            if len(post) <= CAPTION_LIMIT:
                return tg("sendPhoto", {"chat_id": CHAT_ID, "photo": image, "caption": post})["result"]["message_id"]
            first = tg("sendPhoto", {"chat_id": CHAT_ID, "photo": image})["result"]["message_id"]
            tg("sendMessage", {"chat_id": CHAT_ID, "text": post})
            return first
        except RuntimeError as e:
            print(f"  photo failed, sending text only: {e}")
    return tg("sendMessage", {"chat_id": CHAT_ID, "text": post})["result"]["message_id"]


def post_url(msg_id: int | None) -> str | None:
    if msg_id and CHAT_ID.startswith("@"):
        return f"https://t.me/{CHAT_ID[1:]}/{msg_id}"
    return None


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

    failed, posted, hiccups = False, 0, 0
    last_post = max((r["t"] for r in recent if r.get("posted")), default=0)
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
            # 1) almost the same title as something already handled: no AI needed
            same = similar_title(title, [r["src"] for r in recent if r.get("src")])
            # 2) the AI compares with what the channel already posted
            if not same and (not DRY_RUN or DRY_RUN_AI):
                same = is_duplicate(text, [r for r in recent if r.get("posted")])
            if same:
                print(f"  skip: duplicate of «{same[:80]}»")
                recent.append({"t": time.time(), "src": title, "headline": f"(dup) {title[:150]}",
                               "posted": False})
            elif DRY_RUN and not DRY_RUN_AI:
                print(f"  image: {find_image(entry, html)}\n  text: {text[:200]!r}")
                recent.append({"t": time.time(), "src": title, "headline": title, "posted": False})
            else:
                post = rewrite(text, link)
                image = find_image(entry, html)
                msg_id = None
                if DRY_RUN:
                    print(f"  image: {image}\n  ---\n{post}\n  ---")
                else:
                    wait = POST_INTERVAL - (time.time() - last_post)
                    if wait > 0:  # space posts out so readers are not flooded
                        print(f"  waiting {wait:.0f}s before posting")
                        time.sleep(wait)
                    msg_id = publish(post, image)
                    last_post = time.time()
                recent.append({"t": time.time(), "src": title, "headline": headline(post),
                               "summary": summary(post), "posted": True,
                               "link": link, "msg_id": msg_id})
                posted += 1
        except TemporaryError as e:  # Gemini hangs: keep the item unseen, try again next run
            print(f"  postponed: {e}")
            hiccups += 1
            if hiccups >= 2:
                print("AI is not answering now, stopping until the next run.")
                break
            continue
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


# ---------- evening digest ----------

DIGEST_FILE = ROOT / "digest.json"
DIGEST_ITEMS = int(os.environ.get("DIGEST_ITEMS") or 5)
DIGEST_MIN_POSTS = 3
MONTHS = ["січня", "лютого", "березня", "квітня", "травня", "червня",
          "липня", "серпня", "вересня", "жовтня", "листопада", "грудня"]
DIGEST_SYSTEM = (
    "Ти редактор телеграм-каналу, який перекладає матеріали міжнародних медіа про Україну. "
    "Склади вечірній дайджест «Головне за день». Тобі дають пронумерований список сьогоднішніх постів. "
    "Обери {n} найважливіших для українського читача (війна, дипломатія, рішення союзників, "
    "великі події), без повторів однієї теми. Для кожного напиши одне коротке речення українською "
    "(до 120 символів), нейтрально, по суті, можна почати з одного доречного емодзі. "
    "Порядок — від найважливішого. Відповідай лише JSON-масивом без пояснень: "
    '[{{"n": <номер поста>, "text": "<речення>"}}, ...]'
)


def kyiv_now():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo("Europe/Kyiv"))


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def build_digest(posts: list[dict]) -> str | None:
    listing = "\n".join(f"{i + 1}. {p.get('summary') or p['headline']}" for i, p in enumerate(posts))
    answer = chat(DIGEST_SYSTEM.format(n=min(DIGEST_ITEMS, len(posts))), listing, [LLM_MODEL] + FALLBACK_MODELS)
    m = re.search(r"\[.*\]", answer, re.S)
    picks = json.loads(m.group(0)) if m else []
    lines, used = [], set()
    for pick in picks:
        try:
            n = int(pick["n"])
        except (KeyError, TypeError, ValueError):
            continue
        if not 1 <= n <= len(posts) or n in used or not str(pick.get("text", "")).strip():
            continue
        used.add(n)
        p = posts[n - 1]
        url = post_url(p.get("msg_id")) or p.get("link")
        text = esc(str(pick["text"]).strip())
        lines.append(f'{len(lines) + 1}. <a href="{esc(url)}">{text}</a>' if url else f"{len(lines) + 1}. {text}")
        if len(lines) >= DIGEST_ITEMS:
            break
    if not lines:
        return None
    now = kyiv_now()
    head = f"<b>🗓 Головне за день — {now.day} {MONTHS[now.month - 1]}</b>"
    foot = f"Підписуйтесь: {CHAT_ID}" if CHAT_ID.startswith("@") else ""
    return "\n\n".join([head, "\n\n".join(lines)] + ([foot] if foot else []))


def digest() -> int:
    today = kyiv_now().strftime("%Y-%m-%d")
    state = load_json(DIGEST_FILE) or {}
    if state.get("last") == today and not DRY_RUN:
        print(f"Digest for {today} already sent.")
        return 0
    cutoff = time.time() - 24 * 3600
    posts = [r for r in load_recent() if r.get("posted") and r["t"] > cutoff]
    if len(posts) < DIGEST_MIN_POSTS:
        print(f"Only {len(posts)} posts in the last 24h, no digest today.")
        return 0
    text = build_digest(posts)
    if not text:
        print("AI returned no digest items.")
        return 1
    print(text)
    if DRY_RUN:
        return 0
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True}
    r = requests.post(url, json=payload, timeout=60)
    if r.status_code == 400 and "parse" in r.text.lower():  # should not happen: text is escaped
        payload = {"chat_id": CHAT_ID, "text": re.sub(r"<[^>]+>", "", text), "disable_web_page_preview": True}
        r = requests.post(url, json=payload, timeout=60)
    if not r.ok:
        print(f"Telegram: {r.status_code} {r.text}")
        return 1
    DIGEST_FILE.write_text(json.dumps({"last": today}), encoding="utf-8")
    print("Digest sent.")
    return 0


if __name__ == "__main__":
    sys.exit(digest() if "--digest" in sys.argv else main())
