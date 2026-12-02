"""Post cards to Telegram.

    python -m fa.cards                       # make the cards first
    python -m fa.telegram                    # dry run: shows what would be posted
    python -m fa.telegram --send             # actually post

Setup (once):
  1. In Telegram, talk to @BotFather, send /newbot, and copy the token it gives you.
  2. Create a channel, open its settings, and add your bot as an administrator.
  3. Add to `.env` in the project root (never commit it):
        TELEGRAM_BOT_TOKEN=123456:ABC...
        TELEGRAM_CHAT=@your_channel          # one channel for both languages
     or, for one channel per language:
        TELEGRAM_CHAT_EN=@your_channel_en
        TELEGRAM_CHAT_AR=@your_channel_ar

Every posted card is recorded in records/posted.csv, so nothing is ever posted twice.
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from fa.config import REPORTS_DIR, ROOT

POSTED_LOG = ROOT / "records" / "posted.csv"
ALBUM_MAX = 10                      # Telegram's limit for one media group

CAPTIONS = {
    "en": {"match": "Big matches this week: our model's forecasts.\n"
                    "Every forecast is saved before kickoff and scored afterwards.",
           "round": "{league}: forecasts for the next matches (home / draw / away).",
           "scorecard": "How last week's forecasts did, misses included.",
           "table": "{league}: title, top-4 and relegation chances from 10,000 simulations of the rest of the season.",
           "deserved": "{league}: who deserved to win? Chances estimated from shots on target.",
           "review": "Full time: each result next to our forecast from before kickoff, "
                     "the result the chances deserved, and what it changed in the season.",
           "xg": "Every shot rated by our own xG model.",
           "xpts": "Points vs the points the chances deserved.",
           "tail": "\nAnalysis, not betting advice."},
    "ar": {"match": "أبرز مباريات الأسبوع: توقعات النموذج.\n"
                    "كل توقع يُحفظ قبل انطلاق المباراة ويُقيَّم بعدها.",
           "round": "{league}: توقعات المباريات القادمة (فوز صاحب الأرض / تعادل / فوز الضيف).",
           "scorecard": "أداء توقعات الأسبوع الماضي، بما فيها الأخطاء.",
           "table": "{league}: فرص اللقب والمراكز الأربعة الأولى والهبوط من 10,000 محاكاة لبقية الموسم.",
           "deserved": "{league}: من استحق الفوز؟ الفرص محسوبة من التسديدات على المرمى.",
           "review": "نهاية المباريات: كل نتيجة مقارنة بتوقعنا قبل المباراة، "
                     "والنتيجة التي استحقتها الفرص، وما غيّرته في الموسم.",
           "xg": "كل تسديدة مقيّمة بنموذج الأهداف المتوقعة الخاص بنا.",
           "xpts": "النقاط مقارنة بالنقاط التي استحقتها الفرص.",
           "tail": "\nتحليل وليس نصيحة للمراهنة."},
}


def env(name: str) -> str | None:
    value = os.environ.get(name)
    path = ROOT / ".env"
    if value is None and path.exists():
        for line in path.read_text().splitlines():
            if line.strip().startswith(f"{name}="):
                value = line.split("=", 1)[1].strip().strip('"').strip("'")
    return value or None


VALID_CHAT = re.compile(r"^(@[A-Za-z][A-Za-z0-9_]{3,31}|-?\d{5,20})$")


def chats() -> dict[str, str]:
    """Language -> chat. One shared chat, or one per language.

    A chat must look like @channel_name or a numeric id. Anything else (for example two
    .env lines that ran together) is refused, and the bad value is never printed, because
    it may contain a secret."""
    shared = env("TELEGRAM_CHAT")
    out = {lang: env(f"TELEGRAM_CHAT_{lang.upper()}") or shared for lang in ("en", "ar")}
    out = {lang: chat for lang, chat in out.items() if chat}
    for lang, chat in out.items():
        if not VALID_CHAT.match(chat):
            name = f"TELEGRAM_CHAT_{lang.upper()}" if env(f"TELEGRAM_CHAT_{lang.upper()}") else "TELEGRAM_CHAT"
            raise SystemExit(f"{name} in .env isn't a valid channel name. It should look like "
                             "@channel_name on its own line. Check that each setting in .env is "
                             "on a separate line.")
    return out


# ---------------- what to post ----------------

def plan(folder: Path) -> list[dict]:
    """Group the cards in `folder` into posts: one album per kind and language."""
    from fa.cards import LEAGUE_NAMES
    posts = []
    for lang in ("en", "ar"):
        cap = CAPTIONS[lang]
        matches = sorted(folder.glob(f"match_*_{lang}.png"))
        for i in range(0, len(matches), ALBUM_MAX):
            posts.append({"lang": lang, "kind": "match", "files": matches[i:i + ALBUM_MAX],
                          "caption": cap["match"] + cap["tail"]})
        posts += notes_posts(folder, lang, "match")
        reviews = sorted(folder.glob(f"review_*_{lang}.png"))
        for i in range(0, len(reviews), ALBUM_MAX):
            posts.append({"lang": lang, "kind": "review", "files": reviews[i:i + ALBUM_MAX],
                          "caption": cap["review"] + cap["tail"]})
        posts += notes_posts(folder, lang, "review")
        for kind in ("round", "deserved", "table"):
            for f in sorted(folder.glob(f"{kind}_*_{lang}.png")):
                league = f.stem[len(kind) + 1:-len(f"_{lang}")]
                posts.append({"lang": lang, "kind": kind, "files": [f],
                              "caption": cap[kind].format(league=LEAGUE_NAMES[lang].get(league, league))
                              + cap["tail"]})
        posts += xg_posts(folder, lang, cap)
        sc = folder / f"scorecard_{lang}.png"
        if sc.exists():
            posts.append({"lang": lang, "kind": "scorecard", "files": [sc],
                          "caption": cap["scorecard"] + cap["tail"]})
    return posts


def xg_posts(folder: Path, lang: str, cap: dict) -> list[dict]:
    """Match xG reports (one album per match) and expected-points tables (fa.events.xg_posts)."""
    import json
    path = folder / f"xg_captions_{lang}.json"
    caps = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    posts = []
    for mid in sorted({f.name.split("_")[1] for f in folder.glob(f"xg_*_{lang}.png")}):
        files = sorted(folder.glob(f"xg_{mid}_*_{lang}.png"))
        posts.append({"lang": lang, "kind": "xg", "files": files[:ALBUM_MAX],
                      "caption": caps.get(mid, cap["xg"]) + cap["tail"]})
    for f in sorted(folder.glob(f"xpts_*_{lang}.png")):
        key = f.stem[:-len(f"_{lang}")]
        posts.append({"lang": lang, "kind": "xpts", "files": [f], "caption": caps.get(key, cap["xpts"]) + cap["tail"]})
    return posts


NOTES_TITLE = {"match": "Match previews", "review": "Match reviews"}
NOTES_TAIL = ("<i>Written by an AI model from our numbers only; every figure is checked "
              "against our data before posting.</i>")
TEXT_MAX = 3500                    # Telegram allows 4096 characters per message


def notes_posts(folder: Path, lang: str, kind: str) -> list[dict]:
    """The written analysis (fa.writer) as text messages, posted after the card album."""
    import html
    import json
    path = folder / f"notes_{kind}_{lang}.json"
    if not path.exists():
        return []
    notes = json.loads(path.read_text(encoding="utf-8"))
    blocks = [f"<b>{html.escape(n['title'])}</b>\n{html.escape(n['text'])}" for n in notes]
    chunks, cur = [], ""
    for b in blocks:
        if cur and len(cur) + len(b) + 2 > TEXT_MAX:
            chunks.append(cur)
            cur = ""
        cur = f"{cur}\n\n{b}" if cur else b
    if cur:
        chunks.append(cur)
    return [{"lang": lang, "kind": kind, "files": [], "key_name": f"{path.name}#{i}",
             "text": f"<b>{NOTES_TITLE[kind]}</b>\n\n{c}\n\n{NOTES_TAIL}"}
            for i, c in enumerate(chunks)]


def post_key(post: dict, chat: str, folder: Path | None = None) -> str:
    if post.get("key_name"):
        return f"{chat}|{(folder.name + '/') if folder else ''}{post['key_name']}"
    return chat + "|" + "|".join(f"{f.parent.name}/{f.name}" for f in post["files"])


def already_posted(path: Path = POSTED_LOG) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {row["key"] for row in csv.DictReader(f)}


def record(key: str, path: Path = POSTED_LOG) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["posted_at", "key"])
        if new:
            w.writeheader()
        w.writerow({"posted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "key": key})


# ---------------- sending ----------------

class TelegramError(RuntimeError):
    """Error with a message that is safe to show: never the URL, which contains the token."""


def _force_ipv4() -> None:
    """Some networks advertise IPv6 but can't route it ("Network is unreachable").
    Make every following connection use IPv4 only."""
    import socket
    import urllib3.util.connection as uc
    uc.allowed_gai_family = lambda: socket.AF_INET


def _rewind(files: dict) -> None:
    for value in files.values():
        handle = value[1] if isinstance(value, tuple) else value
        if hasattr(handle, "seek"):
            handle.seek(0)


class Bot:
    def __init__(self, token: str, session: requests.Session | None = None):
        self.base = f"https://api.telegram.org/bot{token}"
        self.s = session or requests.Session()

    def _call(self, method: str, data: dict, files: dict) -> dict:
        for attempt in range(3):
            _rewind(files)                               # a retry must re-send whole files
            try:
                r = self.s.post(f"{self.base}/{method}", data=data, files=files, timeout=60)
            except requests.RequestException as e:
                # Never re-raise the original: its message contains the URL, i.e. the token.
                if attempt == 0:
                    _force_ipv4()
                if attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                raise TelegramError(f"couldn't reach Telegram ({type(e).__name__}). "
                                    "Check your internet connection and try again.") from None
            body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
            if r.status_code == 429:                     # flood control: wait as told
                time.sleep(int(body.get("parameters", {}).get("retry_after", 5)) + 1)
                continue
            if not body.get("ok"):
                raise TelegramError(f"{method} failed ({r.status_code}): "
                                    f"{body.get('description', r.text[:200])}")
            return body
        raise TelegramError(f"{method}: still rate limited after retries")

    def send_text(self, chat: str, text: str) -> None:
        import json
        self._call("sendMessage", {"chat_id": chat, "text": text, "parse_mode": "HTML",
                                   "link_preview_options": json.dumps({"is_disabled": True})}, {})

    def send(self, chat: str, files: list[Path], caption: str) -> None:
        handles = [f.open("rb") for f in files]
        try:
            if len(files) == 1:
                self._call("sendPhoto", {"chat_id": chat, "caption": caption},
                           {"photo": (files[0].name, handles[0], "image/png")})
            else:
                import json
                media = [{"type": "photo", "media": f"attach://p{i}"} for i in range(len(files))]
                media[0]["caption"] = caption            # an album's caption sits on its first photo
                self._call("sendMediaGroup", {"chat_id": chat, "media": json.dumps(media)},
                           {f"p{i}": (f.name, h, "image/png") for i, (f, h) in enumerate(zip(files, handles))})
        finally:
            for h in handles:
                h.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--send", action="store_true", help="really post (default: dry run)")
    ap.add_argument("--folder", help="cards folder (default: the newest in reports/cards)")
    ap.add_argument("--kinds", default="match,round,deserved,table,scorecard,review,xg,xpts",
                    help="comma-separated card kinds to post")
    args = ap.parse_args()

    root = REPORTS_DIR / "cards"
    folders = sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []
    folder = Path(args.folder) if args.folder else (folders[-1] if folders else None)
    if folder is None or not folder.exists():
        raise SystemExit("No cards found: run `python -m fa.cards` first.")

    targets = chats()
    if not targets:
        raise SystemExit("No Telegram chat set. Add TELEGRAM_CHAT=@your_channel to .env "
                         "(see the top of src/fa/telegram.py for setup).")
    token = env("TELEGRAM_BOT_TOKEN")
    if args.send and not token:
        raise SystemExit("No TELEGRAM_BOT_TOKEN in .env (get one from @BotFather).")

    done = already_posted()
    bot = Bot(token) if args.send else None
    sent = skipped = 0
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()}
    for post in plan(folder):
        if post["kind"] not in kinds:
            continue
        chat = targets.get(post["lang"])
        if not chat:
            continue
        key = post_key(post, chat, folder)
        if key in done:
            skipped += 1
            continue
        names = (", ".join(f.name for f in post["files"]) if post["files"]
                 else f"{post['key_name']} (text, {len(post['text'])} characters)")
        if not args.send:
            print(f"[dry run] {chat} ({post['lang']}, {post['kind']}): {names}")
            continue
        try:
            if post.get("text"):
                bot.send_text(chat, post["text"])
            else:
                bot.send(chat, post["files"], post["caption"])
        except TelegramError as e:
            raise SystemExit(f"Posting stopped after {sent} posts: {e}\n"
                             "Posts already sent are recorded and won't be repeated.") from None
        record(key)
        sent += 1
        print(f"posted to {chat}: {names}")
        time.sleep(1.5)                                   # stay well under Telegram's limits
    if args.send:
        print(f"{sent} posts sent, {skipped} already posted earlier")
    else:
        print(f"Dry run only ({skipped} already posted). Add --send to post for real.")


if __name__ == "__main__":
    main()
