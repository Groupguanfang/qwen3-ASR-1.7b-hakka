#!/usr/bin/env python3
"""
Headless Chromium (Playwright) crawler for Jiaoling TV News (https://jiaoling-m.itouchtv.cn/#/news/13174).
Collects episode titles and direct <video> URLs into news_urls.txt, with optional auto-extraction.

Usage:
  uv run fetch_jiaoling_news.py --count 5
  uv run fetch_jiaoling_news.py --count 10 --extract
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import re
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT_DIR = Path(__file__).parent
URL_FILE = ROOT_DIR / "news_urls.txt"
LIST_URL = "https://jiaoling-m.itouchtv.cn/#/news/13174"


def sanitize_title(title: str) -> str:
    s = re.sub(r'[\\/:*?"<>|\r\n\t|]', "_", title).strip()
    return s[:80] or "jiaoling_news"


def load_existing_urls(path: Path) -> set[str]:
    existing = set()
    if not path.exists():
        return existing
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        url = line.split("|", 1)[-1].strip()
        existing.add(url)
    return existing


def main():
    parser = argparse.ArgumentParser(description="Fetch Jiaoling News video URLs via headless Chromium")
    parser.add_argument("--list-url", type=str, default=LIST_URL)
    parser.add_argument("--count", type=int, default=5, help="Max number of recent episodes to fetch (default: 5)")
    parser.add_argument("--output", type=str, default=str(URL_FILE), help="Output URL list file")
    parser.add_argument("--download-dir", type=str, default="", help="If set, download each video .mp4 into this directory")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent download threads (default: 6)")
    parser.add_argument("--extract", action="store_true", help="Automatically run extract_hakka_clips.py after fetching")
    args = parser.parse_args()

    out_file = Path(args.output)
    dl_dir = Path(args.download_dir) if args.download_dir else None
    if dl_dir:
        dl_dir.mkdir(parents=True, exist_ok=True)
    existing_urls = load_existing_urls(out_file)
    found: list[tuple[str, str]] = []
    executor = ThreadPoolExecutor(max_workers=max(1, args.workers)) if dl_dir else None
    futures = []

    def _download_worker(title: str, video_url: str):
        dst = dl_dir / f"{title}.mp4"
        if dst.exists() and dst.stat().st_size > 100_000:
            print(f"  [Exists] {dst.name}", flush=True)
            return
        tmp = dl_dir / f".{title}.mp4.part"
        print(f"  [Downloading] {dst.name} ...", flush=True)
        res = subprocess.run(
            ["curl", "-sL", "--retry", "3", "--max-time", "600", "-o", str(tmp), video_url],
            check=False,
        )
        if res.returncode == 0 and tmp.exists() and tmp.stat().st_size > 100_000:
            tmp.rename(dst)
            print(f"  [Downloaded] {dst.name} ({dst.stat().st_size / 1024 / 1024:.1f} MB)", flush=True)
        else:
            tmp.unlink(missing_ok=True)
            print(f"  [Download Failed] {dst.name}", flush=True)

    def maybe_download(title: str, video_url: str):
        if executor is not None:
            futures.append(executor.submit(_download_worker, title, video_url))

    # Also queue any already-saved URLs in news_urls.txt that haven't finished downloading yet
    if dl_dir and out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "|" not in line:
                continue
            t, u = line.split("|", 1)
            maybe_download(sanitize_title(t), u.strip())

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent=(
                "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
                "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
            ),
            viewport={"width": 390, "height": 844},
        )
        page = context.new_page()

        print(f"[Browser] Opening {args.list_url} ...", flush=True)
        page.goto(args.list_url, wait_until="networkidle", timeout=30000)
        page.wait_for_timeout(2500)

        # Scroll a few times if needed to load enough items
        for _ in range(max(1, args.count // 5)):
            page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
            page.wait_for_timeout(1200)

        # Collect candidate links/items pointing to /video/ or containing 蕉岭新闻
        items = page.evaluate("""() => {
            const results = [];
            const seen = new Set();
            document.querySelectorAll('a, [href], div').forEach(el => {
                const href = el.getAttribute && el.getAttribute('href');
                const text = (el.innerText || '').trim().split('\\n')[0].trim();
                if (href && href.includes('/video/') && !seen.has(href)) {
                    seen.add(href);
                    results.push({ title: text, href });
                }
            });
            return results;
        }""")

        # Fallback: click-based extraction if SPA uses JS click handlers instead of <a href>
        if not items:
            titles = page.evaluate("""() => {
                const list = [];
                document.querySelectorAll('*').forEach(el => {
                    if (el.children.length === 0) {
                        const t = (el.textContent || '').trim();
                        if (t.includes('蕉岭新闻') && t.length < 60 && !list.includes(t)) {
                            list.push(t);
                        }
                    }
                });
                return list;
            }""")
            print(f"[List] Found {len(titles)} title candidates via text scan.", flush=True)
            for title in titles[: args.count]:
                try:
                    page.goto(args.list_url, wait_until="networkidle", timeout=30000)
                    page.wait_for_timeout(1800)
                    loc = page.get_by_text(title, exact=False).first
                    loc.click(timeout=5000)
                    page.wait_for_timeout(3000)
                    video_url = page.evaluate("""() => {
                        const v = document.querySelector('video');
                        if (!v) return '';
                        if (v.currentSrc) return v.currentSrc;
                        if (v.src) return v.src;
                        const s = v.querySelector('source');
                        return s ? s.src : '';
                    }""")
                    if video_url and video_url.startswith("http") and video_url not in existing_urls:
                        clean_title = sanitize_title(title)
                        found.append((clean_title, video_url))
                        existing_urls.add(video_url)
                        with out_file.open("a", encoding="utf-8") as f:
                            f.write(f"{clean_title}|{video_url}\n")
                        print(f"  [OK] {clean_title} -> {video_url}", flush=True)
                        maybe_download(clean_title, video_url)
                except Exception as e:
                    print(f"  [Skip] {title}: {e}", flush=True)
                time.sleep(1.5)
        else:
            print(f"[List] Found {len(items)} video links.", flush=True)
            for item in items[: args.count]:
                href = item["href"]
                full_url = href if href.startswith("http") else f"https://jiaoling-m.itouchtv.cn/{href.lstrip('/')}"
                try:
                    page.goto(full_url, wait_until="networkidle", timeout=30000)
                    page.wait_for_timeout(2500)
                    video_url = page.evaluate("""() => {
                        const v = document.querySelector('video');
                        if (!v) return '';
                        if (v.currentSrc) return v.currentSrc;
                        if (v.src) return v.src;
                        const s = v.querySelector('source');
                        return s ? s.src : '';
                    }""")
                    title = sanitize_title(item["title"] or page.title())
                    if video_url and video_url.startswith("http") and video_url not in existing_urls:
                        found.append((title, video_url))
                        existing_urls.add(video_url)
                        with out_file.open("a", encoding="utf-8") as f:
                            f.write(f"{title}|{video_url}\n")
                        print(f"  [OK] {title} -> {video_url}", flush=True)
                        maybe_download(title, video_url)
                except Exception as e:
                    print(f"  [Skip] {full_url}: {e}", flush=True)
                time.sleep(1.5)

        browser.close()

    if executor is not None:
        print(f"\n[Download] Waiting for {len(futures)} background download(s) to finish ...", flush=True)
        executor.shutdown(wait=True)

    if found:
        print(f"\n[Saved] Added {len(found)} new episode(s) to {out_file}", flush=True)
    else:
        print("\n[Info] No new episodes added.", flush=True)

    if args.extract and found:
        print("\n[Pipeline] Starting extract_hakka_clips.py ...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT_DIR / "extract_hakka_clips.py"), "--url-file", str(out_file)],
            check=True,
        )


if __name__ == "__main__":
    main()
