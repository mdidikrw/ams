import re
import time
from typing import Dict, Iterable, List, Optional
import requests
import pandas as pd
from openpyxl.utils import get_column_letter

API_KEY = "..........."
VIDEO_IDS_FILE = "dataset/idvid3.txt"
INCLUDE_REPLIES = True 
ORDER = "time" 
MAX_PAGES = None 
OUT_XLSX = "dataset/komen3.xlsx" 
GET_VIDEO_TITLE = True 

YT_API_BASE = "https://www.googleapis.com/youtube/v3"
def _safe_get(d: dict, path: List[str], default=None):
    cur = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur

def read_video_ids(path: str) -> List[str]:
    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            ids.append(s)
    seen = set()
    uniq = []
    for vid in ids:
        if vid not in seen:
            uniq.append(vid)
            seen.add(vid)
    return uniq

def fetch_comment_threads(
    api_key: str,
    video_id: str,
    order: str = "relevance",
    page_token: Optional[str] = None,
    max_results: int = 100,
) -> Dict:
    params = {
        "part": "snippet,replies",
        "videoId": video_id,
        "key": api_key,
        "maxResults": max_results,
        "order": order, 
        "textFormat": "plainText",
    }
    if page_token:
        params["pageToken"] = page_token
    r = requests.get(f"{YT_API_BASE}/commentThreads", params=params, timeout=30)
    if r.status_code != 200:
        try:
            err = r.json()
        except Exception:
            err = {"error": {"message": r.text}}
        raise RuntimeError(f"commentThreads error: {err}")
    return r.json()

def fetch_replies_for_parent(api_key: str, parent_comment_id: str) -> Iterable[Dict]:
    next_token = None
    while True:
        params = {
            "part": "snippet",
            "parentId": parent_comment_id,
            "key": api_key,
            "maxResults": 100,
            "textFormat": "plainText",
        }
        if next_token:
            params["pageToken"] = next_token
        r = requests.get(f"{YT_API_BASE}/comments", params=params, timeout=30)
        if r.status_code != 200:
            break 
        data = r.json()
        for item in data.get("items", []):
            yield item
        next_token = data.get("nextPageToken")
        if not next_token:
            break
        time.sleep(0.1)

def normalize_top_level_item(item: Dict) -> Dict:
    tlc = _safe_get(item, ["snippet", "topLevelComment", "snippet"], {})
    return {
        "level": "top",
        "thread_id": item.get("id"),
        "comment_id": _safe_get(item, ["snippet", "topLevelComment", "id"]),
        "parent_id": None,
        "video_id": _safe_get(item, ["snippet", "videoId"]),
        "author_display_name": tlc.get("authorDisplayName"),
        "author_channel_id": _safe_get(tlc, ["authorChannelId", "value"]),
        "text": tlc.get("textOriginal"),
        "like_count": tlc.get("likeCount"),
        "published_at": tlc.get("publishedAt"),
        "updated_at": tlc.get("updatedAt"),
        "reply_count": _safe_get(item, ["snippet", "totalReplyCount"], 0),
    }

def normalize_reply_item(item: Dict, video_id: Optional[str]) -> Dict:
    s = _safe_get(item, ["snippet"], {})
    return {
        "level": "reply",
        "thread_id": None,
        "comment_id": item.get("id"),
        "parent_id": s.get("parentId"),
        "video_id": video_id,
        "author_display_name": s.get("authorDisplayName"),
        "author_channel_id": _safe_get(s, ["authorChannelId", "value"]),
        "text": s.get("textOriginal"),
        "like_count": s.get("likeCount"),
        "published_at": s.get("publishedAt"),
        "updated_at": s.get("updatedAt"),
        "reply_count": None,
    }

def get_video_title(api_key: str, video_id: str) -> Optional[str]:
    params = {"part": "snippet", "id": video_id, "key": api_key}
    r = requests.get(f"{YT_API_BASE}/videos", params=params, timeout=30)
    if r.status_code != 200:
        return None
    data = r.json()
    items = data.get("items", [])
    if not items:
        return None
    return _safe_get(items[0], ["snippet", "title"])

def get_youtube_comments(
    api_key: str,
    video_id: str,
    include_replies: bool = False,
    order: str = "relevance",
    max_pages: Optional[int] = None,
) -> List[Dict]:
    results: List[Dict] = []
    page = 0
    next_token = None

    while True:
        page += 1
        data = fetch_comment_threads(api_key, video_id, order=order, page_token=next_token)
        for item in data.get("items", []):
            row = normalize_top_level_item(item)
            results.append(row)
            if include_replies:
                replies_bundle = _safe_get(item, ["replies", "comments"], []) or []
                seen_ids = set()
                for rep in replies_bundle:
                    rrow = normalize_reply_item(rep, video_id=row["video_id"])
                    seen_ids.add(rrow["comment_id"])
                    results.append(rrow)
                total_reply = row["reply_count"] or 0
                if total_reply > len(replies_bundle):
                    for rep in fetch_replies_for_parent(api_key, row["comment_id"]):
                        rrow = normalize_reply_item(rep, video_id=row["video_id"])
                        if rrow["comment_id"] not in seen_ids:
                            results.append(rrow)
        next_token = data.get("nextPageToken")
        if not next_token:
            break
        if max_pages is not None and page >= max_pages:
            break
        time.sleep(0.1)  # jeda singkat agar tidak mem-bombardir API
    return results

def autosize_columns(ws, df: pd.DataFrame, max_width: int = 60, sample_rows: int = 1000):
    """Atur lebar kolom sheet berdasarkan panjang konten (dibatasi)."""
    for i, col in enumerate(df.columns, start=1):
        values = df[col].astype(str).values
        sample = values[:sample_rows]
        best = max([len(str(col))] + [len(v) for v in sample]) + 2
        ws.column_dimensions[get_column_letter(i)].width = min(best, max_width)

def sanitize_sheet_name(base: str) -> str:
    if base is None or str(base).strip() == "":
        base = "Sheet"
    base = re.sub(r'[:\\/*?\[\]]', '', str(base))
    base = re.sub(r'[\r\n\t]+', ' ', base).strip()
    return base[:31] if len(base) > 31 else base

def unique_sheet_name(base: str, taken: set) -> str:
    name = base
    i = 2
    while name in taken:
        suffix = f"_{i}"
        # pastikan total <= 31
        name = (base[:(31 - len(suffix))] + suffix) if len(base) + len(suffix) > 31 else (base + suffix)
        i += 1
    taken.add(name)
    return name

def run():
    if not API_KEY or API_KEY.startswith("ISI_"):
        raise ValueError("Plase Fill API_KEY")
    video_ids = read_video_ids(VIDEO_IDS_FILE)
    if not video_ids:
        raise ValueError(f"No video_id read from file: {VIDEO_IDS_FILE}")
    print(f"Find {len(video_ids)} video_id from '{VIDEO_IDS_FILE}'")
    summaries = []
    errors = []
    sheet_names_taken = set()

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        for idx, vid in enumerate(video_ids, start=1):
            print(f"[{idx}/{len(video_ids)}] Proses video_id: {vid} ...")
            title = None
            if GET_VIDEO_TITLE:
                try:
                    title = get_video_title(API_KEY, vid)
                except Exception:
                    title = None
            try:
                rows = get_youtube_comments(
                    api_key=API_KEY,
                    video_id=vid,
                    include_replies=INCLUDE_REPLIES,
                    order=ORDER,
                    max_pages=MAX_PAGES,
                )
                columns = [
                    "level", "thread_id", "comment_id", "parent_id", "video_id",
                    "author_display_name", "author_channel_id", "text",
                    "like_count", "published_at", "updated_at", "reply_count",
                ]
                df_video = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
                base_title = title if title else "Video"
                base = f"{base_title} [{vid[-6:]}]"
                base = sanitize_sheet_name(base)
                sheet_name = unique_sheet_name(base, sheet_names_taken)

                df_video.to_excel(writer, sheet_name=sheet_name, index=False)
                ws = writer.sheets[sheet_name]
                autosize_columns(ws, df_video)

                top = int((df_video["level"] == "top").sum()) if not df_video.empty else 0
                rep = int((df_video["level"] == "reply").sum()) if not df_video.empty else 0
                summaries.append({
                    "sheet_name": sheet_name,
                    "video_id": vid,
                    "video_title": title,
                    "top_level_comments": top,
                    "reply_comments": rep,
                    "total_comments": top + rep,
                    "order": ORDER,
                    "include_replies": INCLUDE_REPLIES,
                    "max_pages": MAX_PAGES,
                })
                print(f"   -> ok: {top} top-level, {rep} replies (total {top+rep})  -> sheet: {sheet_name}")
            except Exception as e:
                msg = str(e)
                errors.append({"video_id": vid, "video_title": title, "error": msg})
                print(f"   -> ERROR: {msg}")
            time.sleep(0.2) 
        df_summary = pd.DataFrame(summaries, columns=[
            "sheet_name", "video_id", "video_title",
            "top_level_comments", "reply_comments", "total_comments",
            "order", "include_replies", "max_pages",
        ]) if summaries else pd.DataFrame(columns=[
            "sheet_name", "video_id", "video_title",
            "top_level_comments", "reply_comments", "total_comments",
            "order", "include_replies", "max_pages",
        ])
        df_errors = pd.DataFrame(errors, columns=["video_id", "video_title", "error"]) if errors else pd.DataFrame(columns=["video_id", "video_title", "error"])
        df_summary.to_excel(writer, sheet_name="video_summary", index=False)
        ws_s = writer.sheets["video_summary"]
        autosize_columns(ws_s, df_summary)
        df_errors.to_excel(writer, sheet_name="errors", index=False)
        ws_e = writer.sheets["errors"]
        autosize_columns(ws_e, df_errors)

    print(f"Finish. Save to: {OUT_XLSX}")
    print(f"   - video_summary: {len(df_summary)} raw")
    print(f"   - errors: {len(df_errors)} raw")

if __name__ == "__main__":
    run()