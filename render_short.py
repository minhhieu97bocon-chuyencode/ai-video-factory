"""v3 1080x1920 60fps Motion Graphics Shorts Renderer:
- TTS: Cloudflare Workers AI (@cf/deepgram/aura-2-en) with 10-key rotation + @cf/openai/whisper word timestamps (fallback: Edge-TTS)
- AI Visuals: Cloudflare Workers AI (@cf/black-forest-labs/flux-1-schnell) dynamic ambient backgrounds + Real GitHub Repo Screenshots
- Video Engine: Playwright 60fps Web Animations API (sub-pixel smooth, zero FFmpeg zoompan jitter) + dynamic karaoke word-highlight captions
- BGM: Wikimedia Commons CC0/PD ambient music mixed at -22 dB (fallback: clean generated ambient pad)
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import edge_tts
import httpx
from playwright.async_api import async_playwright

W, H = 1080, 1920
FPS = 60
EDGE_VOICE = "en-US-AndrewNeural"
EDGE_RATE = "+6%"
UA = "Mozilla/5.0 (compatible; ai-video-factory/3.0; +https://github.com/minhhieu97bocon-chuyencode/ai-video-factory)"


def _parse_cf_accounts() -> list[tuple[str, str]]:
    raw = os.getenv("CF_ACCOUNTS", "").strip()
    if not raw:
        return []
    pairs: list[tuple[str, str]] = []
    for item in re.split(r"[,;\n]+", raw):
        item = item.strip()
        if not item:
            continue
        if ":" in item:
            acc, tok = item.split(":", 1)
        elif "|" in item:
            acc, tok = item.split("|", 1)
        else:
            continue
        acc, tok = acc.strip(), tok.strip()
        if acc and tok:
            pairs.append((acc, tok))
    return pairs


class CloudflarePool:
    def __init__(self, accounts: list[tuple[str, str]]) -> None:
        self.accounts = accounts
        self.idx = 0

    async def run_binary(self, model: str, payload: dict[str, Any], timeout: float = 45.0) -> bytes | None:
        if not self.accounts:
            return None
        for attempt in range(len(self.accounts)):
            acc_id, token = self.accounts[(self.idx + attempt) % len(self.accounts)]
            url = f"https://api.cloudflare.com/client/v4/accounts/{acc_id}/ai/run/{model}"
            try:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    r = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                        json=payload,
                    )
                if r.status_code == 200 and len(r.content) > 500:
                    self.idx = (self.idx + attempt + 1) % len(self.accounts)
                    ct = r.headers.get("content-type", "")
                    if "application/json" in ct:
                        data = r.json()
                        img_b64 = data.get("result", {}).get("image")
                        if img_b64:
                            return base64.b64decode(img_b64)
                    else:
                        return r.content
                else:
                    print(f"CF {model} acc#{attempt} HTTP {r.status_code}: {r.text[:160]}")
            except Exception as exc:
                print(f"CF {model} acc#{attempt} error: {exc}")
        return None

    async def run_whisper(self, audio_bytes: bytes) -> list[tuple[float, float, str]]:
        if not self.accounts:
            return []
        for attempt in range(len(self.accounts)):
            acc_id, token = self.accounts[(self.idx + attempt) % len(self.accounts)]
            url = f"https://api.cloudflare.com/client/v4/accounts/{acc_id}/ai/run/@cf/openai/whisper"
            try:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    r = await client.post(
                        url,
                        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
                        content=audio_bytes,
                    )
                if r.status_code == 200:
                    self.idx = (self.idx + attempt + 1) % len(self.accounts)
                    res = r.json().get("result", {})
                    words_out: list[tuple[float, float, str]] = []
                    for w in res.get("words", []) or []:
                        txt = str(w.get("word", "")).strip()
                        if txt:
                            words_out.append((float(w.get("start", 0.0)), float(w.get("end", 0.0)), txt))
                    if words_out:
                        return words_out
            except Exception as exc:
                print(f"CF whisper acc#{attempt} error: {exc}")
        return []


def _ffprobe_duration(path: Path) -> float:
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(probe.stdout.strip() or "3.0")


async def _synth_segment(
    text: str,
    audio_path: Path,
    cf_pool: CloudflarePool,
) -> tuple[float, list[tuple[float, float, str]]]:
    words: list[tuple[float, float, str]] = []
    cf_audio = await cf_pool.run_binary(
        "@cf/deepgram/aura-2-en",
        {"text": text, "speaker": "orion"},
    )
    if cf_audio:
        audio_path.write_bytes(cf_audio)
        words = await cf_pool.run_whisper(cf_audio)
        print(f"TTS: Cloudflare Aura-2 OK ({len(cf_audio)} bytes, {len(words)} word timestamps)")
    else:
        print("TTS: Falling back to Edge-TTS")
        comm = edge_tts.Communicate(text, EDGE_VOICE, rate=EDGE_RATE)
        audio_bytes = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                audio_bytes.extend(chunk["data"])
            elif chunk.get("type") == "WordBoundary":
                st = float(chunk["offset"]) / 10_000_000.0
                dur = float(chunk["duration"]) / 10_000_000.0
                words.append((st, st + dur, str(chunk["text"])))
        audio_path.write_bytes(bytes(audio_bytes))

    dur = _ffprobe_duration(audio_path)
    if not words:
        toks = text.split()
        step = dur / max(1, len(toks))
        words = [(i * step, (i + 1) * step, t) for i, t in enumerate(toks)]
    return dur, words


async def _capture_repo_screenshot(page: Any, url: str, out_png: Path) -> bool:
    if not url:
        return False
    try:
        await page.set_viewport_size({"width": 1000, "height": 620})
        await page.emulate_media(color_scheme="dark")
        await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        await page.wait_for_timeout(1400)
        await page.screenshot(path=str(out_png))
        return out_png.exists() and out_png.stat().st_size > 5000
    except Exception as exc:
        print(f"Screenshot fallback for {url}: {exc}")
        return False


async def _fetch_clean_bgm(out_bgm: Path, target_dur: float) -> bool:
    try:
        async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": UA}) as client:
            r = await client.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": "filetype:audio ambient electronic synth",
                    "gsrnamespace": "6",
                    "gsrlimit": "8",
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata",
                    "format": "json",
                },
            )
            if r.status_code == 200:
                pages = r.json().get("query", {}).get("pages", {})
                for p in pages.values():
                    info = (p.get("imageinfo") or [{}])[0]
                    meta = info.get("extmetadata", {})
                    lic = str(meta.get("LicenseShortName", {}).get("value", "")).lower()
                    url = info.get("url", "")
                    if url and any(k in lic for k in ("cc0", "public domain", "cc-by-4.0", "cc by 4.0", "cc-by-3.0")):
                        aud = await client.get(url)
                        if aud.status_code == 200 and len(aud.content) > 20000:
                            raw_bgm = out_bgm.with_suffix(".download")
                            raw_bgm.write_bytes(aud.content)
                            subprocess.run(
                                [
                                    "ffmpeg", "-loglevel", "error", "-nostats", "-y", "-stream_loop", "-1", "-i", str(raw_bgm),
                                    "-t", f"{target_dur:.2f}",
                                    "-af", f"afade=t=in:st=0:d=1.0,afade=t=out:st={max(0.5, target_dur-1.2):.2f}:d=1.2,volume=0.08",
                                    "-c:a", "aac", "-b:a", "128k", str(out_bgm),
                                ],
                                check=True,
                            )
                            print(f"BGM: Wikimedia Commons ({lic}) OK")
                            return True
    except Exception as exc:
        print(f"Wikimedia BGM fallback: {exc}")

    try:
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-nostats", "-y", "-f", "lavfi",
                "-i", f"sine=frequency=110:duration={target_dur:.2f}",
                "-f", "lavfi", "-i", f"sine=frequency=164.81:duration={target_dur:.2f}",
                "-f", "lavfi", "-i", f"sine=frequency=220:duration={target_dur:.2f}",
                "-filter_complex", f"[0:a][1:a][2:a]amix=inputs=3:duration=shortest,lowpass=f=380,afade=t=in:st=0:d=1.2,afade=t=out:st={max(0.5, target_dur-1.5):.2f}:d=1.5,volume=0.055[a]",
                "-map", "[a]", "-c:a", "aac", "-b:a", "128k", str(out_bgm),
            ],
            check=True,
        )
        print("BGM: Clean synthesized ambient pad OK")
        return True
    except Exception as exc:
        print(f"BGM synth error: {exc}")
        return False


def _build_motion_html(
    badge: str,
    tag: str,
    title: str,
    stat: str,
    accent: str,
    bullets: list[str],
    screenshot_b64: str,
    bg_b64: str,
    repo_label: str,
    progress_start: float,
    progress_end: float,
    duration_ms: int,
    words: list[tuple[float, float, str]],
) -> str:
    bullet_html = "".join(
        f'<div class="bullet" style="--i:{idx};"><span class="dot"></span><span>{html.escape(b)}</span></div>'
        for idx, b in enumerate(bullets)
    )
    img_block = (
        f'<div class="browser">'
        f'  <div class="browser-bar">'
        f'    <span class="dots"><i></i><i></i><i></i></span>'
        f'    <span class="url">{html.escape(repo_label)}</span>'
        f'  </div>'
        f'  <div class="browser-viewport"><img src="data:image/png;base64,{screenshot_b64}" /></div>'
        f'</div>'
        if screenshot_b64
        else ""
    )
    bg_layer = (
        f'<div class="ai-bg" style="background-image:url(\'data:image/jpeg;base64,{bg_b64}\');"></div>'
        if bg_b64
        else ""
    )

    chunks: list[dict[str, Any]] = []
    for i in range(0, len(words), 3):
        grp = words[i : i + 3]
        chunks.append({
            "start": int(grp[0][0] * 1000),
            "end": int(grp[-1][1] * 1000) + 80,
            "words": [{"s": int(w[0] * 1000), "e": int(w[1] * 1000), "t": w[2]} for w in grp],
        })
    chunks_json = json.dumps(chunks, ensure_ascii=False)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1080px; height: 1920px; overflow: hidden;
    font-family: 'DejaVu Sans', system-ui, -apple-system, sans-serif;
    background: #050811;
    color: #F8FAFC;
    display: flex; flex-direction: column; padding: 72px 60px 360px 60px;
    position: relative;
  }}
  .ai-bg {{
    position: fixed; inset: -60px; z-index: 0;
    background-size: cover; background-position: center;
    opacity: 0.24; filter: blur(18px) saturate(1.25);
    animation: bgDrift {duration_ms}ms linear forwards;
    will-change: transform;
  }}
  .scrim {{
    position: fixed; inset: 0; z-index: 1;
    background: radial-gradient(circle at 20% 15%, {accent}26, transparent 50%),
                linear-gradient(180deg, rgba(5,8,17,0.72), rgba(5,8,17,0.92));
  }}
  .grid-bg {{
    position: fixed; inset: 0; z-index: 2; opacity: 0.16;
    background-image: linear-gradient(to right, #1E293B 1px, transparent 1px),
                      linear-gradient(to bottom, #1E293B 1px, transparent 1px);
    background-size: 72px 72px;
  }}
  .content {{ position: relative; z-index: 3; display: flex; flex-direction: column; height: 100%; }}
  .progress-wrap {{
    width: 100%; height: 10px; background: rgba(30,41,59,0.85); border-radius: 99px; overflow: hidden; margin-bottom: 30px;
  }}
  .progress-fill {{
    height: 100%; width: {progress_start:.1f}%;
    background: linear-gradient(90deg, {accent}, #818CF8); border-radius: 99px;
    animation: progGrow {duration_ms}ms linear forwards;
  }}
  .top-row {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 34px; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 12px;
    padding: 12px 26px; border-radius: 999px;
    background: rgba(15,23,42,0.88); border: 2px solid {accent};
    color: {accent}; font-size: 28px; font-weight: 800; letter-spacing: 0.05em;
    opacity: 0; transform: translateY(-20px) scale(0.95);
    animation: popDown 420ms cubic-bezier(0.16, 1, 0.3, 1) 60ms forwards;
  }}
  .card {{
    flex: 1; display: flex; flex-direction: column; justify-content: space-between;
    background: linear-gradient(180deg, rgba(17,24,39,0.86), rgba(9,13,24,0.94));
    border: 2px solid rgba(51,65,85,0.8); border-top: 8px solid {accent};
    border-radius: 36px; padding: 46px;
    box-shadow: 0 30px 90px rgba(0,0,0,0.65);
    opacity: 0; transform: translate3d(0, 90px, 0) scale(0.92);
    animation: cardFlyIn 620ms cubic-bezier(0.16, 1, 0.3, 1) 90ms forwards;
  }}
  .tag {{
    color: {accent}; font-size: 30px; font-weight: 800; letter-spacing: 0.06em; margin-bottom: 14px;
    opacity: 0; transform: translate3d(-24px, 0, 0);
    animation: slideRight 460ms cubic-bezier(0.16, 1, 0.3, 1) 240ms forwards;
  }}
  .title {{
    font-size: 72px; font-weight: 900; line-height: 1.08; color: #FFFFFF; margin-bottom: 22px;
    opacity: 0; transform: translate3d(0, 28px, 0);
    animation: fadeUp 520ms cubic-bezier(0.16, 1, 0.3, 1) 340ms forwards;
  }}
  .stat-pill {{
    display: inline-block; align-self: flex-start;
    padding: 14px 28px; border-radius: 16px;
    background: {accent}22; border: 2px solid {accent};
    color: {accent}; font-size: 34px; font-weight: 800; margin-bottom: 28px;
    max-width: 100%; word-break: break-word;
    opacity: 0; transform: scale(0.82);
    animation: pillSpring 540ms cubic-bezier(0.34, 1.56, 0.64, 1) 480ms forwards;
  }}
  .bullets {{ display: flex; flex-direction: column; gap: 18px; margin-bottom: 28px; }}
  .bullet {{
    display: flex; align-items: flex-start; gap: 16px; font-size: 34px; line-height: 1.32; color: #E2E8F0;
    opacity: 0; transform: translate3d(0, 22px, 0);
    animation: fadeUp 480ms cubic-bezier(0.16, 1, 0.3, 1) calc(620ms + var(--i) * 260ms) forwards;
  }}
  .dot {{ width: 14px; height: 14px; border-radius: 50%; background: {accent}; margin-top: 14px; flex-shrink: 0; box-shadow: 0 0 12px {accent}; }}
  .browser {{
    border-radius: 22px; overflow: hidden; border: 2px solid #334155; background: #0B1120;
    box-shadow: 0 16px 40px rgba(0,0,0,0.55);
    opacity: 0; transform: translate3d(0, 45px, 0) scale(0.96);
    animation: fadeUpZoom 620ms cubic-bezier(0.16, 1, 0.3, 1) 900ms forwards;
  }}
  .browser-bar {{
    display: flex; align-items: center; gap: 16px; padding: 14px 20px;
    background: #1E293B; border-bottom: 1px solid #334155;
  }}
  .dots {{ display: flex; gap: 8px; }}
  .dots i {{ width: 12px; height: 12px; border-radius: 50%; background: #64748B; display: block; }}
  .url {{ font-size: 22px; color: #94A3B8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .browser-viewport {{ width: 100%; height: 420px; overflow: hidden; position: relative; }}
  .browser-viewport img {{
    width: 100%; height: 500px; object-fit: cover; object-position: top; display: block;
    animation: imgPan {duration_ms}ms ease-in-out forwards;
    will-change: transform;
  }}

  .captions {{
    position: fixed; left: 60px; right: 60px; bottom: 135px; z-index: 10;
    display: flex; justify-content: center; align-items: center; min-height: 140px;
  }}
  .cap-box {{
    display: inline-flex; flex-wrap: wrap; justify-content: center; gap: 14px;
    padding: 18px 34px; border-radius: 26px;
    background: rgba(7, 11, 20, 0.84); border: 2px solid rgba(255,255,255,0.14);
    box-shadow: 0 16px 40px rgba(0,0,0,0.65);
  }}
  .cap-word {{
    font-size: 56px; font-weight: 900; color: #CBD5E1; line-height: 1.15;
    text-shadow: 0 4px 12px rgba(0,0,0,0.8);
  }}
  .cap-word.active {{
    color: {accent};
    transform: scale(1.08);
    text-shadow: 0 0 22px {accent}88, 0 4px 12px rgba(0,0,0,0.9);
  }}

  @keyframes bgDrift {{
    from {{ transform: scale(1.02) translate3d(0px, 0px, 0); }}
    to   {{ transform: scale(1.10) translate3d(-18px, -18px, 0); }}
  }}
  @keyframes progGrow {{
    from {{ width: {progress_start:.1f}%; }}
    to   {{ width: {progress_end:.1f}%; }}
  }}
  @keyframes popDown {{
    to {{ opacity: 1; transform: translateY(0) scale(1); }}
  }}
  @keyframes cardFlyIn {{
    to {{ opacity: 1; transform: translate3d(0, 0, 0) scale(1); }}
  }}
  @keyframes slideRight {{
    to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
  }}
  @keyframes fadeUp {{
    to {{ opacity: 1; transform: translate3d(0, 0, 0); }}
  }}
  @keyframes pillSpring {{
    to {{ opacity: 1; transform: scale(1); }}
  }}
  @keyframes fadeUpZoom {{
    to {{ opacity: 1; transform: translate3d(0, 0, 0) scale(1); }}
  }}
  @keyframes imgPan {{
    0%   {{ transform: translate3d(0, 0px, 0) scale(1.0); }}
    100% {{ transform: translate3d(0, -60px, 0) scale(1.03); }}
  }}
</style>
</head>
<body>
  {bg_layer}
  <div class="scrim"></div>
  <div class="grid-bg"></div>
  <div class="content">
    <div class="progress-wrap"><div class="progress-fill"></div></div>
    <div class="top-row"><div class="badge">{html.escape(badge)}</div></div>
    <div class="card">
      <div>
        <div class="tag">{html.escape(tag)}</div>
        <div class="title">{html.escape(title)}</div>
        <div class="stat-pill">{html.escape(stat)}</div>
        <div class="bullets">{bullet_html}</div>
      </div>
      {img_block}
    </div>
  </div>
  <div class="captions" id="capWrap"></div>
<script>
  const CHUNKS = {chunks_json};
  const capWrap = document.getElementById('capWrap');
  window.__setTime = (tMs) => {{
    document.getAnimations().forEach(a => {{
      a.pause();
      a.currentTime = tMs;
    }});
    const active = CHUNKS.find(c => tMs >= c.start && tMs <= c.end) || CHUNKS.find(c => tMs < c.start);
    if (!active || tMs > (CHUNKS[CHUNKS.length - 1]?.end ?? 0) + 250 || tMs < active.start - 150) {{
      capWrap.innerHTML = '';
      return;
    }}
    let htmlStr = '<div class="cap-box">';
    for (const w of active.words) {{
      const isAct = tMs >= w.s && tMs <= w.e + 80;
      htmlStr += `<span class="cap-word${{isAct ? ' active' : ''}}">${{w.t.replace(/</g,'&lt;')}}</span>`;
    }}
    htmlStr += '</div>';
    capWrap.innerHTML = htmlStr;
  }};
</script>
</body>
</html>"""


async def _render_motion_slide(
    page: Any,
    html_str: str,
    clip_dur: float,
    out_mp4: Path,
) -> None:
    await page.set_viewport_size({"width": W, "height": H})
    await page.set_content(html_str, wait_until="load")
    total_frames = max(30, int(round(clip_dur * FPS)))

    proc = subprocess.Popen(
        [
            "ffmpeg", "-loglevel", "error", "-nostats", "-y",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for f in range(total_frames):
            t_ms = (f / FPS) * 1000.0
            await page.evaluate(f"window.__setTime({t_ms:.2f})")
            jpg = await page.screenshot(type="jpeg", quality=90)
            proc.stdin.write(jpg)
    finally:
        proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg pipe failed with code {ret}")


async def main() -> None:
    cfg = json.loads(Path("script.json").read_text(encoding="utf-8"))
    out_dir = Path("output")
    tmp_dir = Path("tmp_build")
    out_dir.mkdir(exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)

    cf_accounts = _parse_cf_accounts()
    print(f"Loaded {len(cf_accounts)} Cloudflare account(s)")
    cf_pool = CloudflarePool(cf_accounts)

    slides: list[dict[str, Any]] = [
        {
            "tag": "GITHUB RADAR",
            "title": "3 AI Agents Developers Are Starring",
            "stat": "Verified Open-Source Repos",
            "accent": "#38BDF8",
            "bullets": [
                "Ranked by real Dec 2026 GitHub momentum",
                "Real terminal & workflow capabilities",
                "All 3 are free & open-source to run",
            ],
            "repo_url": "",
            "bg_prompt": "futuristic dark blue glowing AI neural network circuit board minimal abstract 4k",
            "narration": cfg["hook"],
        }
    ]
    for seg in cfg["segments"]:
        s = dict(seg)
        s.setdefault("bg_prompt", f"dark sleek cyberpunk tech abstract server glowing {seg.get('accent', 'blue')} minimal")
        slides.append(s)
    slides.append({
        "tag": "NEXT STEP",
        "title": cfg["cta_title"],
        "stat": cfg["cta_sub"],
        "accent": "#F472B6",
        "bullets": [
            "Daily 45-second verified tool breakdowns",
            "Direct GitHub & stack links in description",
        ],
        "repo_url": "",
        "bg_prompt": "abstract dark neon magenta and indigo data stream minimal 4k",
        "narration": cfg["cta"],
    })

    slide_clips: list[Path] = []
    slide_durs: list[float] = []
    aud_files: list[Path] = []
    xfade_dur = 0.35
    total_audio_dur = 0.0

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()
        shot_page = await browser.new_page()

        for idx, s in enumerate(slides):
            aud_path = tmp_dir / f"seg_{idx}.mp3"
            dur, words = await _synth_segment(s["narration"], aud_path, cf_pool)
            total_audio_dur += dur

            shot_b64 = ""
            repo_url = s.get("repo_url", "")
            if repo_url:
                shot_png = tmp_dir / f"shot_{idx}.png"
                if await _capture_repo_screenshot(shot_page, repo_url, shot_png):
                    shot_b64 = base64.b64encode(shot_png.read_bytes()).decode("ascii")

            bg_bytes = await cf_pool.run_binary(
                "@cf/black-forest-labs/flux-1-schnell",
                {"prompt": s["bg_prompt"], "num_steps": 4},
            )
            bg_b64 = base64.b64encode(bg_bytes).decode("ascii") if bg_bytes else ""

            clip_dur = dur + (xfade_dur if idx < len(slides) - 1 else 0.35)
            p_start = (idx / len(slides)) * 100.0
            p_end = ((idx + 1) / len(slides)) * 100.0
            html_str = _build_motion_html(
                badge=cfg["badge"],
                tag=s["tag"],
                title=s["title"],
                stat=s["stat"],
                accent=s["accent"],
                bullets=s["bullets"],
                screenshot_b64=shot_b64,
                bg_b64=bg_b64,
                repo_label=repo_url.replace("https://", ""),
                progress_start=p_start,
                progress_end=p_end,
                duration_ms=int(clip_dur * 1000),
                words=words,
            )
            clip_path = tmp_dir / f"slide_{idx}.mp4"
            await _render_motion_slide(page, html_str, clip_dur, clip_path)

            slide_clips.append(clip_path)
            slide_durs.append(clip_dur)
            aud_files.append(aud_path)

        await browser.close()

    aud_list = tmp_dir / "auds.txt"
    aud_list.write_text("\n".join(f"file '{a.resolve()}'" for a in aud_files) + "\n", encoding="utf-8")
    voice_m4a = tmp_dir / "voice_norm.m4a"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-nostats", "-y", "-f", "concat", "-safe", "0", "-i", str(aud_list),
            "-af", "loudnorm=I=-15:TP=-1.5:LRA=11",
            "-c:a", "aac", "-b:a", "192k", str(voice_m4a),
        ],
        check=True,
    )

    bgm_m4a = tmp_dir / "bgm.m4a"
    has_bgm = await _fetch_clean_bgm(bgm_m4a, total_audio_dur + 1.0)
    final_audio = tmp_dir / "final_audio.m4a"
    if has_bgm:
        subprocess.run(
            [
                "ffmpeg", "-loglevel", "error", "-nostats", "-y", "-i", str(voice_m4a), "-i", str(bgm_m4a),
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first:dropout_transition=2[aout]",
                "-map", "[aout]", "-c:a", "aac", "-b:a", "192k", str(final_audio),
            ],
            check=True,
        )
    else:
        final_audio = voice_m4a

    inputs: list[str] = []
    for c in slide_clips:
        inputs.extend(["-i", str(c)])
    inputs.extend(["-i", str(final_audio)])

    fc_parts: list[str] = []
    cur_label = "[0:v]"
    acc_dur = slide_durs[0]
    for i in range(1, len(slide_clips)):
        off = max(0.1, acc_dur - xfade_dur)
        out_lbl = f"[v{i}]"
        fc_parts.append(f"{cur_label}settb=AVTB[a{i}];[{i}:v]settb=AVTB[b{i}];[a{i}][b{i}]xfade=transition=smoothleft:duration={xfade_dur}:offset={off:.3f}{out_lbl}")
        cur_label = out_lbl
        acc_dur = off + slide_durs[i]

    fc_parts.append(f"{cur_label}format=yuv420p[vout]")
    filter_complex = ";".join(fc_parts)

    final_mp4 = out_dir / "ai_short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-nostats", "-y", *inputs,
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", f"{len(slide_clips)}:a",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18",
            "-c:a", "copy", "-shortest",
            str(final_mp4),
        ],
        check=True,
    )
    print(f"RENDERED v3 60fps: {final_mp4} ({final_mp4.stat().st_size} bytes, ~{total_audio_dur:.1f}s)")


if __name__ == "__main__":
    asyncio.run(main())
