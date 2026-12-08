"""v2 1080x1920 Shorts Renderer: Playwright HTML/CSS UI + Real GitHub Repo Screenshots + Edge-TTS/ElevenLabs + FFmpeg xfade."""

from __future__ import annotations

import asyncio
import base64
import html
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import edge_tts
import httpx
from playwright.async_api import async_playwright

W, H = 1080, 1920
EDGE_VOICE = "en-US-AndrewNeural"
EDGE_RATE = "+6%"


async def _capture_repo_screenshot(page: Any, url: str, out_png: Path) -> bool:
    if not url:
        return False
    try:
        await page.set_viewport_size({"width": 1000, "height": 620})
        await page.emulate_media(color_scheme="dark")
        await page.goto(url, wait_until="domcontentloaded", timeout=20000)
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(out_png))
        return out_png.exists() and out_png.stat().st_size > 5000
    except Exception as exc:
        print(f"Screenshot fallback for {url}: {exc}")
        return False


def _build_slide_html(
    badge: str,
    tag: str,
    title: str,
    stat: str,
    accent: str,
    bullets: list[str],
    screenshot_b64: str,
    repo_label: str,
    progress_pct: int,
) -> str:
    bullet_html = "".join(
        f'<div class="bullet"><span class="dot"></span><span>{html.escape(b)}</span></div>'
        for b in bullets
    )
    img_block = (
        f'<div class="browser">'
        f'  <div class="browser-bar">'
        f'    <span class="dots"><i></i><i></i><i></i></span>'
        f'    <span class="url">{html.escape(repo_label)}</span>'
        f'  </div>'
        f'  <img src="data:image/png;base64,{screenshot_b64}" />'
        f'</div>'
        if screenshot_b64
        else ""
    )
    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    width: 1080px; height: 1920px; overflow: hidden;
    font-family: 'DejaVu Sans', system-ui, -apple-system, sans-serif;
    background: radial-gradient(circle at 20% 15%, {accent}22, transparent 45%),
                radial-gradient(circle at 85% 80%, #6366f120, transparent 45%),
                #070B14;
    color: #F8FAFC;
    display: flex; flex-direction: column; padding: 72px 64px 380px 64px;
  }}
  .grid-bg {{
    position: fixed; inset: 0; z-index: 0; opacity: 0.22;
    background-image: linear-gradient(to right, #1E293B 1px, transparent 1px),
                      linear-gradient(to bottom, #1E293B 1px, transparent 1px);
    background-size: 72px 72px;
  }}
  .content {{ position: relative; z-index: 1; display: flex; flex-direction: column; height: 100%; }}
  .progress-wrap {{
    width: 100%; height: 10px; background: #1E293B; border-radius: 99px; overflow: hidden; margin-bottom: 34px;
  }}
  .progress-fill {{
    height: 100%; width: {progress_pct}%; background: linear-gradient(90deg, {accent}, #818CF8); border-radius: 99px;
  }}
  .top-row {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 42px; }}
  .badge {{
    display: inline-flex; align-items: center; gap: 12px;
    padding: 12px 24px; border-radius: 999px;
    background: #0F172A; border: 2px solid {accent};
    color: {accent}; font-size: 28px; font-weight: 700; letter-spacing: 0.04em;
  }}
  .card {{
    flex: 1; display: flex; flex-direction: column; justify-content: space-between;
    background: linear-gradient(180deg, rgba(17,24,39,0.92), rgba(11,16,28,0.96));
    border: 2px solid #263248; border-top: 8px solid {accent};
    border-radius: 36px; padding: 48px;
    box-shadow: 0 24px 70px rgba(0,0,0,0.55);
  }}
  .tag {{ color: {accent}; font-size: 30px; font-weight: 700; letter-spacing: 0.06em; margin-bottom: 14px; }}
  .title {{ font-size: 72px; font-weight: 800; line-height: 1.08; color: #FFFFFF; margin-bottom: 22px; }}
  .stat-pill {{
    display: inline-block; align-self: flex-start;
    padding: 14px 28px; border-radius: 16px;
    background: {accent}1F; border: 2px solid {accent};
    color: {accent}; font-size: 34px; font-weight: 700; margin-bottom: 28px;
    max-width: 100%; word-break: break-word;
  }}
  .bullets {{ display: flex; flex-direction: column; gap: 18px; margin-bottom: 28px; }}
  .bullet {{ display: flex; align-items: flex-start; gap: 16px; font-size: 34px; line-height: 1.32; color: #E2E8F0; }}
  .dot {{ width: 14px; height: 14px; border-radius: 50%; background: {accent}; margin-top: 14px; flex-shrink: 0; }}
  .browser {{
    border-radius: 22px; overflow: hidden; border: 2px solid #334155; background: #0B1120;
    box-shadow: 0 12px 32px rgba(0,0,0,0.45);
  }}
  .browser-bar {{
    display: flex; align-items: center; gap: 16px; padding: 14px 20px;
    background: #1E293B; border-bottom: 1px solid #334155;
  }}
  .dots {{ display: flex; gap: 8px; }}
  .dots i {{ width: 12px; height: 12px; border-radius: 50%; background: #64748B; display: block; }}
  .url {{ font-size: 22px; color: #94A3B8; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
  .browser img {{ width: 100%; height: 420px; object-fit: cover; object-position: top; display: block; }}
</style>
</head>
<body>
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
</body>
</html>"""


async def _render_slide_png(page: Any, html_str: str, out_png: Path) -> None:
    await page.set_viewport_size({"width": W, "height": H})
    await page.set_content(html_str, wait_until="load")
    await page.screenshot(path=str(out_png))


async def _synth_elevenlabs(text: str, mp3_path: Path, api_key: str) -> bool:
    try:
        voice_id = os.getenv("ELEVENLABS_VOICE_ID", "pNInz6obpgDQGcFmaJgB")
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={"xi-api-key": api_key, "Content-Type": "application/json"},
                json={"text": text, "model_id": "eleven_turbo_v2_5"},
            )
        if r.status_code == 200 and len(r.content) > 1000:
            mp3_path.write_bytes(r.content)
            return True
    except Exception as exc:
        print(f"ElevenLabs fallback to Edge-TTS: {exc}")
    return False


async def _synth_segment(text: str, mp3_path: Path) -> tuple[float, list[tuple[float, float, str]]]:
    el_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    used_el = await _synth_elevenlabs(text, mp3_path, el_key) if el_key else False

    words: list[tuple[float, float, str]] = []
    if not used_el:
        comm = edge_tts.Communicate(text, EDGE_VOICE, rate=EDGE_RATE)
        audio_bytes = bytearray()
        async for chunk in comm.stream():
            if chunk.get("type") == "audio":
                audio_bytes.extend(chunk["data"])
            elif chunk.get("type") == "WordBoundary":
                st = float(chunk["offset"]) / 10_000_000.0
                dur = float(chunk["duration"]) / 10_000_000.0
                words.append((st, st + dur, str(chunk["text"])))
        mp3_path.write_bytes(bytes(audio_bytes))

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(mp3_path)],
        capture_output=True, text=True, check=True,
    )
    dur = float(probe.stdout.strip() or "3.0")
    if not words:
        toks = text.split()
        step = dur / max(1, len(toks))
        words = [(i * step, (i + 1) * step, t) for i, t in enumerate(toks)]
    return dur, words


def _fmt_ass_time(sec: float) -> str:
    cs = max(0, int(round(sec * 100)))
    h = cs // 360000
    m = (cs % 360000) // 6000
    s = (cs % 6000) // 100
    rem = cs % 100
    return f"{h}:{m:02d}:{s:02d}.{rem:02d}"


def _build_ass(events: list[tuple[float, float, str]], out_ass: Path) -> None:
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,60,&H00FFFFFF,&H0038BDF8,&H00070B14,&HB8070B14,-1,0,0,0,100,100,0,0,3,16,0,2,70,70,210,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = [header]
    for st, en, txt in events:
        clean = txt.replace("{", "(").replace("}", ")").replace("\n", " ")
        lines.append(f"Dialogue: 0,{_fmt_ass_time(st)},{_fmt_ass_time(en)},Default,,0,0,0,,{clean}")
    out_ass.write_text("\n".join(lines) + "\n", encoding="utf-8")


async def main() -> None:
    cfg = json.loads(Path("script.json").read_text(encoding="utf-8"))
    out_dir = Path("output")
    tmp_dir = Path("tmp_build")
    out_dir.mkdir(exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)

    slides: list[dict[str, Any]] = [
        {
            "tag": "GITHUB RADAR",
            "title": "3 AI Agents Developers Are Starring",
            "stat": "Verified Open-Source Repos",
            "accent": "#38BDF8",
            "bullets": [
                "Ranked by real Dec 2026 GitHub momentum",
                "Real terminal & workflow capabilities",
                "All 3 are free & open-source to run"
            ],
            "repo_url": "",
            "narration": cfg["hook"],
        }
    ]
    for seg in cfg["segments"]:
        slides.append(seg)
    slides.append({
        "tag": "NEXT STEP",
        "title": cfg["cta_title"],
        "stat": cfg["cta_sub"],
        "accent": "#F472B6",
        "bullets": [
            "Daily 45-second verified tool breakdowns",
            "Direct GitHub & stack links in description"
        ],
        "repo_url": "",
        "narration": cfg["cta"],
    })

    total = len(slides)
    slide_clips: list[Path] = []
    slide_durs: list[float] = []
    aud_files: list[Path] = []
    ass_events: list[tuple[float, float, str]] = []
    xfade_dur = 0.35
    offset = 0.0

    async with async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page()

        for idx, sl in enumerate(slides):
            shot_b64 = ""
            repo_url = sl.get("repo_url", "")
            if repo_url:
                shot_path = tmp_dir / f"repo_{idx}.png"
                if await _capture_repo_screenshot(page, repo_url, shot_path):
                    shot_b64 = base64.b64encode(shot_path.read_bytes()).decode("ascii")

            html_str = _build_slide_html(
                badge=cfg["badge"],
                tag=sl["tag"],
                title=sl["title"],
                stat=sl["stat"],
                accent=sl["accent"],
                bullets=sl.get("bullets", []),
                screenshot_b64=shot_b64,
                repo_label=repo_url.replace("https://", "") if repo_url else "github.com",
                progress_pct=int(round((idx + 1) * 100 / total)),
            )
            png_path = tmp_dir / f"slide_{idx}.png"
            await _render_slide_png(page, html_str, png_path)

            mp3_path = tmp_dir / f"aud_{idx}.mp3"
            dur, words = await _synth_segment(sl["narration"], mp3_path)
            clip_dur = dur + (xfade_dur if idx < total - 1 else 0.3)

            # Create smooth zoom-pan clip per slide (30fps)
            clip_path = tmp_dir / f"clip_{idx}.mp4"
            frames = max(30, int(round(clip_dur * 30)))
            subprocess.run(
                [
                    "ffmpeg", "-y", "-loop", "1", "-i", str(png_path),
                    "-vf", f"scale=1134:2016,zoompan=z='min(zoom+0.0007,1.05)':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s=1080x1920:fps=30,format=yuv420p",
                    "-t", f"{clip_dur:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
                    str(clip_path),
                ],
                check=True,
            )
            slide_clips.append(clip_path)
            slide_durs.append(clip_dur)
            aud_files.append(mp3_path)

            # Punchy 3-word captions synced to audio offset
            for j in range(0, len(words), 3):
                grp = words[j : j + 3]
                st = offset + grp[0][0]
                en = offset + grp[-1][1] + 0.06
                ass_events.append((st, en, " ".join(w[2] for w in grp)))
            offset += dur

        await browser.close()

    # Merge audio cleanly
    aud_list = tmp_dir / "auds.txt"
    aud_list.write_text("\n".join(f"file '{a.resolve()}'" for a in aud_files) + "\n", encoding="utf-8")
    merged_audio = tmp_dir / "full_audio.m4a"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(aud_list), "-c:a", "aac", "-b:a", "192k", str(merged_audio)],
        check=True,
    )

    # Chain smooth slideleft xfade transitions between clips
    ass_file = tmp_dir / "captions.ass"
    _build_ass(ass_events, ass_file)

    inputs: list[str] = []
    for c in slide_clips:
        inputs.extend(["-i", str(c)])
    inputs.extend(["-i", str(merged_audio)])

    fc_parts: list[str] = []
    cur_label = "[0:v]"
    acc_dur = slide_durs[0]
    for i in range(1, len(slide_clips)):
        off = max(0.1, acc_dur - xfade_dur)
        out_lbl = f"[v{i}]"
        fc_parts.append(f"{cur_label}[{i}:v]xfade=transition=slideleft:duration={xfade_dur}:offset={off:.3f}{out_lbl}")
        cur_label = out_lbl
        acc_dur = off + slide_durs[i]

    fc_parts.append(f"{cur_label}ass={ass_file.as_posix()},format=yuv420p[vout]")
    filter_complex = ";".join(fc_parts)

    final_mp4 = out_dir / "ai_short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", *inputs,
            "-filter_complex", filter_complex,
            "-map", "[vout]", "-map", f"{len(slide_clips)}:a",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-c:a", "copy", "-shortest",
            str(final_mp4),
        ],
        check=True,
    )
    print(f"RENDERED v2: {final_mp4} ({final_mp4.stat().st_size} bytes, ~{offset:.1f}s)")


if __name__ == "__main__":
    asyncio.run(main())
