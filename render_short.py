"""Fast 1080x1920 English Tech/AI Shorts renderer using Edge-TTS + Pillow + FFmpeg."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import edge_tts
from PIL import Image, ImageDraw, ImageFont

W, H = 1080, 1920
VOICE = "en-US-AndrewNeural"
RATE = "+8%"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _hex_rgb(hx: str) -> tuple[int, int, int]:
    h = hx.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=font)
        if bbox[2] - bbox[0] <= max_w:
            cur = test
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_card(
    out_path: Path,
    badge: str,
    tag: str,
    title: str,
    stat: str,
    body: str,
    accent_hex: str,
    step_idx: int,
    total_steps: int,
) -> None:
    img = Image.new("RGB", (W, H), (10, 14, 23))
    draw = ImageDraw.Draw(img)
    accent = _hex_rgb(accent_hex)

    # Subtle tech grid
    for x in range(0, W, 90):
        draw.line([(x, 0), (x, H)], fill=(18, 26, 42), width=1)
    for y in range(0, H, 90):
        draw.line([(0, y), (W, y)], fill=(18, 26, 42), width=1)

    # Top progress bar
    bar_x0, bar_x1, bar_y = 80, W - 80, 95
    draw.rounded_rectangle([bar_x0, bar_y, bar_x1, bar_y + 12], radius=6, fill=(30, 41, 59))
    fill_w = int((bar_x1 - bar_x0) * (step_idx + 1) / max(1, total_steps))
    draw.rounded_rectangle([bar_x0, bar_y, bar_x0 + fill_w, bar_y + 12], radius=6, fill=accent)

    # Top badge
    f_badge = _load_font(34, bold=True)
    draw.rounded_rectangle([80, 150, 560, 215], radius=18, fill=(22, 32, 50), outline=accent, width=2)
    draw.text((110, 164), badge, font=f_badge, fill=accent)

    # Main center card
    card_box = [70, 360, W - 70, 1240]
    draw.rounded_rectangle(card_box, radius=38, fill=(17, 24, 39), outline=(45, 58, 82), width=3)
    draw.rounded_rectangle([70, 360, W - 70, 376], radius=8, fill=accent)

    f_tag = _load_font(38, bold=True)
    draw.text((125, 430), tag, font=f_tag, fill=accent)

    f_title = _load_font(86, bold=True)
    y_cur = 520
    for ln in _wrap_text(draw, title, f_title, W - 260):
        draw.text((125, y_cur), ln, font=f_title, fill=(248, 250, 252))
        y_cur += 102

    if stat:
        f_stat = _load_font(48, bold=True)
        pill_y = y_cur + 28
        draw.rounded_rectangle([125, pill_y, 760, pill_y + 84], radius=20, fill=(24, 36, 56), outline=accent, width=2)
        draw.text((155, pill_y + 16), stat, font=f_stat, fill=accent)
        y_cur = pill_y + 125
    else:
        y_cur += 40

    f_body = _load_font(46, bold=False)
    for ln in _wrap_text(draw, body, f_body, W - 260):
        draw.text((125, y_cur), ln, font=f_body, fill=(203, 213, 225))
        y_cur += 62

    img.save(out_path)


async def _synth_segment(text: str, mp3_path: Path) -> tuple[float, list[tuple[float, float, str]]]:
    comm = edge_tts.Communicate(text, VOICE, rate=RATE)
    words: list[tuple[float, float, str]] = []
    audio_bytes = bytearray()
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            audio_bytes.extend(chunk["data"])
        elif ctype == "WordBoundary":
            start_s = float(chunk["offset"]) / 10_000_000.0
            dur_s = float(chunk["duration"]) / 10_000_000.0
            words.append((start_s, start_s + dur_s, str(chunk["text"])))
    mp3_path.write_bytes(bytes(audio_bytes))

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp3_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    dur = float(probe.stdout.strip() or "3.0")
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
Style: Default,DejaVu Sans,58,&H00FFFFFF,&H0038BDF8,&H000A0E17,&HAA0A0E17,-1,0,0,0,100,100,0,0,3,18,0,2,80,80,310,1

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

    slides: list[dict[str, str]] = [
        {
            "tag": "INTRO",
            "title": "Top Open-Source AI Agents",
            "stat": "Dec 2026 GitHub Radar",
            "body": cfg["hook"],
            "narration": cfg["hook"],
            "accent": "#38BDF8",
        }
    ]
    for seg in cfg["segments"]:
        slides.append({
            "tag": seg["tag"],
            "title": seg["title"],
            "stat": seg["stat"],
            "body": seg["narration"],
            "narration": seg["narration"],
            "accent": seg["accent"],
        })
    slides.append({
        "tag": "NEXT STEP",
        "title": cfg["cta_title"],
        "stat": cfg["cta_sub"],
        "body": cfg["cta"],
        "narration": cfg["cta"],
        "accent": "#F472B6",
    })

    total = len(slides)
    concat_img_lines: list[str] = []
    concat_aud_lines: list[str] = []
    ass_events: list[tuple[float, float, str]] = []
    offset = 0.0

    for idx, sl in enumerate(slides):
        png_path = tmp_dir / f"slide_{idx}.png"
        mp3_path = tmp_dir / f"aud_{idx}.mp3"
        _draw_card(
            png_path,
            badge=cfg["badge"],
            tag=sl["tag"],
            title=sl["title"],
            stat=sl["stat"],
            body=sl["body"],
            accent_hex=sl["accent"],
            step_idx=idx,
            total_steps=total,
        )
        dur, words = await _synth_segment(sl["narration"], mp3_path)
        pad_dur = dur + 0.25
        concat_img_lines.append(f"file '{png_path.resolve()}'")
        concat_img_lines.append(f"duration {pad_dur:.3f}")
        concat_aud_lines.append(f"file '{mp3_path.resolve()}'")

        # Group words into punchy 4-word caption chunks
        if words:
            for j in range(0, len(words), 4):
                grp = words[j : j + 4]
                st = offset + grp[0][0]
                en = offset + grp[-1][1] + 0.08
                txt = " ".join(w[2] for w in grp)
                ass_events.append((st, en, txt))
        else:
            ass_events.append((offset, offset + dur, sl["narration"]))
        offset += pad_dur

    concat_img_lines.append(f"file '{(tmp_dir / f'slide_{total - 1}.png').resolve()}'")
    img_list = tmp_dir / "imgs.txt"
    aud_list = tmp_dir / "auds.txt"
    ass_file = tmp_dir / "captions.ass"
    img_list.write_text("\n".join(concat_img_lines) + "\n", encoding="utf-8")
    aud_list.write_text("\n".join(concat_aud_lines) + "\n", encoding="utf-8")
    _build_ass(ass_events, ass_file)

    merged_audio = tmp_dir / "full_audio.m4a"
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(aud_list),
            "-af", "apad=pad_dur=0.25", "-c:a", "aac", "-b:a", "192k", str(merged_audio),
        ],
        check=True,
    )

    final_mp4 = out_dir / "ai_short.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0", "-i", str(img_list),
            "-i", str(merged_audio),
            "-vf", f"ass={ass_file.as_posix()},fps=30,format=yuv420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-c:a", "copy", "-shortest",
            str(final_mp4),
        ],
        check=True,
    )
    print(f"RENDERED: {final_mp4} ({final_mp4.stat().st_size} bytes, ~{offset:.1f}s)")


if __name__ == "__main__":
    asyncio.run(main())
