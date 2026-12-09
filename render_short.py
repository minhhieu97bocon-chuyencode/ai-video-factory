"""v5.1 Pro Director Shorts Renderer (Solo + 2-Voice Dialogue Skit):
- Audio-First Sync: @cf/deepgram/aura-2-en (10-key CF rotation) + Edge-TTS multi-voice fallback + FFmpeg Voice Mastering (-14 LUFS) + @cf/openai/whisper
- Clean SFX & Dynamic Auto-Ducking: Synthesized CC0 SFX cues + Wikimedia CC0/PD BGM with sidechaincompress
- Deterministic 60fps GSAP + Playwright: Pre-blurred FLUX.1 backgrounds + stage.html seekToFrame(f) -> FFmpeg pipe
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import edge_tts
import httpx
from playwright.async_api import async_playwright

W, H = 1080, 1920
FPS = 60
EDGE_VOICE = "en-US-AndrewNeural"
EDGE_VOICE_MAP = {
    "orion": "en-US-AndrewNeural",
    "apollo": "en-US-BrianNeural",
    "arcas": "en-US-ChristopherNeural",
    "thalia": "en-US-AvaNeural",
    "luna": "en-US-EmmaNeural",
    "athena": "en-US-JennyNeural",
}
UA = "Mozilla/5.0 (compatible; ai-video-factory/5.1; +https://github.com/minhhieu97bocon-chuyencode/ai-video-factory)"


def _parse_cf_accounts() -> list[tuple[str, str]]:
    raw = os.getenv("CF_ACCOUNTS", "").strip()
    if not raw:
        return []
    pairs: list[tuple[str, str]] = []
    for item in re.split(r"[,;\n]+", raw):
        item = item.strip()
        if not item:
            continue
        sep = ":" if ":" in item else ("|" if "|" in item else "")
        if not sep:
            continue
        acc, tok = [x.strip() for x in item.split(sep, 1)]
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
                        img_b64 = r.json().get("result", {}).get("image")
                        if img_b64:
                            return base64.b64decode(img_b64)
                    else:
                        return r.content
            except Exception as exc:
                print(f"CF {model} acc#{attempt} err: {exc}")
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
                    words_out: list[tuple[float, float, str]] = []
                    for w in r.json().get("result", {}).get("words", []) or []:
                        txt = str(w.get("word", "")).strip()
                        if txt:
                            words_out.append((float(w.get("start", 0.0)), float(w.get("end", 0.0)), txt))
                    if words_out:
                        return words_out
            except Exception as exc:
                print(f"CF whisper acc#{attempt} err: {exc}")
        return []


def _ffprobe_duration(path: Path) -> float:
    p = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(p.stdout.strip() or "3.0")


async def _synth_and_master_utterance(
    text: str,
    speed: float,
    speaker: str,
    edge_voice_override: str | None,
    raw_path: Path,
    clean_path: Path,
    cf_pool: CloudflarePool,
    audio_file: str | None = None,
) -> tuple[float, list[tuple[float, float, str]]]:
    cf_audio = None
    if audio_file and Path(audio_file).exists():
        raw_path.write_bytes(Path(audio_file).read_bytes())
        print(f"TTS [{speaker}]: Using pre-generated audio {audio_file}")
    else:
        cf_audio = await cf_pool.run_binary("@cf/deepgram/aura-2-en", {"text": text, "speaker": speaker})
    if audio_file and Path(audio_file).exists():
        pass
    elif cf_audio:
        raw_path.write_bytes(cf_audio)
        print(f"TTS [{speaker}]: Aura-2 OK ({len(cf_audio)} bytes)")
    else:
        ev = edge_voice_override or EDGE_VOICE_MAP.get(speaker.lower(), EDGE_VOICE)
        print(f"TTS [{speaker} -> {ev}]: Edge-TTS")
        comm = edge_tts.Communicate(text, ev, rate="+4%")
        buf = bytearray()
        async for ch in comm.stream():
            if ch.get("type") == "audio":
                buf.extend(ch["data"])
        raw_path.write_bytes(bytes(buf))

    # FFmpeg Voice Mastering Chain (-14 LUFS + deesser + EQ + compressor)
    af = (
        f"silenceremove=start_periods=1:start_silence=0.05:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_silence=0.08:start_threshold=-45dB,areverse,atempo={speed:.3f},"
        "highpass=f=85:poles=2,"
        "equalizer=f=250:t=q:w=1.2:g=-3,"
        "equalizer=f=3200:t=q:w=1.0:g=2.5,"
        "deesser=i=0.4:m=0.5:f=0.5:s=o,"
        "acompressor=threshold=0.08:ratio=3:attack=10:release=120:makeup=1.5:knee=2.82843,"
        "loudnorm=I=-14:TP=-1.5:LRA=7,aresample=48000,aformat=channel_layouts=stereo"
    )
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostats", "-y", "-i", str(raw_path), "-af", af, "-c:a", "aac", "-b:a", "192k", str(clean_path)],
        check=True,
    )
    dur = _ffprobe_duration(clean_path)

    # Whisper timestamps on mastered audio
    words = await cf_pool.run_whisper(clean_path.read_bytes())
    if not words:
        toks = text.split()
        step = dur / max(1, len(toks))
        words = [(i * step, (i + 1) * step, t) for i, t in enumerate(toks)]
    return dur, words


def _build_sfx_bank(sfx_dir: Path) -> dict[str, Path]:
    sfx_dir.mkdir(exist_ok=True)
    specs = {
        "sub_hit": ["-f", "lavfi", "-i", "sine=frequency=65:duration=0.35", "-af", "afade=t=in:st=0:d=0.01,afade=t=out:st=0.06:d=0.29"],
        "whoosh_fast": ["-f", "lavfi", "-i", "anoisesrc=c=pink:d=0.32", "-af", "bandpass=f=900:width_type=h:w=800,afade=t=in:st=0:d=0.14,afade=t=out:st=0.14:d=0.18"],
        "ui_click": ["-f", "lavfi", "-i", "sine=frequency=1250:duration=0.045", "-af", "afade=t=out:st=0.005:d=0.04"],
        "mech_key": ["-f", "lavfi", "-i", "anoisesrc=c=white:d=0.035", "-af", "bandpass=f=2400:w=900,afade=t=out:st=0.005:d=0.03"],
        "pop_bubble": ["-f", "lavfi", "-i", "sine=frequency=820:duration=0.065", "-af", "afade=t=in:st=0:d=0.005,afade=t=out:st=0.015:d=0.05"],
        "riser_1s": ["-f", "lavfi", "-i", "anoisesrc=c=pink:d=1.0", "-af", "bandpass=f=600:w=500,afade=t=in:st=0:d=0.95,afade=t=out:st=0.95:d=0.05"],
    }
    bank: dict[str, Path] = {}
    for name, args in specs.items():
        p = sfx_dir / f"{name}.wav"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-nostats", "-y", *args, "-ar", "48000", str(p)], check=True)
        bank[name] = p
    return bank


async def _fetch_clean_bgm(out_bgm: Path, target_dur: float) -> bool:
    try:
        async with httpx.AsyncClient(timeout=20.0, headers={"User-Agent": UA}) as client:
            r = await client.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query", "generator": "search",
                    "gsrsearch": "filetype:audio ambient electronic synth",
                    "gsrnamespace": "6", "gsrlimit": "6",
                    "prop": "imageinfo", "iiprop": "url|extmetadata", "format": "json",
                },
            )
            if r.status_code == 200:
                for p in r.json().get("query", {}).get("pages", {}).values():
                    info = (p.get("imageinfo") or [{}])[0]
                    lic = str(info.get("extmetadata", {}).get("LicenseShortName", {}).get("value", "")).lower()
                    url = info.get("url", "")
                    if url and any(k in lic for k in ("cc0", "public domain", "cc-by-4.0", "cc by 4.0")):
                        aud = await client.get(url)
                        if aud.status_code == 200 and len(aud.content) > 20000:
                            dl = out_bgm.with_suffix(".dl")
                            dl.write_bytes(aud.content)
                            subprocess.run(
                                ["ffmpeg", "-loglevel", "error", "-nostats", "-y", "-stream_loop", "-1", "-i", str(dl), "-t", f"{target_dur:.2f}", "-ar", "48000", "-c:a", "aac", "-b:a", "128k", str(out_bgm)],
                                check=True,
                            )
                            print(f"BGM: Wikimedia ({lic}) OK")
                            return True
    except Exception as exc:
        print(f"BGM Wikimedia fallback: {exc}")

    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-nostats", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=110:duration={target_dur:.2f}",
            "-f", "lavfi", "-i", f"sine=frequency=164.81:duration={target_dur:.2f}",
            "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=shortest,lowpass=f=360[a]",
            "-map", "[a]", "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "128k", str(out_bgm),
        ],
        check=True,
    )
    print("BGM: Clean ambient pad OK")
    return True


def _preblur_image(img_bytes: bytes, tmp_dir: Path, idx: int) -> str:
    raw_jpg = tmp_dir / f"bg_raw_{idx}.jpg"
    blur_jpg = tmp_dir / f"bg_blur_{idx}.jpg"
    raw_jpg.write_bytes(img_bytes)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-nostats", "-y", "-i", str(raw_jpg), "-vf", "scale=720:-1,boxblur=14:2", "-q:v", "4", str(blur_jpg)],
        check=True,
    )
    return base64.b64encode(blur_jpg.read_bytes()).decode("ascii")


async def _capture_repo_screenshot(shot_page: Any, url: str, out_png: Path) -> str:
    if not url:
        return ""
    try:
        await shot_page.set_viewport_size({"width": 1000, "height": 580})
        await shot_page.emulate_media(color_scheme="dark")
        await shot_page.goto(url, wait_until="domcontentloaded", timeout=20000)
        await shot_page.wait_for_timeout(1200)
        await shot_page.screenshot(path=str(out_png))
        if out_png.exists() and out_png.stat().st_size > 5000:
            return base64.b64encode(out_png.read_bytes()).decode("ascii")
    except Exception as exc:
        print(f"Screenshot fallback {url}: {exc}")
    return ""


async def _launch_browser(p: Any) -> Any:
    try:
        return await p.chromium.launch()
    except Exception:
        for cand in (shutil.which("chromium"), shutil.which("chromium-browser"), shutil.which("google-chrome")):
            if cand:
                return await p.chromium.launch(executable_path=cand, args=["--no-sandbox"])
        raise


async def main() -> None:
    script_path = Path(sys.argv[1] if len(sys.argv) > 1 else os.getenv("SCRIPT_PATH", "script.json"))
    cfg = json.loads(script_path.read_text(encoding="utf-8"))
    out_dir = Path("output")
    tmp_dir = Path("tmp_build")
    out_dir.mkdir(exist_ok=True)
    tmp_dir.mkdir(exist_ok=True)

    cf_accounts = _parse_cf_accounts()
    print(f"Loaded {len(cf_accounts)} Cloudflare account(s)")
    cf_pool = CloudflarePool(cf_accounts)
    default_speaker = cfg["audio"].get("voice_speaker", "orion")
    cast = cfg.get("cast", {})

    # 1. Audio-First Synthesis & Mastering per Beat (supports solo & multi-turn dialogue)
    beats_timeline: list[dict[str, Any]] = []
    voice_inputs: list[Path] = []
    voice_delays: list[int] = []
    sfx_events: list[tuple[Path, int, float]] = []
    sfx_bank = _build_sfx_bank(tmp_dir / "sfx")

    cursor_sec = 0.0
    for idx, b in enumerate(cfg["beats"]):
        beat_start = cursor_sec
        chunks: list[dict[str, Any]] = []
        turns_out: list[dict[str, Any]] = []

        voice_cfg = b["voice"]
        if "turns" in voice_cfg and isinstance(voice_cfg["turns"], list):
            for t_idx, turn in enumerate(voice_cfg["turns"]):
                role_id = turn.get("role", "a")
                cast_info = cast.get(role_id, {})
                spk = turn.get("speaker") or cast_info.get("speaker") or default_speaker
                edge_v = turn.get("edge_voice") or cast_info.get("edge_voice")
                spk_name = turn.get("name") or cast_info.get("name") or spk.upper()
                spk_color = turn.get("color") or cast_info.get("color") or "#38BDF8"
                spk_side = turn.get("side") or cast_info.get("side") or ("left" if t_idx % 2 == 0 else "right")

                raw_p = tmp_dir / f"raw_{idx}_{t_idx}.mp3"
                clean_p = tmp_dir / f"clean_{idx}_{t_idx}.m4a"
                dur, words = await _synth_and_master_utterance(
                    turn["text"],
                    float(turn.get("speed", 1.03)),
                    spk,
                    edge_v,
                    raw_p,
                    clean_p,
                    cf_pool,
                    audio_file=turn.get("audio_file"),
                )

                t_start = cursor_sec
                t_pause = float(turn.get("pause_after_ms", 140)) / 1000.0
                t_end = t_start + dur + t_pause

                voice_inputs.append(clean_p)
                voice_delays.append(int(round(t_start * 1000)))

                if "pop_bubble" in sfx_bank:
                    sfx_events.append((sfx_bank["pop_bubble"], max(0, int(round(t_start * 1000))), -16.0))

                for j in range(0, len(words), 3):
                    grp = words[j : j + 3]
                    chunks.append({
                        "start": t_start + grp[0][0],
                        "end": t_start + grp[-1][1] + 0.08,
                        "speaker_name": spk_name,
                        "speaker_color": spk_color,
                        "words": [{"s": t_start + w[0], "e": t_start + w[1], "t": w[2]} for w in grp],
                    })

                turns_out.append({
                    "role": role_id,
                    "name": spk_name,
                    "color": spk_color,
                    "side": spk_side,
                    "text": turn["text"],
                    "start_sec": t_start,
                    "end_sec": t_end,
                })
                cursor_sec = t_end

            beat_pause = float(voice_cfg.get("pause_after_ms", 200)) / 1000.0
            beat_end = cursor_sec + beat_pause
            cursor_sec = beat_end
        else:
            spk = voice_cfg.get("speaker", default_speaker)
            edge_v = voice_cfg.get("edge_voice")
            raw_p = tmp_dir / f"raw_{idx}.mp3"
            clean_p = tmp_dir / f"clean_{idx}.m4a"
            dur, words = await _synth_and_master_utterance(
                voice_cfg["text"],
                float(voice_cfg.get("speed", 1.0)),
                spk,
                edge_v,
                raw_p,
                clean_p,
                cf_pool,
                audio_file=voice_cfg.get("audio_file"),
            )

            pause_sec = float(voice_cfg.get("pause_after_ms", 250)) / 1000.0
            beat_end = beat_start + dur + pause_sec

            voice_inputs.append(clean_p)
            voice_delays.append(int(round(beat_start * 1000)))

            for j in range(0, len(words), 3):
                grp = words[j : j + 3]
                chunks.append({
                    "start": beat_start + grp[0][0],
                    "end": beat_start + grp[-1][1] + 0.08,
                    "words": [{"s": beat_start + w[0], "e": beat_start + w[1], "t": w[2]} for w in grp],
                })
            cursor_sec = beat_end

        for s in b.get("sfx", []):
            cue = s["cue"]
            if cue in sfx_bank:
                off = int(s.get("offset_ms", 0))
                t_ms = int(round((beat_end * 1000 + off) if off < 0 else (beat_start * 1000 + off)))
                sfx_events.append((sfx_bank[cue], max(0, t_ms), float(s.get("gain_db", -12))))

        b_copy = dict(b)
        b_copy["start_sec"] = beat_start
        b_copy["end_sec"] = beat_end
        b_copy["chunks"] = chunks
        if turns_out:
            b_copy["turns"] = turns_out
        beats_timeline.append(b_copy)

    total_dur = cursor_sec

    # 2. Mix Voice + Irregular Pauses + SFX + Sidechain-Ducked BGM
    voice_master = tmp_dir / "voice_master.m4a"
    v_cmd = ["ffmpeg", "-loglevel", "error", "-nostats", "-y"]
    v_fc = []
    for i, vp in enumerate(voice_inputs):
        v_cmd.extend(["-i", str(vp)])
        v_fc.append(f"[{i}:a]adelay={voice_delays[i]}|{voice_delays[i]}[v{i}]")
    for j, (sp, d_ms, gdb) in enumerate(sfx_events):
        v_cmd.extend(["-i", str(sp)])
        si = len(voice_inputs) + j
        v_fc.append(f"[{si}:a]volume={gdb}dB,adelay={d_ms}|{d_ms}[s{j}]")
    all_lbls = "".join(f"[v{i}]" for i in range(len(voice_inputs))) + "".join(f"[s{j}]" for j in range(len(sfx_events)))
    n_tot = len(voice_inputs) + len(sfx_events)
    v_fc.append(f"{all_lbls}amix=inputs={n_tot}:duration=longest:normalize=0,apad=whole_dur={total_dur:.3f}[vout]")
    v_cmd.extend(["-filter_complex", ";".join(v_fc), "-map", "[vout]", "-c:a", "aac", "-b:a", "192k", str(voice_master)])
    subprocess.run(v_cmd, check=True)

    bgm_p = tmp_dir / "bgm_loop.m4a"
    await _fetch_clean_bgm(bgm_p, total_dur + 0.5)
    final_audio = tmp_dir / "final_mix.m4a"
    subprocess.run(
        [
            "ffmpeg", "-loglevel", "error", "-nostats", "-y",
            "-i", str(voice_master), "-i", str(bgm_p),
            "-filter_complex",
            "[1:a]volume=-14dB[bgm];[0:a]asplit=2[sc][vox];"
            "[bgm][sc]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350:knee=2.82843:detection=rms:link=average[ducked_bgm];"
            "[ducked_bgm][vox]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=7,aresample=48000,aformat=channel_layouts=stereo[out]",
            "-map", "[out]", "-t", f"{total_dur:.3f}", "-c:a", "aac", "-b:a", "192k", str(final_audio),
        ],
        check=True,
    )

    # 3. Pre-fetch Screenshots & Pre-blur AI Backgrounds
    async with async_playwright() as p:
        browser = await _launch_browser(p)
        shot_page = await browser.new_page()
        for idx, b in enumerate(beats_timeline):
            pl = b["visual"]["payload"]
            b["shot_b64"] = await _capture_repo_screenshot(shot_page, pl.get("repo_url", ""), tmp_dir / f"shot_{idx}.png")
            bg_bytes = await cf_pool.run_binary("@cf/black-forest-labs/flux-1-schnell", {"prompt": pl.get("bg_prompt", "dark tech minimal"), "steps": 4})
            b["bg_b64"] = _preblur_image(bg_bytes, tmp_dir, idx) if bg_bytes else ""
        await shot_page.close()

        # 4. Deterministic 60fps GSAP Render -> FFmpeg Pipe
        render_page = await browser.new_page(viewport={"width": W, "height": H})
        await render_page.goto(Path("stage.html").resolve().as_uri(), wait_until="load")
        stage_payload = {"meta": cfg["meta"], "total_dur_sec": total_dur, "beats": beats_timeline}
        await render_page.evaluate(f"window.initStage({json.dumps(stage_payload)})")

        total_frames = max(60, int(round(total_dur * FPS)))
        out_name = cfg.get("meta", {}).get("output_filename", "ai_short.mp4")
        final_mp4 = out_dir / out_name
        proc = subprocess.Popen(
            [
                "ffmpeg", "-loglevel", "error", "-nostats", "-y",
                "-f", "image2pipe", "-vcodec", "mjpeg", "-framerate", str(FPS), "-i", "-",
                "-i", str(final_audio),
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-c:a", "copy", "-shortest",
                str(final_mp4),
            ],
            stdin=subprocess.PIPE,
        )
        assert proc.stdin is not None
        try:
            for f in range(total_frames):
                await render_page.evaluate(f"window.seekToFrame({f})")
                jpg = await render_page.screenshot(type="jpeg", quality=92)
                proc.stdin.write(jpg)
        finally:
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("FFmpeg v5.1 pipe failed")

        await browser.close()

    print(f"RENDERED v5.1 GSAP 60fps: {final_mp4} ({final_mp4.stat().st_size} bytes, {total_dur:.2f}s, {total_frames} frames)")


if __name__ == "__main__":
    asyncio.run(main())
