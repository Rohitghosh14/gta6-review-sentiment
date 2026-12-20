"""Assemble docs/demo/demo.mp4, demo.srt, and poster.jpg from Playwright video and Gemini TTS WAVs."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_OUT_DIR = REPO_ROOT / "docs" / "demo"
SCRATCH_ROOT = Path(
    r"C:\Users\rohit\.gemini\antigravity\brain\421787ec-050d-4e32-862d-7103309c2d5f\scratch"
)
MANIFEST_PATH = SCRATCH_ROOT / "demo_video" / "recording_manifest.json"
FRAMES_DIR = SCRATCH_ROOT / "demo_frames"


def _find_ffmpeg_pair() -> tuple[Path, Path]:
    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if ffmpeg_bin and ffprobe_bin:
        return Path(ffmpeg_bin), Path(ffprobe_bin)

    winget_root = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    for candidate in sorted(winget_root.glob("Gyan.FFmpeg*/*/bin/ffmpeg.exe")):
        probe = candidate.with_name("ffprobe.exe")
        if probe.is_file():
            return candidate, probe
    raise FileNotFoundError("Could not locate ffmpeg.exe and ffprobe.exe on PATH or under WinGet.")


def _srt_ts(seconds: float) -> str:
    ms_total = max(0, round(seconds * 1000))
    hrs = ms_total // 3_600_000
    mins = (ms_total % 3_600_000) // 60_000
    secs = (ms_total % 60_000) // 1000
    ms = ms_total % 1000
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


def _write_srt(path: Path, timeline: list[dict], captions: dict[str, str]) -> None:
    lines: list[str] = []
    for idx, entry in enumerate(timeline, start=1):
        start = float(entry["audio_start_s"])
        end = start + float(entry["audio_dur_s"])
        lines.append(str(idx))
        lines.append(f"{_srt_ts(start)} --> {_srt_ts(end)}")
        lines.append(captions[entry["id"]])
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ffmpeg_exe, ffprobe_exe = _find_ffmpeg_pair()
    DEMO_OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    raw_video = Path(manifest["raw_video_path"])
    raw_timeline = manifest["timeline"]
    segments = {s["id"]: s for s in manifest["segments"]}
    trim_head_s = min(1.0, max(0.0, float(raw_timeline[0]["audio_start_s"]) - 0.3))
    timeline = [
        {
            "id": e["id"],
            "audio_start_s": round(float(e["audio_start_s"]) - trim_head_s, 3),
            "audio_dur_s": float(e["audio_dur_s"]),
        }
        for e in raw_timeline
    ]
    total_dur = min(129.9, round(float(manifest["total_duration_s"]) - trim_head_s, 3))

    srt_path = DEMO_OUT_DIR / "demo.srt"
    captions = {k: v["caption"] for k, v in segments.items()}
    _write_srt(srt_path, timeline, captions)

    # Mix all 5 voice segments at exact recorded visual cue offsets and normalize to -16 LUFS
    mixed_audio = SCRATCH_ROOT / "demo_audio" / "narration_mix.wav"
    cmd_audio = [str(ffmpeg_exe), "-y"]
    filter_parts: list[str] = []
    mix_inputs: list[str] = []
    for idx, entry in enumerate(timeline):
        wav = segments[entry["id"]]["wav_path"]
        delay_ms = max(0, round(float(entry["audio_start_s"]) * 1000))
        cmd_audio.extend(["-i", wav])
        filter_parts.append(f"[{idx}:a]adelay={delay_ms}|{delay_ms},apad[a{idx}]")
        mix_inputs.append(f"[a{idx}]")

    filter_parts.append(
        f"{''.join(mix_inputs)}amix=inputs={len(timeline)}:normalize=0,"
        f"atrim=0:{total_dur:.3f},"
        f"loudnorm=I=-16:TP=-1.5:LRA=11[aout]"
    )
    cmd_audio.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[aout]",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(mixed_audio),
        ]
    )
    subprocess.run(cmd_audio, check=True)

    # Burn crisp subtitles from docs/demo/demo.srt (run inside DEMO_OUT_DIR so FFmpeg filter path stays relative)
    demo_mp4 = DEMO_OUT_DIR / "demo.mp4"
    sub_style = (
        "FontName=IBM Plex Sans,FontSize=10,PrimaryColour=&H00F5EDF4,"
        "OutlineColour=&H33130E19,BorderStyle=3,Outline=5,Shadow=0,MarginV=14"
    )
    cmd_video = [
        str(ffmpeg_exe),
        "-y",
        "-ss",
        f"{trim_head_s:.3f}",
        "-i",
        str(raw_video),
        "-i",
        str(mixed_audio),
        "-t",
        f"{total_dur:.3f}",
        "-vf",
        f"fps=30,scale=1920:1080:flags=lanczos,subtitles=demo.srt:force_style='{sub_style}'",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-movflags",
        "+faststart",
        "-shortest",
        str(demo_mp4),
    ]
    subprocess.run(cmd_video, check=True, cwd=str(DEMO_OUT_DIR))

    # Extract clean caption-free poster frame of the live Sentiment analyser from raw video
    poster_path = DEMO_OUT_DIR / "poster.jpg"
    poster_ts = trim_head_s + min(total_dur - 2.0, float(timeline[2]["audio_start_s"]) + 4.0)
    subprocess.run(
        [
            str(ffmpeg_exe),
            "-y",
            "-ss",
            f"{poster_ts:.2f}",
            "-i",
            str(raw_video),
            "-vf",
            "scale=1920:1080:flags=lanczos",
            "-vframes",
            "1",
            "-q:v",
            "2",
            str(poster_path),
        ],
        check=True,
    )

    for idx, entry in enumerate(timeline, start=1):
        ts = float(entry["audio_start_s"]) + min(3.0, float(entry["audio_dur_s"]) * 0.4)
        frame_out = FRAMES_DIR / f"check_seg{idx}_{ts:.0f}s.jpg"
        subprocess.run(
            [
                str(ffmpeg_exe),
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(demo_mp4),
                "-vframes",
                "1",
                "-q:v",
                "3",
                str(frame_out),
            ],
            check=True,
        )

    probe = subprocess.run(
        [
            str(ffprobe_exe),
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_name,width,height,r_frame_rate,sample_rate",
            "-of",
            "json",
            str(demo_mp4),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print("FFPROBE OUTPUT:", probe.stdout)

    vol = subprocess.run(
        [
            str(ffmpeg_exe),
            "-i",
            str(demo_mp4),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "NUL",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in vol.stderr.splitlines():
        if "max_volume" in line or "mean_volume" in line:
            print("AUDIO STATS:", line.strip())

    size_mb = demo_mp4.stat().st_size / (1024 * 1024)
    print(f"Built {demo_mp4} ({size_mb:.2f} MB), {srt_path}, {poster_path}")


if __name__ == "__main__":
    main()
