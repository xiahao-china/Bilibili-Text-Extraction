#!/usr/bin/env python3
"""bili2text - 从 B 站下载视频 -> 提取音频(MP3) -> 语音转文字(TXT)

用法:
  python bili2text.py <视频链接> [-o 输出目录] [--model small] [--lang zh]

依赖: yt-dlp, faster-whisper, ffmpeg(系统)
"""
import argparse
import os
import re
import site
import sys

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")  # 国内模型下载镜像
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # 禁用 xet 协议,避免连不上 xethub.hf.co


def ensure_cuda_libs():
    """ctranslate2 需要 CUDA 12 runtime 库(libcublas/cudnn)。
    这些库由 pip 的 nvidia-*-cu12 包提供,但必须出现在 LD_LIBRARY_PATH 中
    动态链接器才能找到。首次运行时设置环境变量并自重启,之后直接放行。"""
    if os.environ.get("_BILI2TEXT_LD_SET"):
        return
    site_pkgs = site.getsitepackages()
    lib_dirs = []
    for sp in site_pkgs:
        for pkg in ("cublas", "cudnn"):
            d = os.path.join(sp, "nvidia", pkg, "lib")
            if os.path.isdir(d):
                lib_dirs.append(d)
    if lib_dirs:
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["_BILI2TEXT_LD_SET"] = "1"
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)] + sys.argv[1:])


ensure_cuda_libs()

from yt_dlp import YoutubeDL


def sanitize_title(title: str) -> str:
    """yt-dlp 输出文件名时已做清洗;这里兜底再清一次,防止目录/文件名异常。"""
    title = re.sub(r'[\\/:*?"<>|]', "_", title).strip()
    return title[:120] or "video"


def download_audio(url: str, outdir: str, quiet: bool = False) -> str:
    """用 yt-dlp 下载 B 站视频并提取为 MP3,返回 mp3 文件路径。"""
    os.makedirs(outdir, exist_ok=True)
    ydl_opts = {
        "outtmpl": os.path.join(outdir, "%(title)s.%(ext)s"),
        "format": "bestaudio/best",
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
        "quiet": quiet,
        "no_warnings": quiet,
        "noplaylist": True,          # 只下当前视频,不整 P 全下
        "concurrent_fragment_downloads": 4,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base = ydl.prepare_filename(info)
        # prepare_filename 拿到的是原格式路径,转 mp3 后扩展名变了
        mp3 = os.path.splitext(base)[0] + ".mp3"
    if not os.path.exists(mp3):
        raise RuntimeError(f"音频提取失败:未找到 {mp3}")
    return mp3


def transcribe(mp3: str, model_size: str, lang: str, timestamps: bool,
               device: str, compute_type: str, quiet: bool = False,
               use_vad: bool = True) -> str:
    """faster-whisper 转写,返回 txt 文件路径。"""
    from faster_whisper import WhisperModel

    if not quiet:
        print(f"[transcribe] 加载模型 {model_size} ({device}/{compute_type}),首次运行会下载模型...")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    if not quiet:
        print(f"[transcribe] 设备确认: {model.model.device}")

    if not quiet:
        print(f"[transcribe] 转写中: {os.path.basename(mp3)}")
    segments, info = model.transcribe(
        mp3,
        language=lang if lang else None,
        vad_filter=use_vad,       # 过滤静音段,提速且减少幻觉
    )

    txt = os.path.splitext(mp3)[0] + ".txt"
    lines = []
    for seg in segments:
        if timestamps:
            ts = format_ts(seg.start)
            lines.append(f"[{ts}] {seg.text.strip()}")
        else:
            lines.append(seg.text.strip())

    with open(txt, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    if not quiet:
        print(f"[transcribe] 完成: {txt}")
    return txt


def format_ts(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = int(seconds % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def main():
    ap = argparse.ArgumentParser(description="B站视频 -> MP3 + 文字稿")
    ap.add_argument("url", help="B 站视频链接(支持 av/BV/短链)")
    ap.add_argument("-o", "--outdir", default="output",
                    help="输出目录(默认 output/)")
    ap.add_argument("--model", default="small",
                    choices=["tiny", "base", "small", "medium"],
                    help="whisper 模型大小(默认 small,2GB 显存推荐)")
    ap.add_argument("--lang", default="zh",
                    help="语言代码,如 zh/en/ja(默认 zh,留空自动检测)")
    ap.add_argument("--device", default="cuda",
                    choices=["cuda", "cpu"],
                    help="推理设备(默认 cuda;显存不够可换 cpu 但慢很多)")
    ap.add_argument("--compute-type", default="int8",
                    choices=["int8", "float16", "float32"],
                    help="量化类型(2GB 显存推荐 int8)")
    ap.add_argument("--no-timestamps", action="store_true",
                    help="输出纯文本,不带时间戳")
    ap.add_argument("--no-vad", action="store_true",
                    help="关闭静音段过滤(音乐/嘈杂场景用;默认开启可提速去幻觉)")
    ap.add_argument("--quiet", action="store_true", help="静默模式")
    args = ap.parse_args()

    try:
        mp3 = download_audio(args.url, args.outdir, quiet=args.quiet)
        if not args.quiet:
            print(f"[done] 音频: {mp3}")
        txt = transcribe(mp3, args.model, args.lang, not args.no_timestamps,
                         args.device, args.compute_type, quiet=args.quiet,
                         use_vad=not args.no_vad)
        if not args.quiet:
            print(f"[done] 文稿: {txt}")
    except KeyboardInterrupt:
        print("\n[abort] 已中断", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"[error] {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
