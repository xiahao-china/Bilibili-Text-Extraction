#!/usr/bin/env python3
"""bili2text - 从 B 站下载视频 -> 提取音频(MP3) -> 语音转文字(TXT)
                或 -> 视频画面文字识别(OCR, 每秒抽帧, 同样出 TXT)

用法:
  python bili2text.py <视频链接> [-o 输出目录] [--model small] [--lang zh]   # 语音转写
  python bili2text.py <视频链接> -o 输出目录 --ocr                              # 画面文字 OCR

依赖: yt-dlp, faster-whisper, paddleocr, ffmpeg(系统)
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


def download_cover(url: str, outdir: str, quiet: bool = False) -> str:
    """用 yt-dlp 只下载视频封面图(不下视频/音频),返回图片路径。

    yt-dlp 原生支持 writethumbnail + skip_download,实测 B 站封面
    为 1600x1000 的 JPG,秒下,无额外依赖。
    """
    import glob

    os.makedirs(outdir, exist_ok=True)
    ydl_opts = {
        "outtmpl": os.path.join(outdir, "%(title)s.%(ext)s"),
        "skip_download": True,      # 不下载视频本体
        "writethumbnail": True,     # 只写封面图
        "quiet": quiet,
        "no_warnings": quiet,
        "noplaylist": True,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        base = os.path.splitext(ydl.prepare_filename(info))[0]
    imgs = [p for p in glob.glob(base + ".*")
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not imgs:
        raise RuntimeError(f"封面下载失败:未找到 {base}.* 图片")
    return imgs[0]


def download_video(url: str, outdir: str, quiet: bool = False) -> str:
    """下载 B 站视频并保留原文件(OCR 用),返回视频文件路径。"""
    os.makedirs(outdir, exist_ok=True)
    ydl_opts = {
        "outtmpl": os.path.join(outdir, "%(title)s.%(ext)s"),
        "format": "bestvideo+bestaudio/best",  # B站常需视音频分离流,yt-dlp 自动 ffmpeg 合并
        "quiet": quiet,
        "no_warnings": quiet,
        "noplaylist": True,
        "concurrent_fragment_downloads": 4,
    }
    with YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video = ydl.prepare_filename(info)
    if not os.path.exists(video):
        raise RuntimeError(f"视频下载失败:未找到 {video}")
    return video


def extract_frames(video: str, tmpdir: str, fps: float = 1.0,
                   max_width: int = 1280) -> list:
    """ffmpeg 每秒抽一帧(等比缩放到 max_width 以内),返回 (时间秒, 帧路径) 列表。"""
    import subprocess
    import glob

    os.makedirs(tmpdir, exist_ok=True)
    pattern = os.path.join(tmpdir, "frame_%04d.jpg")
    # scale 用 min() 防止小视频被放大; -2 保持偶数宽高; 逗号在 filter 语法里必须转义
    vf = f"fps={fps},scale=min({max_width}\\,iw):-2"
    cmd = ["ffmpeg", "-y", "-i", video, "-vf", vf, "-q:v", "2", pattern]
    subprocess.run(cmd, check=True, capture_output=True)

    frames = sorted(glob.glob(os.path.join(tmpdir, "frame_*.jpg")))
    return [(i / fps, p) for i, p in enumerate(frames)]


WATERMARK_RE = re.compile(r"[A-Za-z0-9]+$")


def clean_watermark(texts: list) -> list:
    """剔除 bilibili 角标水印及其 OCR 变体(Lilibili/bilbili/99 等)。

    规则: 纯字母数字短串(<=10 字符,水印特征)直接丢弃;
    中文+字母数字尾巴(如 "小喵粑粑ill")则剥掉尾巴保留中文。
    """
    out = []
    for t in texts:
        if re.fullmatch(r"[A-Za-z0-9]{1,10}", t):
            continue
        t2 = WATERMARK_RE.sub("", t).strip(" |").strip()
        if t2:
            out.append(t2)
    return out


def ocr_video(video: str, outdir: str, fps: float = 1.0, dedup: bool = True,
              lang: str = "ch", model: str = "mobile",
              quiet: bool = False) -> str:
    """对视频逐秒抽帧做 PaddleOCR 识别,输出 *_ocr.txt,返回 txt 路径。

    连续多帧识别文本相同时默认合并(只保留首帧时间),加 --ocr-no-dedup 可逐秒输出。
    """
    import shutil
    import tempfile

    try:
        from paddleocr import PaddleOCR
    except ImportError:
        raise RuntimeError(
            "未安装 paddleocr,请先: .venv/bin/pip install paddlepaddle paddleocr")

    if model == "medium":
        det_name, rec_name = "PP-OCRv6_medium_det", "PP-OCRv6_medium_rec"
    else:
        det_name, rec_name = "PP-OCRv4_mobile_det", "PP-OCRv4_mobile_rec"

    if not quiet:
        print(f"[ocr] 加载 PaddleOCR (lang={lang}, model={model}, CPU),首次运行会下载模型...")
    # 新版参数优先(关掉 doc 预处理提速, enable_mkldnn=False 绕开
    # paddle 3.3 oneDNN 的 ConvertPirAttribute 崩溃 bug); 2.x 用 use_angle_cls
    try:
        ocr = PaddleOCR(lang=lang, text_detection_model_name=det_name,
                        text_recognition_model_name=rec_name,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False, use_textline_orientation=True,
                        enable_mkldnn=False)
    except TypeError:  # 2.x
        ocr = PaddleOCR(lang=lang, use_angle_cls=True)

    tmpdir = tempfile.mkdtemp(prefix="bili2text_ocr_")
    try:
        frames = extract_frames(video, tmpdir, fps=fps)
        if not frames:
            raise RuntimeError("抽帧失败:未生成任何帧")
        if not quiet:
            print(f"[ocr] 共 {len(frames)} 帧,开始识别(CPU 逐帧)...")

        lines = []
        last_text = None
        for sec, fpath in frames:
            try:
                res = ocr.predict(input=fpath)   # 3.x
                texts = clean_watermark(res[0]["rec_texts"]) if res else []
            except (AttributeError, KeyError, TypeError):
                res = ocr.ocr(fpath, cls=True)   # 2.x 兼容
                texts = clean_watermark([line[1][0] for line in (res[0] or [])])
            text = " | ".join(t.strip() for t in texts if t and t.strip())

            if dedup and text == last_text:
                continue
            last_text = text
            if text:
                lines.append((sec, text))

        txt = os.path.splitext(video)[0] + "_ocr.txt"
        with open(txt, "w", encoding="utf-8") as f:
            for sec, text in lines:
                f.write(f"[{format_ts(sec)}] {text}\n")

        if not quiet:
            print(f"[ocr] 完成: {txt} ({len(lines)} 条去重后条目)")
        return txt
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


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
    ap.add_argument("--cover", action="store_true",
                    help="只下载视频封面图(不下视频/音频,不转写)")
    ap.add_argument("--ocr", action="store_true",
                    help="识别视频画面中的文字(逐秒抽帧 PaddleOCR),输出 *_ocr.txt")
    ap.add_argument("--ocr-interval", type=float, default=1.0,
                    help="OCR 抽帧间隔,每多少秒抽一帧(默认 1.0,即一秒一张;设 0.5 则每秒 2 张)")
    ap.add_argument("--ocr-fps", type=float, default=None,
                    help="OCR 抽帧频率,每秒多少帧(默认由 --ocr-interval 决定;两者都设时优先用 fps)")
    ap.add_argument("--ocr-no-dedup", action="store_true",
                    help="OCR 不合并连续相同帧,逐秒输出")
    ap.add_argument("--ocr-lang", default="ch",
                    help="OCR 识别语言(默认 ch,可换 en 等)")
    ap.add_argument("--ocr-model", default="mobile",
                    choices=["mobile", "medium"],
                    help="OCR 模型: mobile(默认,快,PP-OCRv4) / medium(准,慢,PP-OCRv6)")
    ap.add_argument("--quiet", action="store_true", help="静默模式")
    args = ap.parse_args()

    try:
        if args.cover:
            cover = download_cover(args.url, args.outdir, quiet=args.quiet)
            if not args.quiet:
                print(f"[done] 封面: {cover}")
        elif args.ocr:
            video = download_video(args.url, args.outdir, quiet=args.quiet)
            if not args.quiet:
                print(f"[done] 视频: {video}")
            # 间隔秒数 -> fps;显式给了 --ocr-fps 时优先用 fps
            fps = args.ocr_fps if args.ocr_fps is not None else 1.0 / args.ocr_interval
            txt = ocr_video(video, args.outdir, fps=fps,
                            dedup=not args.ocr_no_dedup,
                            lang=args.ocr_lang, model=args.ocr_model,
                            quiet=args.quiet)
        else:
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
