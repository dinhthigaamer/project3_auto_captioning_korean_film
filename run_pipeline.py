import os
import subprocess
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def load_env_file(env_path: Path):
    """Load simple KEY=VALUE pairs from a .env file without overriding existing env vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env_file(BASE_DIR / ".env")


def run_in_env(env_python, script, args):
    cmd = [env_python, script] + args
    # result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    result = subprocess.run(cmd, text=True, check=True)
    # return result.stdout


WHISPER_PY = os.getenv("WHISPER_PY", str(BASE_DIR / "asr_infer" / "whisper_vad" / "bin" / "python3"))
NMT_PY = os.getenv("NMT_PY", str(BASE_DIR / "nmt_env" / "bin" / "python3"))
ASR_SCRIPT = str(BASE_DIR / "asr_infer" / "whisper_with_vad_2.py")
NMT_SCRIPT = str(BASE_DIR / "nmt" / "translate_srt_scene_1.py")

def transcribe_and_translate(audio_path: str, srt_output: str = None, translated_srt_output: str = None):
    """
    audio_path: đường dẫn tới file audio đầu vào (bắt buộc)
    srt_output: đường dẫn file .srt xuất ra sau ASR (không bắt buộc)
    translated_srt_output: đường dẫn file .srt sau khi dịch (không bắt buộc)
    """

    print(audio_path)
    print(srt_output)
    print(translated_srt_output)
    
    # Bước 1: ASR
    asr_args = [
        audio_path,
        "--model-size","openai/whisper-large-v2",
        "--language", "ko", 
    ]
    if srt_output:
        asr_args += ["--output", srt_output]

    # debug mode
    asr_args.append("--debug")
    asr_args.append("--no-vad")
    # asr_args.append("--keep-wav")
        
    output_asr = run_in_env(
        WHISPER_PY, 
        ASR_SCRIPT, 
        asr_args
    )
    
    print(output_asr)

    # Bước 2: NMT
    nmt_args = ["--audio-file", audio_path]
    if srt_output:
        nmt_args += ["--srt-file", srt_output]
    if translated_srt_output:
        nmt_args += ["--output-file", translated_srt_output]

    output_nmt = run_in_env(
        NMT_PY, 
        NMT_SCRIPT, 
        nmt_args
    )
    print(output_nmt)

    return srt_output, translated_srt_output


def parse_args():
    parser = argparse.ArgumentParser(description="ASR + dịch phụ đề")
    parser.add_argument("--audio", required=True, help="Đường dẫn file audio đầu vào")
    parser.add_argument("--srt-output", default=None, help="Đường dẫn file .srt sau ASR (không bắt buộc)")
    parser.add_argument("--translated-srt-output", default=None, help="Đường dẫn file .srt sau dịch (không bắt buộc)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    transcribe_and_translate(
        audio_path=args.audio,
        srt_output=args.srt_output,
        translated_srt_output=args.translated_srt_output,
    )