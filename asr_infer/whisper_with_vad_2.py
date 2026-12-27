#!/usr/bin/env python3
"""
Chuyển đổi 1 file media (mp4, mkv, mp3, wav, ...) thành phụ đề .srt bằng Whisper + Silero VAD.

Cách dùng:
    python transcribe_to_srt.py /path/to/video.mp4
    python transcribe_to_srt.py /path/to/audio.mp3 -o /path/to/output.srt
    python transcribe_to_srt.py /path/to/video.mp4 --language korean --model-size large-v2

Pipeline:
    1) Convert input (bất kỳ định dạng ffmpeg đọc được) -> wav mono 16kHz PCM.
    2) Chạy Silero VAD để tìm các đoạn có tiếng nói, gộp thành các "chunk" audio.
    3) Chạy Whisper transcribe trên từng chunk, lọc hallucination.
    4) Map timestamp cục bộ (trong chunk) về timestamp tuyệt đối (trong audio gốc).
    5) Ghi kết quả ra file .srt.
"""

import argparse
import datetime
import json
import os
import shutil
import tempfile
from pathlib import Path

import ffmpeg
import srt
import torch
import whisper
from tqdm import tqdm
from transformers.models.whisper.convert_hf_to_openai import convert_tfms_to_openai_whisper

from silero_vad import load_silero_vad, read_audio, get_speech_timestamps, save_audio, collect_chunks

# ============================================================================
# CONSTANTS (có thể override một số giá trị qua CLI arguments)
# ============================================================================

BASE_DIR = Path(__file__).resolve().parent

# ---- Model ----
DEFAULT_MODEL_SIZE = "large-v2"  # hoặc đường dẫn tới 1 file .pt (model fine-tuned)
DEFAULT_LANGUAGE = None  # None = auto-detect
DEFAULT_TASK = "transcribe"  # "transcribe" (giữ nguyên ngôn ngữ) hoặc "translate" (dịch sang tiếng Anh)
CONVERTED_MODEL_DIR = str(BASE_DIR / "openai_model")
WORK_DIR = str(BASE_DIR / "asr_work_")

# ---- VAD (Silero) ----
VAD_REPO = "snakers4/silero-vad:v4.0"
VAD_MODEL_NAME = "silero_vad"
VAD_SAMPLE_RATE = 16000  # Hz
VAD_THRESHOLD = 0.10          # Recommended: 0.2 - 0.5
VAD_NEG_THRESHOLD = 0.05
CHUNK_THRESHOLD_SEC = 3.0    # Recommended: 3.0 - 6.0
MAX_SPEECH_DURATION_S = 25.0
MIN_SPEECH_DURATION_MS = 50
SPEECH_PAD_MS = 0 # Vì đã tự padding rồi
MIN_SILENCE_AT_MAX_SPEECH_MS = 2000


# Padding thêm vào mỗi đoạn thoại được VAD phát hiện, tính bằng số sample (tại 16kHz)
VAD_PAD_HEAD_SAMPLES = 6400     # ~0.4s đệm trước khi bắt đầu nói
VAD_PAD_TAIL_SAMPLES = 6400    # ~0.4s đệm sau khi kết thúc nói
VAD_SAFETY_MARGIN_SAMPLES = 16  # Chừa lại vài sample cuối để tránh vượt quá độ dài audio
# Thêm constant (đặt cùng chỗ với các constant VAD khác)
MAX_MERGED_CHUNK_DURATION_S = MAX_SPEECH_DURATION_S  # tổng độ dài audio sau khi ghép không vượt quá 30s

# ---- Whisper transcribe options ----
MAX_ATTEMPTS = 2
TRANSCRIPTION_OPTIONS = {
    "verbose": True,
    "compression_ratio_threshold": 2.4,
    "logprob_threshold": -1.0,
    "no_speech_threshold": 0.99,
    "condition_on_previous_text": False,
    "initial_prompt": None,
    "word_timestamps": False,
    "clip_timestamps": "0",
    "hallucination_silence_threshold": 2.0,
}
DECODING_OPTIONS = {
    "temperature": 0.0,
    # "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    "best_of": 2,
    "beam_size": 1,
    "patience": 1,
    "length_penalty": None,
    "prefix": "",
    "suppress_tokens": "-1",
    "suppress_blank": True,
    "without_timestamps": False,
    "max_initial_timestamp": 1.0,
    "fp16": torch.cuda.is_available(),
}

LOGPROB_THRESHOLD = TRANSCRIPTION_OPTIONS["logprob_threshold"]
NO_SPEECH_THRESHOLD = TRANSCRIPTION_OPTIONS["no_speech_threshold"]
COMPRESSION_RATIO_THRESHOLD = TRANSCRIPTION_OPTIONS["compression_ratio_threshold"]

# ---- Hallucination suppression ----
LOGPROB_PENALTY_LOW = 0.15
LOGPROB_PENALTY_HIGH = 0.35

SUPPRESS_PHRASES_LOW = [
    "Thank you", "Thanks for", "ike and ", "Bye.", "Bye!", "Bye bye!",
    "lease sub", "The end.",
    "視聴",
    "감사합니다", "고맙습니다", "안녕", "안녕하세요", "네", "예", "구독", "좋아요",
]
SUPPRESS_PHRASES_HIGH = [
    "ubscribe", "my channel", "the channel", "our channel", "ollow me on",
    "for watching", "hank you for watching", "for your viewing", "r viewing",
    "Amara", "next video", "full video", "ranslation by", "ranslated by",
    "ee you next week",
    "ご視聴", "視聴ありがとうございました",
    "시청해주셔서 감사합니다", "끝까지 시청해주셔서 감사합니다", "구독과 좋아요",
    "구독 좋아요 부탁드립니다", "다음 영상에서 만나요", "봐주셔서 감사합니다",
    "시청 감사합니다", "알림 설정", "댓글 부탁드립니다", "채널에 가입",
    "구독 부탁드립니다", "좋아요 부탁드립니다", "다음에 또 만나요",
]

RETRY_TAIL_HALLUCINATION_MARGIN_SEC = 10.0
SUBTITLE_END_FALLBACK_PADDING_SEC = 0.5

# Các đuôi file coi là "đã là wav" -> không cần convert lại
WAV_EXTENSIONS = {".wav"}


# ============================================================================
# BƯỚC 1: CONVERT INPUT (mp4, mkv, mp3, ...) -> WAV
# ============================================================================

def convert_to_wav(input_path: str, output_wav_path: str = None) -> str:
    """Convert 1 file media bất kỳ (mà ffmpeg đọc được) sang wav mono 16kHz PCM.

    Nếu input đã là .wav thì vẫn convert lại để đảm bảo đúng sample rate/format
    mà VAD + Whisper cần, trừ khi output_wav_path == input_path.
    """
    input_path = str(input_path)
    if not Path(input_path).exists():
        raise FileNotFoundError(f"Không tìm thấy file input: {input_path}")

    if output_wav_path is None:
        output_wav_path = str(Path(tempfile.mkdtemp(prefix="asr_")) / (Path(input_path).stem + ".wav"))

    Path(output_wav_path).parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Converting '{input_path}' -> '{output_wav_path}' ...", flush=True)
    (
        ffmpeg
        .input(input_path)
        .output(
            output_wav_path,
            ar=str(VAD_SAMPLE_RATE),
            ac=1,
            acodec="pcm_s16le",
            map_metadata="-1",
            fflags="+bitexact",
            vn=None,  # bỏ video track nếu input là mp4/mkv,...
        )
        .overwrite_output()
        .run(quiet=not TRANSCRIPTION_OPTIONS["verbose"])
    )
    return output_wav_path


# ============================================================================
# BƯỚC 2: VAD -> chia audio thành các chunk có tiếng nói
# ============================================================================

def _run_vad(wav_path: str, work_dir: str, no_vad=False):
    """Chạy Silero VAD trên file wav (đã ở đúng format 16kHz mono PCM)."""
    print("[2/3] Running VAD...", flush=True)

    # model, utils = torch.hub.load(repo_or_dir=VAD_REPO, model=VAD_MODEL_NAME)
    # (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

    # import inspect

    # print(get_speech_timestamps)
    # print(inspect.signature(get_speech_timestamps))
    # print(inspect.getfile(get_speech_timestamps))
    
    model = load_silero_vad()
    
    wav = read_audio(wav_path, sampling_rate=VAD_SAMPLE_RATE)
    
    if no_vad:
        chunk_samples = int(30 * VAD_SAMPLE_RATE)
        total_samples = wav.shape[0]
        timestamps = []
        start = 0
        while start < total_samples:
            end = min(start + chunk_samples, total_samples)
            timestamps.append({"start": start, "end": end})
            start = end
    else:
        timestamps = get_speech_timestamps(
            wav, 
            model, 
            sampling_rate=VAD_SAMPLE_RATE, 
            threshold=VAD_THRESHOLD,
            neg_threshold=VAD_NEG_THRESHOLD,
            speech_pad_ms=SPEECH_PAD_MS,
            min_speech_duration_ms=MIN_SPEECH_DURATION_MS,
            max_speech_duration_s=MAX_SPEECH_DURATION_S
        )

    # # print(timestamps, flush=True)
    # for idx, iter in enumerate(timestamps):
    #     # convert from frequency to time (hh-mm-ss) for each segment
    #     start = datetime.timedelta(seconds=iter["start"] / VAD_SAMPLE_RATE)
    #     end = datetime.timedelta(seconds=iter["end"] / VAD_SAMPLE_RATE)
        
    #     print(f"Segment {idx}: start={start}, end={end}", flush=True)
    #     # iter["start"] = int(iter["start"].total_seconds())
    #     # iter["end"] = int(iter["end"].total_seconds())

    # # if TRANSCRIPTION_OPTIONS["verbose"]:
    # #     timestamps_sec = get_speech_timestamps(
    # #         wav, model, sampling_rate=VAD_SAMPLE_RATE, threshold=VAD_THRESHOLD, return_seconds=True,
    # #         max_speech_duration_s=MAX_SPEECH_DURATION_S
    # #     )
    # #     print(timestamps_sec, flush=True)

    return wav, timestamps, save_audio, collect_chunks

def _pad_and_merge_speech_segments(timestamps, wav_length):
    """Thêm padding vào mỗi đoạn thoại, loại bỏ overlap, rồi gộp thành các nhóm chunk
    dựa trên khoảng lặng giữa các đoạn (chunk_threshold) và giới hạn tổng độ dài
    mỗi chunk sau khi ghép (MAX_MERGED_CHUNK_DURATION_S)."""
    for i in range(len(timestamps)):
        timestamps[i]["start"] = max(0, timestamps[i]["start"] - VAD_PAD_HEAD_SAMPLES)
        timestamps[i]["end"] = min(
            wav_length - VAD_SAFETY_MARGIN_SAMPLES, timestamps[i]["end"] + VAD_PAD_TAIL_SAMPLES
        )
        if i > 0 and timestamps[i]["start"] < timestamps[i - 1]["end"]:
            timestamps[i]["start"] = timestamps[i - 1]["end"]  # Loại bỏ overlap

    chunk_threshold_samples = CHUNK_THRESHOLD_SEC * VAD_SAMPLE_RATE
    max_chunk_duration_samples = MAX_MERGED_CHUNK_DURATION_S * VAD_SAMPLE_RATE

    grouped = [[]]
    group_duration_samples = 0  # tổng độ dài thực (speech-only) của nhóm hiện tại

    for i in range(len(timestamps)):
        seg_duration = timestamps[i]["end"] - timestamps[i]["start"]

        start_new_group = False
        if i > 0 and timestamps[i]["start"] > timestamps[i - 1]["end"] + chunk_threshold_samples:
            start_new_group = True
        # Nếu thêm segment này vào sẽ vượt quá 30s -> tách nhóm mới
        if grouped[-1] and group_duration_samples + seg_duration > max_chunk_duration_samples:
            start_new_group = True

        if start_new_group:
            grouped.append([])
            group_duration_samples = 0

        grouped[-1].append(timestamps[i])
        group_duration_samples += seg_duration

    # Nếu VAD không phát hiện tiếng nói nào -> grouped = [[]]
    if len(grouped) == 1 and len(grouped[0]) == 0:
        return []
    
    return grouped


def _save_chunks_and_compute_offsets(grouped_segments, wav, save_audio, collect_chunks, chunks_dir):
    """Lưu mỗi nhóm chunk thành 1 file wav riêng, và tính offset thời gian (giây)
    cho từng đoạn thoại bên trong nhóm để map lại về audio gốc."""
    os.makedirs(chunks_dir, exist_ok=True)

    for i in range(len(grouped_segments)):
        save_audio(
            f"{chunks_dir}/{i}.wav",
            collect_chunks(grouped_segments[i], wav),
            sampling_rate=VAD_SAMPLE_RATE,
        )

    for i in range(len(grouped_segments)):
        time = 0.0
        offset = 0.0
        for j in range(len(grouped_segments[i])):
            grouped_segments[i][j]["start"] /= VAD_SAMPLE_RATE
            grouped_segments[i][j]["end"] /= VAD_SAMPLE_RATE
            grouped_segments[i][j]["chunk_start"] = time
            time += grouped_segments[i][j]["end"] - grouped_segments[i][j]["start"]
            grouped_segments[i][j]["chunk_end"] = time
            if j == 0:
                offset += grouped_segments[i][j]["start"]
            else:
                offset += grouped_segments[i][j]["start"] - grouped_segments[i][j - 1]["end"]
            grouped_segments[i][j]["offset"] = offset

    return grouped_segments


# ============================================================================
# BƯỚC 3: TRANSCRIBE từng chunk bằng Whisper + lọc hallucination
# ============================================================================

def _apply_hallucination_penalty(segment):
    """Giảm avg_logprob của segment nếu chứa các cụm từ hay bị hallucinate
    (lời chào, quảng cáo kênh, credit dịch, ...)."""
    for phrase in SUPPRESS_PHRASES_LOW:
        if phrase in segment["text"]:
            segment["avg_logprob"] -= LOGPROB_PENALTY_LOW
    for phrase in SUPPRESS_PHRASES_HIGH:
        if phrase in segment["text"]:
            segment["avg_logprob"] -= LOGPROB_PENALTY_HIGH
    return segment


def _transcribe_chunk_with_retry(model_asr, chunk_index, chunk_group, chunks_dir):
    """Chạy Whisper trên 1 chunk audio, thử lại tối đa MAX_ATTEMPTS lần nếu phát hiện
    hallucination nghiêm trọng ở cuối đoạn."""
    result = None
    for attempt in range(MAX_ATTEMPTS):
        result = model_asr.transcribe(
            f"{chunks_dir}/{chunk_index}.wav",
            **TRANSCRIPTION_OPTIONS,
            **DECODING_OPTIONS,
        )

        no_segments = len(result["segments"]) == 0
        last_segment_ok = (
            not no_segments
            and result["segments"][-1]["end"]
            < chunk_group[-1]["chunk_end"] + RETRY_TAIL_HALLUCINATION_MARGIN_SEC
        )
        if no_segments or last_segment_ok:
            break
        elif attempt + 1 < MAX_ATTEMPTS:
            print(f"Retrying chunk {chunk_index}...")
    return result


def _segments_to_subtitles(chunk_group, segments, subs, sub_index):
    """Chuyển các segment Whisper thành đối tượng srt.Subtitle, lọc hallucination,
    và map timestamp cục bộ (trong chunk) về timestamp tuyệt đối (trong audio gốc)."""
    for r in segments:
        if r["start"] > chunk_group[-1]["chunk_end"]:
            continue

        r = _apply_hallucination_penalty(r)

        if (
            r["avg_logprob"] < LOGPROB_THRESHOLD
            or r["no_speech_prob"] > NO_SPEECH_THRESHOLD
            or r["compression_ratio"] > COMPRESSION_RATIO_THRESHOLD
        ):
            continue

        start = r["start"] + chunk_group[0]["offset"]
        for seg in chunk_group:
            if seg["chunk_start"] <= r["start"] <= seg["chunk_end"]:
                start = r["start"] + seg["offset"]
                break

        if len(subs) > 0:
            last_end = datetime.timedelta.total_seconds(subs[-1].end)
            if last_end > start:
                subs[-1].end = datetime.timedelta(seconds=start)

        end = chunk_group[-1]["end"] + SUBTITLE_END_FALLBACK_PADDING_SEC
        for seg in chunk_group:
            if seg["chunk_start"] <= r["end"] <= seg["chunk_end"]:
                end = r["end"] + seg["offset"]
                break

        subs.append(
            srt.Subtitle(
                index=sub_index,
                start=datetime.timedelta(seconds=start),
                end=datetime.timedelta(seconds=end),
                content=r["text"].strip(),
            )
        )
        sub_index += 1

    return subs, sub_index


# ============================================================================
# PIPELINE CHÍNH: input (mp4/wav/...) -> wav -> srt
# ============================================================================

def transcribe_to_srt(
    input_path: str,
    output_srt_path: str = None,
    model_asr=None,
    keep_wav: bool = False,
    keep_chunks: bool = False,
    debug: bool = False,
    no_vad: bool = False
) -> str:
    """Nhận vào đường dẫn 1 file audio/video (mp4, mkv, mp3, wav, ...),
    convert sang wav, chạy VAD + Whisper, và ghi ra file .srt.

    Trả về đường dẫn file .srt đã tạo.
    """
    input_path = Path(input_path)
    if output_srt_path is None:
        output_srt_path = str(input_path.with_suffix(".srt"))

    # work_dir = tempfile.mkdtemp(prefix="asr_work_")
    
    work_dir = WORK_DIR
    os.makedirs(work_dir, exist_ok=True)
    chunks_dir = os.path.join(work_dir, "vad_chunks")

    try:
        # 1) Convert -> wav
        if input_path.suffix.lower() in WAV_EXTENSIONS:
            wav_path = str(input_path)
        else:
            wav_path = convert_to_wav(str(input_path), os.path.join(work_dir, "audio.wav"))

        # 2) VAD -> chia thành các chunk có tiếng nói
        wav, timestamps, save_audio, collect_chunks = _run_vad(wav_path, work_dir, no_vad=no_vad)
        grouped_segments = _pad_and_merge_speech_segments(timestamps, wav.shape[0])

        if not grouped_segments:
            print("Không phát hiện tiếng nói nào trong audio. Tạo file srt trống.")
            Path(output_srt_path).write_text("", encoding="utf8")
            return output_srt_path

        # if not no_vad:
        #     wav, timestamps, save_audio, collect_chunks = _run_vad(wav_path, work_dir)
        #     grouped_segments = _pad_and_merge_speech_segments(timestamps, wav.shape[0])

        #     if not grouped_segments:
        #         print("Không phát hiện tiếng nói nào trong audio. Tạo file srt trống.")
        #         Path(output_srt_path).write_text("", encoding="utf8")
        #         return output_srt_path
        # else:
        #     # Không dùng VAD -> coi cả audio là 1 group duy nhất
        #     wav, save_audio, collect_chunks = _load_audio(wav_path)
        #     grouped_segments = [{"start": 0, "end": wav.shape[0]}]
            
        grouped_segments = _save_chunks_and_compute_offsets(
            grouped_segments, wav, save_audio, collect_chunks, chunks_dir
        )

        # 3) Transcribe từng chunk
        # Lưu start và end time của group lại vào json tương ứng
        json_path = output_srt_path.replace(".srt", ".json")
        with open(json_path, "w", encoding="utf8") as f:
            json.dump(grouped_segments, f, ensure_ascii=False, indent=2)
        # return 
            
        subs = []
        sub_index = 1
        print("[3/3] Transcribing chunks with Whisper...", flush=True)
        for i in tqdm(range(len(grouped_segments))):
            result = _transcribe_chunk_with_retry(model_asr, i, grouped_segments[i], chunks_dir)
            subs, sub_index = _segments_to_subtitles(grouped_segments[i], result["segments"], subs, sub_index)

            if debug:
                start = grouped_segments[i][0]["chunk_start"]
                end = grouped_segments[i][-1]["chunk_end"]
                print(f"Transcribe group {i}: {start} -> {end}", flush=True)
                print(result, flush=True)
                print("\n", flush=True)
        
        # 4) Ghi ra file srt
        Path(output_srt_path).parent.mkdir(parents=True, exist_ok=True)
        srt_content = srt.compose(subs)
        with open(output_srt_path, "w", encoding="utf8") as f:
            f.write(srt_content)

        print(f"Đã tạo phụ đề: {output_srt_path}")
        return output_srt_path

    finally:
        if not keep_chunks and os.path.exists(chunks_dir):
            shutil.rmtree(chunks_dir, ignore_errors=True)
        if not keep_wav and os.path.exists(work_dir):
            shutil.rmtree(work_dir, ignore_errors=True)


# ============================================================================
# LOAD MODEL
# ============================================================================

def load_whisper_model(model_size_or_path: str):
    """model_size_or_path có thể là tên model chuẩn của Whisper
    ("large-v2", "medium", ...) hoặc đường dẫn tới 1 checkpoint (thư mục
    HuggingFace hoặc file .pt) tự train."""

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}", flush=True)

    if not model_size_or_path.endswith(".pt"):
        os.makedirs(CONVERTED_MODEL_DIR, exist_ok=True)

        # Lấy tên model = phần cuối cùng của đường dẫn
        model_name = os.path.basename(model_size_or_path.rstrip("/").rstrip("\\"))
        pt_path = os.path.join(CONVERTED_MODEL_DIR, model_name + ".pt")

        print(f"'{model_size_or_path}' không phải .pt, đang convert...", flush=True)
        convert_tfms_to_openai_whisper(model_size_or_path, pt_path)

        model_size_or_path = pt_path

    print(f"Loading Whisper model: {model_size_or_path} ...", flush=True)
    return whisper.load_model(model_size_or_path, device=device)

# ============================================================================
# CLI
# ============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert audio/video (mp4, mkv, mp3, wav, ...) thành phụ đề .srt bằng Whisper + VAD."
    )
    parser.add_argument("input", help="Đường dẫn file audio/video đầu vào (mp4, mkv, mp3, wav, ...)")
    parser.add_argument("-o", "--output", default=None, help="Đường dẫn file .srt đầu ra (mặc định: cùng tên, cùng thư mục với input)")
    parser.add_argument("--model-size", default=DEFAULT_MODEL_SIZE, help="Tên model Whisper (large-v2, medium, ...) hoặc đường dẫn checkpoint .pt")
    parser.add_argument("--language", default=DEFAULT_LANGUAGE, help="Ngôn ngữ audio, ví dụ: korean, english, vietnamese. Bỏ trống để tự nhận diện")
    parser.add_argument("--task", default=DEFAULT_TASK, choices=["transcribe", "translate"], help="'transcribe' giữ nguyên ngôn ngữ, 'translate' dịch sang tiếng Anh")
    parser.add_argument("--vad-threshold", type=float, default=VAD_THRESHOLD, help="Ngưỡng phát hiện tiếng nói của VAD (0.2 - 0.5)")
    parser.add_argument("--no-vad", action="store_true", help="Bỏ qua VAD, chạy Whisper trực tiếp trên toàn bộ audio (không chia chunk)")
    parser.add_argument("--keep-wav", action="store_true", help="Giữ lại file wav trung gian (không xoá sau khi chạy xong)")
    parser.add_argument("--debug", action="store_true", help="In chi tiết quá trình xử lý VAD (số đoạn phát hiện, timestamp, padding, merge...)")
    return parser.parse_args()


def main():
    args = parse_args()

    global VAD_THRESHOLD
    VAD_THRESHOLD = args.vad_threshold

    DECODING_OPTIONS["task"] = args.task
    DECODING_OPTIONS["language"] = args.language

    # print("marin")
    # return 

    model_asr = load_whisper_model(args.model_size)

    transcribe_to_srt(
        input_path=args.input,
        output_srt_path=args.output,
        model_asr=model_asr,
        keep_wav=args.keep_wav,
        debug=args.debug,
        no_vad=args.no_vad
    )


if __name__ == "__main__":
    main()