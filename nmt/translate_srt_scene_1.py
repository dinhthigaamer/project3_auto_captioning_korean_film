#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
import sys
import shutil
import subprocess
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import numpy as np
from tqdm import tqdm
import sacrebleu


# Mẫu prompt (khuôn mẫu lệnh) khớp với giai đoạn huấn luyện
ALPACA_PROMPT = """

### System:
{system}

### Instruction:
{instruction}

### Input:
{input}

### Response:
"""

# System prompt (câu lệnh hệ thống) phân biệt phong cách cổ trang và hiện đại
# SYSTEM_PROMPT_EN_HISTORICAL = (
#     "You are a professional translator. Translate the provided Korean text into Vietnamese. "
#     "The content is a historical/costume drama (cổ trang), so use a period-appropriate Vietnamese register: "
#     "more formal and classical wording, suitable honorifics and forms of address, and avoid modern slang. "
#     "Output only the Vietnamese translation."
# )

# SYSTEM_PROMPT_EN_MODERN = (
#     "You are a professional translator. Translate the provided Korean text into Vietnamese. "
#     "The content is modern/contemporary (hiện đại) drama, so use natural contemporary Vietnamese wording. "
#     "Output only the Vietnamese translation."
# )

SYSTEM_PROMPT_EN_HISTORICAL = (
    "You are a professional translator. Translate the provided Korean text into Vietnamese. "
    "The content is a historical/costume drama (cổ trang), so use a period-appropriate Vietnamese register: "
    "more formal and classical wording, suitable honorifics and forms of address, and avoid modern slang. "
    "The input may contain multiple sentences grouped together for context. Each sentence is separated by two consecutive spaces. "
    "Use the surrounding context only to improve translation quality. "
    "Translate each input sentence into exactly one corresponding Vietnamese sentence, preserving the original order. "
    "Do not merge, split, reorder, or omit any sentences. "
    "Preserve the sentence boundaries by separating each translated sentence with exactly two consecutive spaces. "
    "Output only the Vietnamese translation."
)

SYSTEM_PROMPT_EN_MODERN = (
    "You are a professional translator. Translate the provided Korean text into Vietnamese. "
    "The content is modern/contemporary (hiện đại) drama, so use natural contemporary Vietnamese wording. "
    "The input may contain multiple sentences grouped together for context. Each sentence is separated by two consecutive spaces. "
    "Use the surrounding context only to improve translation quality. "
    "Translate each input sentence into exactly one corresponding Vietnamese sentence, preserving the original order. "
    "Do not merge, split, reorder, or omit any sentences. "
    "Preserve the sentence boundaries by separating each translated sentence with exactly two consecutive spaces. "
    "Output only the Vietnamese translation."
)

MAX_SEQ_LENGTH = 8192


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent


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


load_env_file(ROOT_DIR / ".env")

# ==================== SceneSeg / SCRL Auto Pipeline Config ====================
LGSS_REPO = os.getenv("LGSS_REPO", str(BASE_DIR / "SceneSeg"))
SCRL_REPO = os.getenv("SCRL_REPO", str(BASE_DIR / "SceneSegmentation-SCRL"))
SCRL_SCENE_PATH = os.path.join(SCRL_REPO, "SceneSeg")

# Nơi lưu trung gian cho từng phim:
#   data/scenes/<movie>/shot/shot_txt/<movie>.txt
#   data/scenes/<movie>/shot/embeddings/test.pkl
SCENE_DATA_ROOT = os.getenv("SCENE_DATA_ROOT", str(BASE_DIR / "data" / "scenes_infer"))

# Checkpoint encoder SCRL dùng để tạo embedding từ keyframe/shot image.
SCRL_ENCODER_CKPT = os.getenv(
    "SCRL_ENCODER_CKPT",
    os.path.join(SCRL_REPO, "SceneSeg", "output", "checkpoint_0099.pth.tar"),
)

# Checkpoint SceneSeg BiLSTM đúng của SCRL.
SCRL_SEG_CKPT = os.getenv(
    "SCRL_SEG_CKPT",
    os.path.join(SCRL_REPO, "SceneSeg", "output", "checkpoints", "model_best.pth.tar"),
)

PYTHON_BIN = sys.executable

# Lệnh chạy LGSS shot detection.
# Các biến được hỗ trợ: {video_path}, {movie_name}, {movie_root}, {shot_dir}, {shot_txt_dir}

# LGSS_SHOT_CMD_TEMPLATE = (
#     f"{PYTHON_BIN} pre/ShotDetection/shotdetect.py "
#     "--video_path {video_path} "
#     "--save_data_root_path {movie_root} "
#     "--save_keyf --save_keyf_txt "
#     "--force"
# )

LGSS_SHOT_CMD_TEMPLATE = (
    f'"{PYTHON_BIN}" pre/ShotDetection/shotdetect.py '
    '--video_path "{video_path}" '
    '--save_data_root_path "{movie_root}" '
    '--save_keyf --save_keyf_txt '
)

# Lệnh tạo embedding của SCRL. Các biến: {encoder_ckpt}, {shot_img_path}, {movie_name}, {movie_root}, {shot_dir}

# SCRL_EXTRACT_CMD_TEMPLATE = (
#     f"{PYTHON_BIN} extract_embeddings.py "
#     "--model_path {encoder_ckpt} "
#     "--shot_info_path {shot_info_path} "
#     "--shot_img_path {shot_img_parent} "
#     "--Type test "
#     "--save_dir {shot_dir}/embeddings "
#     "--gpu-id 0"
# )

SCRL_EXTRACT_CMD_TEMPLATE = (
    f'"{PYTHON_BIN}" extract_embeddings.py '
    '"{encoder_ckpt}" '
    '--shot_info_path "{shot_info_path}" '
    '--shot_img_path "{shot_img_parent}" '
    '--Type test '
    '--save_dir "{shot_dir}/embeddings" '
    '--gpu-id 0'
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ==================== Auto Tag Helpers ====================
import json

def _normalize_tags_value(tags_value):
    """Chuẩn hóa giá trị tags để dễ dàng so sánh."""
    if tags_value is None:
        return ""
    if isinstance(tags_value, str):
        return tags_value.strip()
    if isinstance(tags_value, (list, tuple, set)):
        return " ".join(str(x) for x in tags_value if x is not None).strip()
    if isinstance(tags_value, dict):
        return " ".join(f"{k}:{v}" for k, v in tags_value.items()).strip()
    return str(tags_value).strip()

def _normalize_movie_key(value: str) -> str:
    """Chuẩn hóa khóa tên phim từ dictionary để khớp dữ liệu."""
    if value is None:
        return ""
    value = str(value)
    value = Path(value).stem
    for suffix in ["_zh", "_vi", "_asr", "_pred", "_corrected"]:
        if value.endswith(suffix):
            value = value[: -len(suffix)]
    return value.strip().lower()

def load_movie_tags(dataset_json: Optional[str]) -> Dict[str, str]:
    """Tải và parse file json chứa thông tin bộ dataset (phân loại cổ trang/hiện đại)."""
    """Load movie_name/stem -> tags from dataset JSON. Safe for external movies."""
    if not dataset_json:
        return {}
    path = Path(dataset_json)
    if not path.exists():
        print(f"[WARN] Dataset JSON not found: {path}. Auto tags disabled.")
        return {}

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to load dataset JSON {path}: {e}. Auto tags disabled.")
        return {}

    movie2tags: Dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict):
            continue

        tags = _normalize_tags_value(item.get("tags", ""))
        if not tags:
            continue

        candidates = []
        for key in ["movie_name", "movie", "film_name", "video_name", "id", "utt_id"]:
            v = item.get(key)
            if v:
                candidates.append(v)

        # Đồng thời suy luận tên phim từ các trường có dạng đường dẫn
        for key in ["audio", "audio_path", "path", "srt", "srt_path", "video", "video_path"]:
            v = item.get(key)
            if v:
                candidates.append(Path(str(v)).stem)

        for c in candidates:
            k = _normalize_movie_key(str(c))
            if k:
                movie2tags[k] = tags

    print(f"[INFO] Loaded tags for {len(movie2tags)} movie key(s) from {path}")
    return movie2tags

def resolve_tags_for_movie(movie_id: str, forced_tags: Optional[str], movie2tags: Dict[str, str], default_tags: str) -> str:
    """
    Thứ tự ưu tiên:
      1. --tags: ép buộc một phong cách cho tất cả các bộ phim
      2. --dataset-json: sử dụng tag riêng cho từng bộ phim nếu tìm thấy
      3. --default-tags: giá trị dự phòng cho các bộ phim bên ngoài
    """
    if forced_tags:
        return forced_tags

    key = _normalize_movie_key(movie_id)
    if key in movie2tags:
        return movie2tags[key]

    print(f"[WARN] No dataset tag found for movie '{movie_id}'. Fallback to default-tags='{default_tags}'.")
    return default_tags


# ==================== SCRL Boundary Inference Helpers ====================
def setup_seed(seed=100):
    """Thiết lập hạt giống ngẫu nhiên (seed) để đảm bảo kết quả ổn định, có thể tái tạo."""
    import random
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def extract_peaks_1d_all(probs):
    """Trích xuất tất cả các đỉnh (peaks) cục bộ từ chuỗi xác suất chuyển cảnh."""
    peaks = []
    n = len(probs)
    for i in range(n):
        left = probs[i - 1] if i - 1 >= 0 else -np.inf
        right = probs[i + 1] if i + 1 < n else -np.inf
        if probs[i] >= left and probs[i] >= right:
            peaks.append(i)
    return peaks

def suppress_close_boundaries(boundaries, probs, min_gap=2):
    """Loại bỏ các ranh giới cảnh quá gần nhau (giữ lại ranh giới có xác suất cao hơn)."""
    suppressed = []
    i = 0
    n = len(boundaries)
    while i < n:
        j = i
        best = boundaries[i]
        while j + 1 < n and boundaries[j + 1] - boundaries[i] < min_gap:
            j += 1
            if probs[boundaries[j]] > probs[best]:
                best = boundaries[j]
        suppressed.append(best)
        i = j + 1
    return sorted(suppressed)

def refine_boundaries_from_probs(preb_all, thresh_high=0.5, max_scene_shots=40, split_prob_thresh=0.02):
    """Lọc và tinh chỉnh lại các ranh giới cảnh dựa trên ngưỡng xác suất phân chia (split_prob)."""
    num_shots = len(preb_all)
    B_high = [i for i, p in enumerate(preb_all) if p >= thresh_high]
    if 0 not in B_high:
        B_high.insert(0, 0)
    B_high = sorted(B_high)
    B_high = suppress_close_boundaries(B_high, preb_all, min_gap=2)
    B_peaks = extract_peaks_1d_all(preb_all)
    final_boundaries = set()
    for i, start in enumerate(B_high):
        end = B_high[i + 1] if i + 1 < len(B_high) else num_shots
        stack = [(start, end)]
        while stack:
            s, e = stack.pop()
            final_boundaries.add(s)
            if e - s <= max_scene_shots:
                continue
            candidates = [b for b in B_peaks if s < b < e]
            if candidates:
                best_b = max(candidates, key=lambda b: preb_all[b])
                split_b = best_b if preb_all[best_b] >= split_prob_thresh else (s + e) // 2
            else:
                split_b = (s + e) // 2
            if split_b <= s or split_b >= e:
                continue
            stack.append((s, split_b))
            stack.append((split_b, e))
    return sorted(final_boundaries)

# ==================== Video FPS Probing ====================
def get_video_fps(video_path: Path) -> float:
    """Sử dụng ffprobe để trích xuất số khung hình trên giây (FPS) của video."""
    import subprocess
    from fractions import Fraction
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=r_frame_rate",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(video_path)
    ]
    try:
        fps_str = subprocess.check_output(cmd).decode().strip()
        lines = [l.strip() for l in fps_str.splitlines() if l.strip()]
        if lines:
            token = lines[0].split()[0]
            try:
                return float(Fraction(token))
            except Exception:
                return float(token)
    except Exception as e:
        print(f"[WARN] Failed to probe FPS for {video_path}: {e}")
    return 25.0

# ==================== Subtitle Handling ====================
def parse_srt(srt_path: Path) -> List[Dict]:
    """Phân tích file phụ đề SRT thành một danh sách các từ điển mục."""
    # Bước 1: Đọc và phân tách file SRT theo từng khối thời gian và văn bản tương ứng
    if not srt_path.exists():
        raise FileNotFoundError(f"SRT file not found: {srt_path}")
        
    with srt_path.open("r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    
    content = content.replace("\r\n", "\n")
    blocks = re.split(r'\n\n+', content.strip())
    entries = []
    
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        lines = block.split('\n')
        if len(lines) >= 3:
            index = lines[0].strip()
            time_range = lines[1].strip()
            text = "\n".join(lines[2:]).strip()
            if "-->" in time_range:
                parts = time_range.split(" --> ")
                if len(parts) == 2:
                    entries.append({
                        "index": index,
                        "start_str": parts[0].strip(),
                        "end_str": parts[1].strip(),
                        "text": text
                    })
    return entries

def write_srt(entries: List[Dict], output_path: Path) -> None:
    """Ghi lại các mục đã dịch vào định dạng SRT."""
    # Bước 4: Lưu kết quả (các câu dịch) vào file .srt với cấu trúc chuẩn
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for entry in entries:
            text = entry.get("translated_text", "").strip()
            if not text:
                continue
            f.write(f"{entry['index']}\n")
            f.write(f"{entry['start_str']} --> {entry['end_str']}\n")
            f.write(f"{text}\n\n")

def read_srt_text(path: Path) -> str:
    """Đọc tất cả nội dung văn bản từ file SRT, bỏ qua chỉ mục và dấu thời gian."""
    lines: List[str] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line.isdigit():
                continue
            if "-->" in line:
                continue
            lines.append(line)
    return " ".join(lines).strip()

def get_clean_text_from_entries(entries: List[Dict]) -> str:
    return " ".join(entry.get("translated_text", "").strip() for entry in entries).strip()

def parse_time_to_seconds(time_str: str) -> float:
    """Chuyển đổi chuỗi thời gian SRT '00:00:01,234' thành giây."""
    time_str = time_str.replace(",", ".")
    parts = time_str.split(":")
    if len(parts) == 3:
        h = int(parts[0])
        m = int(parts[1])
        s_parts = parts[2].split(".")
        s = int(s_parts[0])
        ms = int(s_parts[1]) if len(s_parts) > 1 else 0
        return h * 3600 + m * 60 + s + ms / 1000.0
    return 0.0

def split_into_sentences(text: str) -> List[str]:
    """Tách văn bản tiếng Việt đã dịch thành các khối câu dựa trên dấu câu."""
    # Tách bằng các dấu kết thúc câu phổ biến có kèm dấu cách
    # sentences = re.split(r'(?<=[.!?。！？])\s+', text)
    sentences = re.split(r'(?<=[.!?。！？,])\s+', text)
    return [s.strip() for s in sentences if s.strip()]

def distribute_translation(translated_text: str, num_entries: int) -> List[str]:
    """Phân bổ các câu đã dịch ngược lại vào các mục phụ đề gốc."""
    # Bước T1: Tách đoạn văn bản tiếng Việt dài (của cả 1 phân cảnh/cửa sổ) thành nhiều câu nhỏ
    sentences = split_into_sentences(translated_text)
    
    # Bước T2: Phân bổ
    if len(sentences) == num_entries:
        # Nếu mô hình sinh ra đúng bằng số câu phụ đề cần thiết -> Gắn trực tiếp 1-1
        return sentences
        
    if len(sentences) < num_entries:
        # Nếu mô hình sinh ra ít câu hơn -> Gắn vào các dòng đầu tiên, để rỗng các dòng cuối (Pad)
        # Đệm bằng chuỗi rỗng nếu mô hình sinh ra ít dòng hơn
        return sentences + [""] * (num_entries - len(sentences))
    else:
        # Nếu mô hình sinh ra nhiều câu hơn (nói dài hơn) -> Dồn toàn bộ phần text thừa vào dòng phụ đề cuối cùng của Scene đó.
        # Dồn các câu thừa vào dòng phụ đề cuối cùng
        result = sentences[:num_entries - 1]
        remaining_text = " ".join(sentences[num_entries - 1:])
        result.append(remaining_text)
        return result

# Sử dụng model LaBSE để align lại bản gốc và bản dịch theo độ tương đồng ngữ nghĩa
import numpy as np
from sentence_transformers import SentenceTransformer

print("Loading LaBSE model")
labse_model = SentenceTransformer('sentence-transformers/LaBSE', device='cuda')
print("Loading completed !")

def precompute_span_embeddings(vi_sentences, model):
    """
    Encode TẤT CẢ các cụm ghép có thể (k, j) trong 1 lần batch duy nhất.
    Trả về dict {(k, j): embedding_vector}
    """
    M = len(vi_sentences)
    spans = []
    span_keys = []

    for k in range(M):
        merged_text = ""
        for j in range(k + 1, M + 1):
            merged_text = " ".join([merged_text, vi_sentences[j-1]])
            spans.append(merged_text)
            span_keys.append((k, j))

    # batch encode toàn bộ 1 lần -> tận dụng tối đa tốc độ model
    span_embeddings = model.encode(spans, normalize_embeddings=True, batch_size=64)

    span_emb_dict = {key: emb for key, emb in zip(span_keys, span_embeddings)}
    return span_emb_dict

def distribute_translation(ko_segments: list[str], vi_sentences: str) -> list[str]:
    """
    ko_segments: N đoạn Hàn gốc (theo thứ tự, có timecode kèm theo bên ngoài)
    vi_sentences:  văn bản được dịch ra tiếng Việt
    Trả về: list gán mỗi đoạn Hàn -> list câu Việt tương ứng
    """
    vi_sentences = split_into_sentences(vi_sentences)
    
    ko_emb = labse_model.encode(ko_segments, normalize_embeddings=True)
    # vi_emb = labse_model.encode(vi_sentences, normalize_embeddings=True)
    span_emb_dict = precompute_span_embeddings(vi_sentences, labse_model)
    
    def get_score(i_minus_1, k, j):
        if j - k == 0:
            return -0.05
        span_vec = span_emb_dict[(k, j)]
        return float(np.dot(ko_emb[i_minus_1], span_vec))  # cosine vì đã normalize
    # sim = ko_emb @ vi_emb.T  # (N, M) similarity matrix

    N, M = len(ko_segments), len(vi_sentences)
    # DP: dp[i][j] = best cumulative score aligning ko[:i] with vi[:j]
    # ràng buộc: monotonic, mỗi đoạn Hàn nhận >=0 câu Việt liên tiếp
    NEG = -1e9
    dp = np.full((N + 1, M + 1), NEG)
    dp[0][0] = 0
    back = {}

    for i in range(1, N + 1):
        for j in range(0, M + 1):  # j >= i vì mỗi đoạn cần ít nhất... thực ra không bắt buộc, để j>=0 nếu cho phép đoạn rỗng
            best = NEG
            best_k = None
            for k in range(0, j+1):  # k là điểm cắt trước đó
                if dp[i-1][k] == NEG:
                    continue
                # điểm cho việc gán vi_sentences[k:j] cho ko_segments[i-1]
                if j - k == 0:
                    score = -0.05  # phạt nhẹ nếu đoạn Hàn không có câu Việt nào (hiếm khi nên xảy ra)
                else:
                    # score = sim[i-1, k:j].mean()
                    score = get_score(i-1, k, j)
                    
                total = dp[i-1][k] + score
                if total > best:
                    best = total
                    best_k = k
            dp[i][j] = best
            back[(i, j)] = best_k

    # truy vết từ dp[N][M]
    j = M
    cuts = []
    for i in range(N, 0, -1):
        k = back[(i, j)]
        cuts.append((k, j))
        j = k
    cuts.reverse()

    result = []
    for i, (k, j) in enumerate(cuts):
        # result.append({
        #     "ko": ko_segments[i],
        #     "vi": " ".join(vi_sentences[k:j])
        # })
        if (k == j) :
            result.append("")
        else:
            result.append(" ".join(vi_sentences[k:j]))
    
    print("Before align", flush=True)
    print(ko_segments, flush=True)
    print(vi_sentences, flush=True)
    print("After align:", flush=True)
    for i in range(len(result)):
        print(f"{ko_segments[i]} ---> {result[i]}", flush=True)
    print()
    
    return result

# ==================== COMET Model Loading ====================
comet_model = None

def get_comet_model(device: str):
    """Tải model COMET """
    global comet_model
    if comet_model is None:
        print("\n[INFO] Loading COMET model (Unbabel/wmt22-comet-da)...")
        import os
        from comet import download_model, load_from_checkpoint
        
        cache_dir = os.environ.get("COMET_CACHE_DIR")
        if not cache_dir:
            default_cache = os.path.join(os.path.expanduser("~"), ".cache", "comet")
            try:
                import shutil
                _, _, free = shutil.disk_usage(os.path.expanduser("~"))
                if free < 3 * 1024 * 1024 * 1024:  # < 3 GB
                    cache_dir = str(ROOT_DIR / "cache" / "comet")
                    print(f"[INFO] Home directory has low disk space. Redirecting COMET cache to: {cache_dir}")
                else:
                    cache_dir = default_cache
            except Exception:
                cache_dir = default_cache
                
        os.makedirs(cache_dir, exist_ok=True)
        model_path = download_model("Unbabel/wmt22-comet-da", saving_directory=cache_dir)
        comet_model = load_from_checkpoint(model_path)
    return comet_model

# ==================== Dynamic Scene Segmentation (LGSS + SCRL) ====================
def _run_shell_command(cmd: str, cwd: Optional[str] = None, stage_name: str = "CMD") -> None:
    """Chạy lệnh shell bên ngoài với logs thời gian thực và các lỗi có thể đọc được."""
    start_time = time.time()
    print("=" * 90, flush=True)
    print(f"[{stage_name}] START | cwd={cwd or os.getcwd()}", flush=True)
    print(f"[{stage_name}] CMD   | {cmd}", flush=True)
    print("=" * 90, flush=True)

    result = subprocess.run(
        cmd,
        shell=True,
        cwd=cwd,
        text=True,
    )

    elapsed = time.time() - start_time
    if result.returncode != 0:
        print(f"[{stage_name}] FAILED after {elapsed:.1f}s | exit_code={result.returncode}", flush=True)
        raise RuntimeError(f"Command failed with exit code {result.returncode}:\n{cmd}")

    print(f"[{stage_name}] DONE after {elapsed:.1f}s", flush=True)
    print("=" * 90, flush=True)


def _has_images(path: Path) -> bool:
    """Kiểm tra xem thư mục có chứa file ảnh jpg/png hay không."""
    return path.exists() and any(p.suffix.lower() in IMAGE_EXTS for p in path.rglob("*"))


def _locate_shot_txt(movie_name: str, movie_root: Path, shot_dir: Path) -> Optional[Path]:
    """Tìm kiếm file text chứa ranh giới các shot (từ kết quả LGSS)."""
    candidates = [
        shot_dir / "shot_txt" / f"{movie_name}.txt",
        movie_root / "shot_txt" / f"{movie_name}.txt",
        shot_dir / f"{movie_name}.txt",
        movie_root / f"{movie_name}.txt",
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c

    # Dự phòng (Fallback): tìm bất kỳ file txt nào giống file ranh giới shot trong thư mục phim này.
    txts = sorted(movie_root.rglob("*.txt"), key=lambda x: x.stat().st_mtime, reverse=True)
    for t in txts:
        try:
            first = next((ln.strip() for ln in t.open("r", encoding="utf-8", errors="ignore") if ln.strip()), "")
            parts = first.split()
            if len(parts) >= 2 and parts[0].lstrip("-").isdigit() and parts[1].lstrip("-").isdigit():
                return t
        except Exception:
            continue
    return None


def _normalize_shot_txt(movie_name: str, src_txt: Path, shot_dir: Path) -> Path:
    """Sao chép tệp txt shot đã phát hiện sang đường dẫn chuẩn được sử dụng bởi script này."""
    dst = shot_dir / "shot_txt" / f"{movie_name}.txt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src_txt.resolve() != dst.resolve():
        shutil.copy2(src_txt, dst)
        print(f"[INFO] Normalized shot txt: {src_txt} -> {dst}")
    return dst


def _locate_shot_image_dir(movie_root: Path, shot_dir: Path) -> Optional[Path]:
    """Tìm kiếm thư mục chứa các ảnh khung hình đại diện cho shot."""
    movie_name = movie_root.name
    candidates = [
        movie_root / "shot_keyf" / movie_name,
        movie_root / "shot_keyf",
        shot_dir / "shot_keyf" / movie_name,
        shot_dir / "shot_keyf",
        shot_dir / "keyframes",
        shot_dir / "keyframe",
        shot_dir / "keyf",
        shot_dir / "shot_keyf",
        shot_dir / "shot_keyframes",
        shot_dir / "img",
        shot_dir / "imgs",
        shot_dir / "images",
    ]
    for c in candidates:
        if _has_images(c):
            return c

    best_dir = None
    best_count = 0
    for d in movie_root.rglob("*"):
        if not d.is_dir():
            continue
        count = sum(1 for p in d.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        if count > best_count:
            best_count = count
            best_dir = d
    return best_dir


def _locate_embedding_pkl(movie_name: str, movie_root: Path, shot_dir: Path) -> Optional[Path]:
    """Tìm kiếm file pickle chứa embedding của SCRL."""
    candidates = [
        shot_dir / "embeddings" / "test.pkl",
        shot_dir / "embeddings" / "all.pkl",
        shot_dir / "embeddings.pkl",
        movie_root / "embeddings" / "test.pkl",
        movie_root / "embeddings" / "all.pkl",
        movie_root / "embeddings.pkl",
        Path(SCRL_REPO) / "embeddings" / "test.pkl",
        Path(SCRL_REPO) / "embeddings" / "all.pkl",
        Path(SCRL_SCENE_PATH) / "embeddings" / "test.pkl",
        Path(SCRL_SCENE_PATH) / "embeddings" / "all.pkl",
    ]
    for c in candidates:
        if c.exists() and c.stat().st_size > 0:
            return c

    pkls = sorted(movie_root.rglob("*.pkl"), key=lambda x: x.stat().st_mtime, reverse=True)
    if pkls:
        return pkls[0]
    return None


def _normalize_embedding_pkl(src_pkl: Path, shot_dir: Path) -> Path:
    """Sao chép/Đổi tên file embedding pickle về đường dẫn quy chuẩn."""
    dst = shot_dir / "embeddings" / "test.pkl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src_pkl.resolve() != dst.resolve():
        shutil.copy2(src_pkl, dst)
        print(f"[INFO] Normalized embedding pkl: {src_pkl} -> {dst}")
    return dst


def _ensure_lgss_outputs(movie_name: str, video_path: Path, movie_root: Path, shot_dir: Path) -> Tuple[Path, Path]:
    """Đảm bảo rằng tệp txt ranh giới shot và các khung hình/ảnh tồn tại. Chạy LGSS ShotDetect nếu thiếu."""
    shot_txt = _locate_shot_txt(movie_name, movie_root, shot_dir)
    shot_img_dir = _locate_shot_image_dir(movie_root, shot_dir)

    if shot_txt is not None and shot_img_dir is not None:
        return _normalize_shot_txt(movie_name, shot_txt, shot_dir), shot_img_dir

    print(f"[LGSS] Missing shot inputs for {movie_name}. Running ShotDetect...", flush=True)
    if not Path(LGSS_REPO).exists():
        raise FileNotFoundError(f"LGSS_REPO not found: {LGSS_REPO}")
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    movie_root.mkdir(parents=True, exist_ok=True)
    shot_dir.mkdir(parents=True, exist_ok=True)
    (shot_dir / "shot_txt").mkdir(parents=True, exist_ok=True)

    print(f"[LGSS] movie={movie_name}", flush=True)
    print(f"[LGSS] video={video_path}", flush=True)
    print(f"[LGSS] output_root={movie_root}", flush=True)

    cmd = LGSS_SHOT_CMD_TEMPLATE.format(
        video_path=str(video_path),
        movie_name=movie_name,
        movie_root=str(movie_root),
        shot_dir=str(shot_dir),
        shot_txt_dir=str(shot_dir / "shot_txt"),
    )
    _run_shell_command(cmd, cwd=LGSS_REPO, stage_name="LGSS-ShotDetect")
    print(f"[LGSS] ShotDetect command finished for {movie_name}. Locating outputs...", flush=True)

    shot_txt = _locate_shot_txt(movie_name, movie_root, shot_dir)
    shot_img_dir = _locate_shot_image_dir(movie_root, shot_dir)
    if shot_txt is None:
        raise FileNotFoundError(
            f"LGSS ran but shot txt was not found for {movie_name}. "
            f"Check LGSS_SHOT_CMD_TEMPLATE/output under: {movie_root}"
        )
    if shot_img_dir is None:
        raise FileNotFoundError(
            f"LGSS ran but keyframe/shot images were not found for {movie_name}. "
            f"Check LGSS_SHOT_CMD_TEMPLATE/output under: {movie_root}"
        )
    shot_txt = _normalize_shot_txt(movie_name, shot_txt, shot_dir)
    print(f"[LGSS] shot_txt={shot_txt}", flush=True)
    print(f"[LGSS] shot_img_dir={shot_img_dir}", flush=True)
    return shot_txt, shot_img_dir


def _make_scrl_shot_info_json(movie_name: str, shot_txt_path: Path, movie_root: Path) -> Path:
    shots = []
    with open(shot_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            shots.append([f"{idx:04d}", 0])

    out_json = movie_root / "scrl_shot_info.json"
    data = {
        "train": [{"name": movie_name, "label": shots}],
        "test": [{"name": movie_name, "label": shots}],
        "val": [{"name": movie_name, "label": shots}],
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    print(f"[SCRL-Embed] Created shot_info_json: {out_json} ({len(shots)} shots)", flush=True)
    return out_json
    
def _ensure_scrl_embedding(movie_name: str, movie_root: Path, shot_dir: Path, shot_img_dir: Path) -> Path:
    """Đảm bảo tệp pkl embedding của SCRL tồn tại. Chạy extract_embeddings.py nếu thiếu."""
    pkl_path = _locate_embedding_pkl(movie_name, movie_root, shot_dir)
    if pkl_path is not None:
        print(f"[SCRL-Embed] Existing embedding found: {pkl_path}", flush=True)
        return _normalize_embedding_pkl(pkl_path, shot_dir)

    print(f"[SCRL-Embed] Missing embeddings for {movie_name}. Running extract_embeddings.py...", flush=True)

    if not Path(SCRL_REPO).exists():
        raise FileNotFoundError(f"SCRL_REPO not found: {SCRL_REPO}")

    if not Path(SCRL_ENCODER_CKPT).exists():
        raise FileNotFoundError(
            f"SCRL_ENCODER_CKPT not found: {SCRL_ENCODER_CKPT}\n"
            "Set SCRL_ENCODER_CKPT at the top of this file to the SCRL encoder checkpoint."
        )

    # Tìm shot txt đã được LGSS tạo ra
    shot_txt_path = _locate_shot_txt(movie_name, movie_root, shot_dir)
    if shot_txt_path is None:
        raise FileNotFoundError(f"Cannot find shot txt for {movie_name}")

    # Tạo JSON đúng format SCRL
    shot_info_json = _make_scrl_shot_info_json(
        movie_name=movie_name,
        shot_txt_path=shot_txt_path,
        movie_root=movie_root,
    )

    # extract_embeddings.py tự ghép:
    #   {shot_img_path}/{imdb}/shot_{id}_img_0.jpg
    #
    # Nếu shot_img_dir là:
    #   .../shot_keyf/Jade_Dynasty
    #
    # thì phải truyền parent:
    #   .../shot_keyf
    shot_img_parent = shot_img_dir.parent

    print(f"[SCRL-Embed] movie={movie_name}", flush=True)
    print(f"[SCRL-Embed] shot_txt_path={shot_txt_path}", flush=True)
    print(f"[SCRL-Embed] shot_info_json={shot_info_json}", flush=True)
    print(f"[SCRL-Embed] shot_img_dir={shot_img_dir}", flush=True)
    print(f"[SCRL-Embed] shot_img_parent={shot_img_parent}", flush=True)
    print(f"[SCRL-Embed] encoder_ckpt={SCRL_ENCODER_CKPT}", flush=True)

    # Remove stale global embeddings nếu script gốc từng ghi ra đó
    for stale in [Path(SCRL_REPO) / "embeddings", Path(SCRL_SCENE_PATH) / "embeddings"]:
        stale.mkdir(parents=True, exist_ok=True)

    cmd = SCRL_EXTRACT_CMD_TEMPLATE.format(
        encoder_ckpt=str(SCRL_ENCODER_CKPT),
        shot_info_path=str(shot_info_json),
        shot_img_parent=str(shot_img_parent),
        movie_name=movie_name,
        movie_root=str(movie_root),
        shot_dir=str(shot_dir),
    )

    _run_shell_command(cmd, cwd=SCRL_REPO, stage_name="SCRL-ExtractEmbeddings")

    print(f"[SCRL-Embed] extract_embeddings finished for {movie_name}. Locating pkl...", flush=True)

    pkl_path = _locate_embedding_pkl(movie_name, movie_root, shot_dir)
    if pkl_path is None:
        raise FileNotFoundError(
            f"SCRL extract_embeddings ran but no .pkl found for {movie_name}. "
            f"Check output under {shot_dir / 'embeddings'} or {SCRL_REPO}/embeddings."
        )

    pkl_path = _normalize_embedding_pkl(pkl_path, shot_dir)
    print(f"[SCRL-Embed] pkl_path={pkl_path}", flush=True)
    return pkl_path


def _prepare_scene_inputs(movie_name: str, video_path: Path) -> Tuple[Path, Path]:
    """Chuẩn bị các file input (shot_txt, embedding) cho bước phân cảnh (SceneSeg)."""
    movie_root = Path(SCENE_DATA_ROOT) / movie_name
    shot_dir = movie_root / "shot"
    shot_txt, shot_img_dir = _ensure_lgss_outputs(movie_name, video_path, movie_root, shot_dir)
    pkl_path = _ensure_scrl_embedding(movie_name, movie_root, shot_dir, shot_img_dir)
    return pkl_path, shot_txt


def _load_scrl_state_dict(ckpt_path: str, device: str) -> Dict[str, torch.Tensor]:
    """Tải trọng số (state_dict) của mô hình phân cảnh SCRL BiLSTM."""
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"SCRL_SEG_CKPT not found: {ckpt_path}\n"
            "Set SCRL_SEG_CKPT at the top of this file to the SCRL SceneSeg BiLSTM checkpoint."
        )
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    keys = list(state_dict.keys())

    # Lỗi thường gặp: Checkpoint của LGSS có các khóa bnet_place/bnet_cast/bnet_act/bnet_aud.
    if any("bnet_place" in k or "bnet_cast" in k or "bnet_act" in k or "bnet_aud" in k for k in keys):
        raise RuntimeError(
            "Sai checkpoint: file đang là LGSS checkpoint (bnet_place/bnet_cast/...), "
            "không phải SCRL SceneSeg BiLSTM checkpoint. Hãy sửa SCRL_SEG_CKPT ở đầu file."
        )

    # Loại bỏ tiền tố DataParallel nếu cần thiết.
    if keys and all(k.startswith("module.") for k in keys):
        state_dict = {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def compute_scene_boundaries(
    movie_name: str,
    video_path: Path,
    device: str,
    thresh_high: float = 0.5,
    max_scene_shots: int = 40,
) -> List[Tuple[float, float]]:
    """Hàm chạy mô hình SCRL (BiLSTM) để tính toán ranh giới các phân cảnh từ ảnh shot."""
    # =========================================================================================
    # CÁC BƯỚC PHÂN CẢNH (SCENE SEGMENTATION) BẰNG MÔ HÌNH LGSS VÀ SCRL
    # =========================================================================================
    print(f"[SceneSeg] START movie={movie_name}", flush=True)
    print(f"[SceneSeg] video={video_path}", flush=True)
    print(f"[SceneSeg] device={device}", flush=True)
    print(f"[SceneSeg] thresh_high={thresh_high}  max_scene_shots={max_scene_shots}", flush=True)

    if SCRL_SCENE_PATH not in sys.path:
        sys.path.insert(0, SCRL_SCENE_PATH)

    from BiLSTM_protocol import BiLSTM
    from movienet_seg_data import MovieNet_SceneSeg_Dataset_Embeddings_Val

    # Bước 1 & 2: 
    # - Gọi LGSS (Shot Detect) để tìm các điểm cắt cảnh nhỏ (shot boundaries) và lấy keyframe.
    # - Gọi SCRL (Extract Embeddings) để trích xuất đặc trưng (embedding) từ các keyframe đó.
    print(f"[SceneSeg] Preparing LGSS/SCRL inputs...", flush=True)
    pkl_path, shot_txt_path = _prepare_scene_inputs(movie_name, video_path)
    print(f"[SceneSeg] Using shot txt: {shot_txt_path}", flush=True)
    print(f"[SceneSeg] Using embedding pkl: {pkl_path}", flush=True)

    # Bước 3: Đọc danh sách các shot (khung hình bắt đầu và kết thúc) từ file text
    shots = []
    with open(shot_txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                start_f, end_f = int(parts[0]), int(parts[1])
            except ValueError:
                continue
            shots.append((start_f, end_f))
    if not shots:
        raise ValueError(f"No valid shots read from: {shot_txt_path}")
    num_shots = len(shots)
    print(f"[SceneSeg] Read {num_shots} shots from shot txt", flush=True)

    # 3. Probe FPS.
    fps = get_video_fps(video_path) if video_path.exists() else 25.0
    print(f"[SceneSeg] Probed FPS: {fps}", flush=True)

    # 4. Load SCRL SceneSeg BiLSTM and run inference.
    setup_seed(100)
    args = SimpleNamespace(
        pkl_path_test=str(pkl_path),
        test_bs=1,
        shot_num=10,
        gpu_id=device.replace("cuda:", ""),
        save_dir="./output/",
        sample_shulle_rate=1.0,
        input_drop_rate=0.2,
        workers=1,
        dim=2048,
        seq_len=40,
        test_interval=1,
        test_milestone=100,
        loss_weight=[1, 4],
    )

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.set_device(device)
        torch_device = torch.device(device)
    else:
        torch_device = torch.device("cpu")

    print(f"[SCRL-BiLSTM] torch_device={torch_device}", flush=True)
    print(f"[SCRL-BiLSTM] Initializing model...", flush=True)
    model = BiLSTM(input_feature_dim=args.dim, input_drop_rate=args.input_drop_rate).to(torch_device)
    print(f"[SCRL-BiLSTM] Loading checkpoint: {SCRL_SEG_CKPT}", flush=True)
    state_dict = _load_scrl_state_dict(SCRL_SEG_CKPT, device)
    print(f"[SCRL-BiLSTM] Checkpoint loaded. Loading state_dict into model...", flush=True)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    print(f"[SCRL-BiLSTM] Model ready", flush=True)

    print(f"[SCRL-BiLSTM] Building dataset from pkl...", flush=True)
    test_dataset = MovieNet_SceneSeg_Dataset_Embeddings_Val(pkl_path=str(pkl_path), sampled_shot_num=args.seq_len)
    test_loader = torch.utils.data.DataLoader(test_dataset, args.test_bs, shuffle=False)
    print(f"[SCRL-BiLSTM] Dataset ready. Running inference...", flush=True)

    stride = args.seq_len // 2
    preb_all = None
    with torch.no_grad():
        for batch_idx, (data, target, imdb) in enumerate(test_loader):
            data = data.view(-1, args.dim).to(torch_device)
            target = target.view(-1)
            data_len = data.size(0)
            gt_len = int(target.size(0))
            print(f"[SCRL-BiLSTM] batch={batch_idx} data_len={data_len} gt_len={gt_len} seq_len={args.seq_len} stride={stride}", flush=True)
            prob_chunks = []

            # Bao hàm các video ngắn và phần đuôi cuối cùng.
            starts = list(range(0, max(data_len - args.seq_len + 1, 1), stride))
            last_start = max(data_len - args.seq_len, 0)
            if starts[-1] != last_start:
                starts.append(last_start)

            print(f"[SCRL-BiLSTM] total_windows={len(starts)}", flush=True)
            for win_idx, start_pos in enumerate(starts, 1):
                if win_idx == 1 or win_idx == len(starts) or win_idx % 25 == 0:
                    print(f"[SCRL-BiLSTM] window {win_idx}/{len(starts)} | shots {start_pos}->{start_pos + args.seq_len}", flush=True)
                window = data[start_pos:start_pos + args.seq_len]
                if window.size(0) < args.seq_len:
                    pad = window[-1:].repeat(args.seq_len - window.size(0), 1)
                    window = torch.cat([window, pad], dim=0)

                output = model(window.unsqueeze(0), None).view(-1, 2)
                prob = output[:, 1]

                mid_s = stride // 2
                mid_e = stride + stride // 2
                prob_mid = prob[mid_s:mid_e].detach().cpu()
                prob_chunks.append(prob_mid)

            if not prob_chunks:
                raise RuntimeError("SCRL inference produced no probability chunks.")

            preb_all = torch.cat(prob_chunks, dim=0)[:gt_len].numpy()
            print(f"[SCRL-BiLSTM] Inference finished. probs_len={len(preb_all)}", flush=True)
            break  # one movie per pkl

    if preb_all is None or len(preb_all) == 0:
        raise RuntimeError("SCRL inference produced empty boundary probabilities.")

    print("[SCRL-BiLSTM] Refining scene boundaries from probabilities...", flush=True)
    refined_boundaries = refine_boundaries_from_probs(
        preb_all,
        thresh_high=thresh_high,
        max_scene_shots=max_scene_shots,
    )
    if not refined_boundaries or refined_boundaries[0] != 0:
        refined_boundaries = [0] + list(refined_boundaries or [])
    refined_boundaries = sorted(set(b for b in refined_boundaries if 0 <= b < num_shots))

    del model, test_dataset, test_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Convert shot boundaries to time boundaries (seconds).
    scenes = []
    for i, start_shot in enumerate(refined_boundaries):
        end_shot = refined_boundaries[i + 1] - 1 if i + 1 < len(refined_boundaries) else num_shots - 1
        start_shot = max(0, min(start_shot, num_shots - 1))
        end_shot = max(start_shot, min(end_shot, num_shots - 1))

        start_frame = shots[start_shot][0]
        end_frame = shots[end_shot][1]
        scenes.append((start_frame / fps, (end_frame + 1) / fps))

    scene_out_path = Path(SCENE_DATA_ROOT) / movie_name / "scenes.json"
    with open(scene_out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "movie": movie_name,
                "num_scenes": len(scenes),
                "scenes": [
                    {"start": float(s), "end": float(e)}
                    for s, e in scenes
                ],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"[SceneSeg] Saved scenes to: {scene_out_path}", flush=True)
    print(f"[SceneSeg] DONE movie={movie_name} | scenes={len(scenes)}", flush=True)
    return scenes
    

# ==================== Style Detection ====================
def _is_historical_style(tags_value: str) -> bool:
    """Xác định xem bộ phim có thuộc thể loại cổ trang/lịch sử hay không dựa trên giá trị tag."""
    if not tags_value:
        return False
    tags_norm = tags_value.strip().lower()
    historical_markers = (
        "cổ trang", "co trang", "co_trang", "historical", "period", "costume", "ancient", "wuxia", "xianxia",
        "kiếm hiệp", "kiem hiep", "kiem_hiep", "tiên hiệp", "tien hiep", "tien_hiep", "cung đấu", "cung dau", "cung_dau",
    )
    return any(m in tags_norm for m in historical_markers)

# ==================== Scene Translation ====================
def translate_by_scenes(
    model, 
    tokenizer, 
    entries: List[Dict], 
    scenes: List[Tuple[float, float]], 
    tags_value: str, 
    batch_size: int,
    is_lora: bool = True
) -> None:
    """Hàm dịch file phụ đề SRT, bằng cách gom nhóm từng câu phụ đề theo từng Scene (phân cảnh)."""
    system_prompt = SYSTEM_PROMPT_EN_HISTORICAL if _is_historical_style(tags_value) else SYSTEM_PROMPT_EN_MODERN
    instruction = "Translate this from Korean to Vietnamese"
    
    # Bước 3.1: Nhóm các dòng phụ đề vào đúng phân cảnh (Scene) của chúng
    # Nhóm các mục (câu phụ đề) theo phạm vi phân cảnh (scene)
    scene_groups = [[] for _ in range(len(scenes))]
    
    for entry in entries:
        start_sec = parse_time_to_seconds(entry["start_str"])
        # Tìm xem dòng phụ đề này rơi vào phân cảnh nào
        matched = False
        for i, (s_start, s_end) in enumerate(scenes):
            if s_start <= start_sec <= s_end:
                scene_groups[i].append(entry)
                matched = True
                break
        if not matched:
            # Dự phòng: chuyển sang phân cảnh gần nhất
            dists = [abs(start_sec - (s[0] + s[1])/2.0) for s in scenes]
            closest_idx = np.argmin(dists)
            scene_groups[closest_idx].append(entry)
            
    # Bước 3.2: Tạo Prompt cho mỗi phân cảnh
    # Nối tất cả text trong 1 scene lại thành 1 đoạn hội thoại dài, để Gemma dịch chuẩn ngữ cảnh.
    # Xử lý từng nhóm phân cảnh
    prompts = []
    valid_groups = []
    
    for group in scene_groups:
        if not group:
            continue
        valid_groups.append(group)
        # Nối các văn bản bằng hai dấu cách
        # concatenated_text = "  ".join(e["text"].strip() for e in group).strip()
        concatenated_text = "  ".join(e["text"].strip() for e in group).strip()
        input_text = f"Korean (Simplified):\n{concatenated_text}\nVietnamese:"
        if is_lora:
            prompt = ALPACA_PROMPT.format(
                system=system_prompt,
                instruction=instruction,
                input=input_text,
                output=""
            )
        else:
            prompt = f"Translate this from Korean to Vietnamese:\n{input_text}"
        prompts.append(prompt)
        
    tokenizer.padding_side = 'left'
    
    # Bước 3.3: Gửi text cho Gemma xử lý theo từng Batch
    for i in tqdm(range(0, len(prompts), batch_size), desc="Batch translating scenes"):
        batch_prompts = prompts[i : i + batch_size]
        batch_groups = valid_groups[i : i + batch_size]
        
        korean_text = "\n".join(text for text in batch_prompts)
        # print("=" * 80)
        # print("[KOREAN]")
        # print(korean_text)
        # print()
            
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **enc,
                max_new_tokens=512, # scene context output can be longer than single sentence
                num_beams=2,
                early_stopping=True,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                repetition_penalty=1.1,
                no_repeat_ngram_size=5,
                length_penalty=0.6,
            )
            
            # outputs = model.generate(
            #     **enc,
            #     max_new_tokens=512,
            #     do_sample=False,
            #     num_beams=4,
            #     use_cache=True,
            #     pad_token_id=tokenizer.pad_token_id,
            #     eos_token_id=tokenizer.eos_token_id,
            # )
            
            # outputs = model.generate(
            #     **enc,
            #     max_new_tokens=512,
            #     num_beams=2,
            #     early_stopping=True,
            #     use_cache=True,
            #     pad_token_id=tokenizer.pad_token_id,
            #     repetition_penalty=1.1,
            #     # no_repeat_ngram_size bỏ hẳn, hoặc tăng lên 6-8 nếu vẫn muốn tránh lặp từ trong 1 câu dài
            #     length_penalty=1.0,  # trung tính, không ưu tiên ngắn
            # )
            
        prompt_len = enc.input_ids.shape[1]
        for group, output in zip(batch_groups, outputs):
            generated_tokens = output[prompt_len:]
            decoded = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
            
            korean_sentences = [entry["text"] for entry in group]

            # print("[VIETNAMESE]")
            # # print(generated_tokens)
            # print(decoded)
            # print("=" * 80)
            # korean_text = "\n".join(entry["text"] for entry in group)
            # print("=" * 80)
            # print(f"Scene subtitles: {len(group)}")
            # print("")
            # print(decoded)
            # print("=" * 80)
            
            # Bước 3.4: Xóa sạch các phần text ảo (do mô hình tự bịa thêm như \n### Input:)
            # Xóa ảo giác văn bản (hallucinations)
            for marker in ["\n### ", "\nVietnamese.", "\nInput:", "\nKorean (", "\nZhongwen", "\n\n\n"]:
                if marker in decoded:
                    decoded = decoded[:decoded.index(marker)].strip()
                    
            # Bước 3.5: Trả lại text đã dịch vào từng câu phụ đề tương ứng
            # Phân bổ lại phần chữ đã dịch vào các dòng SRT
            # distributed_texts = distribute_translation(decoded, len(group))
            distributed_texts = distribute_translation(korean_sentences, decoded)
            
            for entry, trans_text in zip(group, distributed_texts):
                entry["translated_text"] = trans_text
                
        del enc, outputs
        torch.cuda.empty_cache()

# ==================== Main ====================
def main():
    """Hàm chạy luồng xử lý chính của ứng dụng phân cảnh và dịch phụ đề."""
    parser = argparse.ArgumentParser(description="Scene-based subtitle translation using SceneSegmentation-SCRL.")
    parser.add_argument("--srt-file", required=True, help="Path to Korean ASR output SRT file.")
    parser.add_argument("--audio-file", required=True, help="Path to original movie audio/video file.")
    parser.add_argument("--output-file", required=True, help="Directory to save Vietnamese SRT files.")
    # parser.add_argument("--model-path", default="lora_model_gemmaX2_20260211_120422", help="Path to GemmaX model.")
    parser.add_argument("--model-path", default="PThi35/gemmaX-2-9b", help="Path to Gemma model.")
    parser.add_argument("--ref-vi-dir", default=None, help="Directory with reference Vietnamese SRT files.")
    parser.add_argument("--ref-suffix", default="_vi", help="Suffix of reference SRT files.")
    parser.add_argument("--tags", default=None, help="Force one genre tag for all movies. If omitted, use dataset tags when available.")
    parser.add_argument("--dataset-json", default=None, help="Optional dataset JSON containing movie_name/tags for automatic per-movie tags.")
    parser.add_argument("--default-tags", default="hien_dai", help="Fallback tags for movies not found in dataset JSON.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for GemmaX translation.")
    parser.add_argument("--device", default="cuda:0", help="Cuda device to use.")
    parser.add_argument(
        "--thresh-high",
        type=float,
        default=0.5,
        help="(Điều chỉnh kích thước scene) Ngưỡng xác suất SCRL để nhận diện boundary. "
             "Giá trị nhỏ hơn (vd 0.3) → nhiều scene nhỏ hơn; lớn hơn (vd 0.7) → ít scene to hơn. "
             "Mặc định: 0.5",
    )
    parser.add_argument(
        "--max-scene-shots",
        type=int,
        default=40,
        help="(Điều chỉnh kích thước scene) Số shot tối đa trong 1 scene trước khi bắt buộc split. "
             "Giá trị nhỏ hơn (vd 20) → scene ngắn hơn. Mặc định: 40",
    )

    args = parser.parse_args()

    srt_file = Path(args.srt_file)
    video_path = Path(args.audio_file)
    output_dir = Path(args.output_file)
    movie_id = video_path.stem

    if output_dir.suffix.lower() == ".srt":
        out_srt_path = output_dir
        output_dir = out_srt_path.parent
    else:
        out_srt_path = output_dir / f"{movie_id}.srt"

    output_dir.mkdir(parents=True, exist_ok=True)
    # output_dir.mkdir(parents=True, exist_ok=True)

    if not srt_file.exists():
        print(f"[ERROR] SRT file not found: {srt_file}")
        return
    if not video_path.exists():
        print(f"[ERROR] Audio/video file not found: {video_path}")
        return

    # Kiểm tra file đã được dịch hoàn chỉnh chưa
    skipped_translation = None  # out_entries nếu đã dịch xong, ngược lại None

    # out_srt_path = output_dir
    is_complete = False
    if out_srt_path.exists():
        try:
            out_entries = parse_srt(out_srt_path)
            if len(out_entries) > 0:
                for entry in out_entries:
                    entry["translated_text"] = entry["text"]
                skipped_translation = out_entries
                is_complete = True
        except Exception as e:
            print(f"[WARNING] Existing translation for {movie_id} is invalid/incomplete ({e}). Will re-translate.")

    print(f"[INFO] {'0' if is_complete else '1'} file(s) need translation.", flush=True)

    is_lora = False
    if os.path.isdir(args.model_path) and os.path.exists(os.path.join(args.model_path, "adapter_config.json")):
        is_lora = True
    if args.model_path == "PThi35/gemma-2-9b":
        is_lora = True

    print(f"[INFO] Detected model type: {'Fine-tuned (LoRA adapter)' if is_lora else 'Base Model'}")

    movie2tags = load_movie_tags(args.dataset_json)

    all_preds = []
    all_refs = []
    bleu_results = {}
    comet_movies = []
    comet_items = []

    if skipped_translation is not None:
        print(f"\n[INFO] Skipping translation for {movie_id} (already exists and is complete).")
        entries = skipped_translation
    else:
        print(f"\n[INFO] Processing: {movie_id}")

        # 1. Run dynamically SCRL Scene Segmentation
        try:
            scenes = compute_scene_boundaries(
                movie_id, video_path, args.device,
                thresh_high=args.thresh_high,
                max_scene_shots=args.max_scene_shots,
            )
        except Exception as e:
            print(f"[ERROR] Failed to run SCRL scene segmentation for {movie_id}: {e}. Aborting.")
            return

        if not scenes:
            print(f"[WARNING] No scene boundaries computed for {movie_id}. Aborting.")
            return

        # 2. Parse SRT
        try:
            entries = parse_srt(srt_file)
        except Exception as e:
            print(f"[ERROR] Failed to parse SRT file {srt_file}: {e}")
            return

        if not entries:
            print(f"[WARNING] Subtitle file {srt_file} is empty. Aborting.")
            return

        # 3. Load GemmaX model (on-demand to save memory during SCRL stage)
        print(f"[INFO] Loading Gemma-2-9b model from {args.model_path} on {args.device}...")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            device_map=args.device,
            torch_dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 4. Translate grouped by scenes
        print(f"[INFO] Translating contextually using {len(scenes)} scenes...")
        tags_value = resolve_tags_for_movie(movie_id, args.tags, movie2tags, args.default_tags)
        print(f"[INFO] Tags for {movie_id}: {tags_value}")
        translate_by_scenes(model, tokenizer, entries, scenes, tags_value, args.batch_size, is_lora=is_lora)

        # 5. Save translated SRT
        write_srt(entries, out_srt_path)
        print(f"[INFO] Translated scene-based SRT saved to {out_srt_path}")

        # Giải phóng mô hình GemmaX để tránh lỗi OOM
        del model
        torch.cuda.empty_cache()

    # 6. Check reference for BLEU & COMET
    if args.ref_vi_dir:
        # ref_path = Path(args.ref_vi_dir) / f"{movie_id}{args.ref_suffix}.srt"
        ref_path = Path(args.ref_vi_dir)
        if ref_path.exists():
            try:
                ref_text = read_srt_text(ref_path)
                pred_text = get_clean_text_from_entries(entries)

                if ref_text and pred_text:
                    bleu_score = sacrebleu.corpus_bleu([pred_text], [[ref_text]]).score
                    print(f"[BLEU] {movie_id}: {bleu_score:.2f}")

                    all_preds.append(pred_text)
                    all_refs.append(ref_text)
                    bleu_results[movie_id] = bleu_score

                    comet_movies.append(movie_id)
                    comet_items.append({"src": "", "mt": pred_text, "ref": ref_text})
                else:
                    print(f"[WARNING] Reference or prediction text is empty for {movie_id}.")
            except Exception as e:
                print(f"[ERROR] Failed to compute metrics for {movie_id}: {e}")
        else:
            print(f"[WARNING] Reference file not found: {ref_path}. Skipping metrics.")
    else:
        print(f"[INFO] No reference directory specified. Skipping metrics.")

    # 7. Print evaluation result (chỉ 1 file)
    overall_bleu = 0.0
    comet_results = {}
    overall_comet = 0.0

    if all_preds and all_refs:
        try:
            overall_bleu = sacrebleu.corpus_bleu(all_preds, [all_refs]).score
        except Exception as e:
            print(f"[ERROR] Failed to compute overall BLEU: {e}")

        if comet_items:
            try:
                c_model = get_comet_model(args.device)
                device_gpus = 1 if c_model.device.type == "cuda" else 0
                print(f"[INFO] Computing COMET score for {movie_id}...")
                comet_out = c_model.predict(comet_items, batch_size=8, gpus=device_gpus)
                comet_scores = comet_out["scores"]

                for m_id, score in zip(comet_movies, comet_scores):
                    comet_results[m_id] = score
                    print(f"[COMET] {m_id}: {score:.4f}")

                overall_comet = sum(comet_scores) / len(comet_scores) if comet_scores else 0.0
            except Exception as e:
                print(f"[ERROR] Failed to compute COMET: {e}")

        print("\n" + "=" * 50)
        print("SCENE-BASED EVALUATION RESULT")
        print("=" * 50)
        bleu_str = f"BLEU: {bleu_results[movie_id]:.2f}"
        comet_str = f"COMET: {comet_results[movie_id]:.4f}" if movie_id in comet_results else "COMET: N/A"
        print(f" - {movie_id}: {bleu_str} | {comet_str}")
        print("-" * 50)
        print(f"Overall BLEU: {overall_bleu:.2f}")
        if comet_results:
            print(f"Overall COMET: {overall_comet:.4f}")
        print("=" * 50)

        report_path = output_dir / "translation_evaluation_report.txt"
        with report_path.open("w", encoding="utf-8") as f:
            f.write("=== Gemma-2-9b Scene-Based Translation Evaluation (BLEU & COMET) ===\n\n")
            bleu_str = f"BLEU: {bleu_results[movie_id]:.2f}"
            comet_str = f"COMET: {comet_results[movie_id]:.4f}" if movie_id in comet_results else "COMET: N/A"
            f.write(f"{movie_id}: {bleu_str} | {comet_str}\n")
            f.write(f"\nOverall BLEU: {overall_bleu:.2f}\n")
            if comet_results:
                f.write(f"Overall COMET: {overall_comet:.4f}\n")
        print(f"[INFO] Evaluation report saved to {report_path}")
    else:
        print("\n[INFO] No evaluation metrics computed (missing reference file).")
           
    # # Kiểm tra các file đã được dịch hoàn chỉnh chưa
    # files_to_translate = []
    # skipped_translations = {}  # movie_id -> out_entries
    
    # for srt_file in srt_files:
    #     movie_id = srt_file.stem
    #     out_srt_path = output_dir / f"{movie_id}.srt"
    #     is_complete = False
    #     if out_srt_path.exists():
    #         try:
    #             out_entries = parse_srt(out_srt_path)
    #             if len(out_entries) > 0:
    #                 for entry in out_entries:
    #                     entry["translated_text"] = entry["text"]
    #                 skipped_translations[movie_id] = out_entries
    #                 is_complete = True
    #         except Exception as e:
    #             print(f"[WARNING] Existing translation for {movie_id} is invalid/incomplete ({e}). Will re-translate.")
        
    #     if not is_complete:
    #         files_to_translate.append(srt_file)
            
    # print(f"[INFO] {len(files_to_translate)} file(s) need translation.", flush=True)
    
    # is_lora = False
    # if os.path.isdir(args.model_path) and os.path.exists(os.path.join(args.model_path, "adapter_config.json")):
    #     is_lora = True
    # if args.model_path == "PThi35/gemma-2-9b":
    #     is_lora = True
        
    # print(f"[INFO] Detected model type: {'Fine-tuned (LoRA adapter)' if is_lora else 'Base Model'}")

    # movie2tags = load_movie_tags(args.dataset_json)
    
    # all_preds = []
    # all_refs = []
    # bleu_results = {}
    # comet_movies = []
    # comet_items = []
    
    # for srt_file in srt_files:
    #     movie_id = srt_file.stem
        
    #     if movie_id in skipped_translations:
    #         print(f"\n[INFO] Skipping translation for {movie_id} (already exists and is complete).")
    #         entries = skipped_translations[movie_id]
    #     else:
    #         print(f"\n[INFO] Processing: {movie_id}")
            
    #         # 1. Match with video file
    #         video_candidates = list(video_dir.glob(f"{movie_id}.*"))
    #         if not video_candidates:
    #             print(f"[ERROR] Video file for {movie_id} not found in {video_dir}. Skipping movie.")
    #             continue
    #         video_path = video_candidates[0]
            
    #         # 2. Run dynamically SCRL Scene Segmentation
    #         try:
    #             scenes = compute_scene_boundaries(
    #                 movie_id, video_path, args.device,
    #                 thresh_high=args.thresh_high,
    #                 max_scene_shots=args.max_scene_shots,
    #             )
    #         except Exception as e:
    #             print(f"[ERROR] Failed to run SCRL scene segmentation for {movie_id}: {e}. Skipping movie.")
    #             continue
                
    #         if not scenes:
    #             print(f"[WARNING] No scene boundaries computed for {movie_id}. Skipping movie.")
    #             continue
                
    #         # 3. Parse SRT
    #         try:
    #             entries = parse_srt(srt_file)
    #         except Exception as e:
    #             print(f"[ERROR] Failed to parse SRT file {srt_file}: {e}")
    #             continue
                
    #         if not entries:
    #             print(f"[WARNING] Subtitle file {srt_file} is empty. Skipping.")
    #             continue
                
    #         # 4. Load GemmaX model (on-demand to save memory during SCRL stage)
    #         print(f"[INFO] Loading Gemma-2-9b model from {args.model_path} on {args.device}...")
    #         model = AutoModelForCausalLM.from_pretrained(
    #             args.model_path, 
    #             device_map=args.device, 
    #             torch_dtype=torch.bfloat16
    #         )
    #         tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    #         if tokenizer.pad_token is None:
    #             tokenizer.pad_token = tokenizer.eos_token
                
    #         # 5. Translate grouped by scenes
    #         print(f"[INFO] Translating contextually using {len(scenes)} scenes...")
    #         tags_value = resolve_tags_for_movie(movie_id, args.tags, movie2tags, args.default_tags)
    #         print(f"[INFO] Tags for {movie_id}: {tags_value}")
    #         translate_by_scenes(model, tokenizer, entries, scenes, tags_value, args.batch_size, is_lora=is_lora)
            
    #         # 6. Save translated SRT
    #         out_srt_path = output_dir / f"{movie_id}.srt"
    #         write_srt(entries, out_srt_path)
    #         print(f"[INFO] Translated scene-based SRT saved to {out_srt_path}")
            
    #         # Giải phóng mô hình GemmaX để tránh lỗi OOM cho quá trình chạy SCRL của video tiếp theo
    #         del model
    #         torch.cuda.empty_cache()
        
    #     # 7. Check reference for BLEU & COMET
    #     if args.ref_vi_dir:
    #         ref_path = Path(args.ref_vi_dir) / f"{movie_id}{args.ref_suffix}.srt"
    #         if ref_path.exists():
    #             try:
    #                 ref_text = read_srt_text(ref_path)
    #                 pred_text = get_clean_text_from_entries(entries)
                    
    #                 if ref_text and pred_text:
    #                     # Tính điểm BLEU cho từng video
    #                     bleu_score = sacrebleu.corpus_bleu([pred_text], [[ref_text]]).score
    #                     print(f"[BLEU] {movie_id}: {bleu_score:.2f}")
                        
    #                     all_preds.append(pred_text)
    #                     all_refs.append(ref_text)
    #                     bleu_results[movie_id] = bleu_score
                        
    #                     comet_movies.append(movie_id)
    #                     comet_items.append({"src": "", "mt": pred_text, "ref": ref_text})
    #                 else:
    #                     print(f"[WARNING] Reference or prediction text is empty for {movie_id}.")
    #             except Exception as e:
    #                 print(f"[ERROR] Failed to compute metrics for {movie_id}: {e}")
    #         else:
    #             print(f"[WARNING] Reference file not found: {ref_path}. Skipping metrics.")
    #     else:
    #         print(f"[INFO] No reference directory specified. Skipping metrics.")
            
    # # 8. Print overall evaluation results
    # overall_bleu = 0.0
    # comet_results = {}
    # overall_comet = 0.0
    
    # if all_preds and all_refs:
    #     try:
    #         overall_bleu = sacrebleu.corpus_bleu(all_preds, [all_refs]).score
    #     except Exception as e:
    #         print(f"[ERROR] Failed to compute overall BLEU: {e}")
            
    #     if comet_items:
    #         try:
    #             c_model = get_comet_model(args.device)
    #             device_gpus = 1 if c_model.device.type == "cuda" else 0
    #             print(f"[INFO] Computing COMET score for {len(comet_items)} movies...")
    #             comet_out = c_model.predict(comet_items, batch_size=8, gpus=device_gpus)
    #             comet_scores = comet_out["scores"]
                
    #             for m_id, score in zip(comet_movies, comet_scores):
    #                 comet_results[m_id] = score
    #                 print(f"[COMET] {m_id}: {score:.4f}")
                    
    #             overall_comet = sum(comet_scores) / len(comet_scores) if comet_scores else 0.0
    #         except Exception as e:
    #             print(f"[ERROR] Failed to compute COMET: {e}")
                
    #     # In tổng kết toàn bộ kết quả
    #     print("\n" + "=" * 50)
    #     print("SCENE-BASED EVALUATION RESULTS")
    #     print("=" * 50)
    #     for m_id in bleu_results.keys():
    #         bleu_str = f"BLEU: {bleu_results[m_id]:.2f}"
    #         comet_str = f"COMET: {comet_results[m_id]:.4f}" if m_id in comet_results else "COMET: N/A"
    #         print(f" - {m_id}: {bleu_str} | {comet_str}")
    #     print("-" * 50)
    #     print(f"Overall Corpus BLEU: {overall_bleu:.2f}")
    #     if comet_results:
    #         print(f"Overall Avg COMET:   {overall_comet:.4f}")
    #     print("=" * 50)
        
    #     # Lưu báo cáo kết quả đánh giá
    #     report_path = output_dir / "translation_evaluation_report.txt"
    #     with report_path.open("w", encoding="utf-8") as f:
    #         f.write("=== Gemma-2-9b Scene-Based Translation Evaluation (BLEU & COMET) ===\n\n")
    #         for m_id in bleu_results.keys():
    #             bleu_str = f"BLEU: {bleu_results[m_id]:.2f}"
    #             comet_str = f"COMET: {comet_results[m_id]:.4f}" if m_id in comet_results else "COMET: N/A"
    #             f.write(f"{m_id}: {bleu_str} | {comet_str}\n")
    #         f.write(f"\nOverall Corpus BLEU: {overall_bleu:.2f}\n")
    #         if comet_results:
    #             f.write(f"Overall Avg COMET:   {overall_comet:.4f}\n")
    #     print(f"[INFO] Evaluation report saved to {report_path}")
    # else:
    #     print("\n[INFO] No evaluation metrics computed (missing reference files).")

if __name__ == "__main__":
    main()