#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIDEO_DIR="${VIDEO_DIR:-$SCRIPT_DIR/nmt/movies/video_dir}"
AUDIO_DIR="${AUDIO_DIR:-$SCRIPT_DIR/asr_infer}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/pipeline/base_novad}"
mkdir -p "$OUTPUT_DIR"

# Kill toàn bộ process group khi nhận TERM/INT hoặc khi script tự thoát
trap 'echo "Đang dừng, kill toàn bộ tiến trình con..."; kill -- -$$ 2>/dev/null' TERM INT EXIT

run_job() {
    local input="$1"
    local output="$2"
    local log="$3"
    local translated_output="${output%.srt}_vi.srt"
    python3 "$SCRIPT_DIR/run_pipeline.py" \
        --audio "$input" \
        --srt-output "$output" \
        --translated-srt-output "$translated_output" > "$log" 2>&1 &
    wait $!
}

run_job "$VIDEO_DIR/Đặc vụ tại gia.mp4" "$OUTPUT_DIR/dvtg.srt" "$OUTPUT_DIR/dvtg.log"
run_job "$AUDIO_DIR/The 8th Night.wav" "$OUTPUT_DIR/t8n.srt" "$OUTPUT_DIR/t8n.log"

run_job "$AUDIO_DIR/Kill Boksoon.wav" "$OUTPUT_DIR/kbs.srt" "$OUTPUT_DIR/kbs.log"
run_job "$VIDEO_DIR/S01E001_Giọt lệ của rồng.mp4" "$OUTPUT_DIR/s01e001.srt" "$OUTPUT_DIR/s01e001.log"
run_job "$VIDEO_DIR/S01E002_Chuyện đời tri kỷ.mp4" "$OUTPUT_DIR/s01e002.srt" "$OUTPUT_DIR/s01e002.log"

run_job "$VIDEO_DIR/S01E003_Như chim trời bay đi bay về.mp4" "$OUTPUT_DIR/s01e003.srt" "$OUTPUT_DIR/s01e003.log"

run_job "$VIDEO_DIR/S01E004_Kẻ xấu yêu dấu.mp4" "$OUTPUT_DIR/s01e004.srt" "$OUTPUT_DIR/s01e004.log"
wait $!

run_job "$VIDEO_DIR/S01E005_Trong tầm mắt anh.mp4" "$OUTPUT_DIR/s01e005.srt" "$OUTPUT_DIR/s01e005.log"
wait $!

run_job "$VIDEO_DIR/S01E006_Giấc mơ của Cho Yong Pil.mp4" "$OUTPUT_DIR/s01e006.srt" "$OUTPUT_DIR/s01e006.log"
run_job "$VIDEO_DIR/S01E007_Chia tay khi còn yêu.mp4" "$OUTPUT_DIR/s01e007.srt" "$OUTPUT_DIR/s01e007.log"
run_job "$VIDEO_DIR/S01E008_Mùa mưa trên đảo Jeju.mp4" "$OUTPUT_DIR/s01e008.srt" "$OUTPUT_DIR/s01e008.log"
run_job "$VIDEO_DIR/S01E009_Chuyện đời của hai Mi Ja.mp4" "$OUTPUT_DIR/s01e009.srt" "$OUTPUT_DIR/s01e009.log"

run_job "$VIDEO_DIR/S01E010_Biến số không thể dự đoán.mp4" "$OUTPUT_DIR/s01e010.srt" "$OUTPUT_DIR/s01e010.log"
run_job "$VIDEO_DIR/S01E011_Từ trong nghịch cảnh.mp4" "$OUTPUT_DIR/s01e011.srt" "$OUTPUT_DIR/s01e011.log"
run_job "$VIDEO_DIR/S01E012_Mừng về nhà.mp4" "$OUTPUT_DIR/s01e012.srt" "$OUTPUT_DIR/s01e012.log"

run_job "$VIDEO_DIR/S01E013_Tình yêu đơn phương đáng ghét đó.mp4" "$OUTPUT_DIR/s01e013.srt" "$OUTPUT_DIR/s01e013.log"

run_job "$VIDEO_DIR/S01E014_Khi nước mắt cạn.mp4" "$OUTPUT_DIR/s01e014.srt" "$OUTPUT_DIR/s01e014.log"


run_job "$VIDEO_DIR/S01E015_Hiệp lực nuôi rồng.mp4" "$OUTPUT_DIR/s01e015.srt" "$OUTPUT_DIR/s01e015.log"


run_job "$VIDEO_DIR/S01E016_Chào mừng đến Samdal-ri.mp4" "$OUTPUT_DIR/s01e016.srt" "$OUTPUT_DIR/s01e016.log"

echo "All jobs completed."