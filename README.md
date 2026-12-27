# Hướng dẫn chuẩn bị Model SCRL (SceneSegmentation-SCRL)

Các file checkpoint/model nặng trong `nmt/SceneSegmentation-SCRL/SceneSeg/output/` đã được đưa vào `.gitignore` để không đẩy lên Git. Trước khi chạy pipeline dịch phụ đề theo cảnh (`nmt/translate_srt_scene_1.py`), cần tải các model đã pre-train và fine-tune theo hướng dẫn từ `nmt/SceneSegmentation-SCRL/README.md`.

## 1. Tải Checkpoint (Models)

Từ bảng **Models** trong [`nmt/SceneSegmentation-SCRL/README.md`](./nmt/SceneSegmentation-SCRL/README.md), tải các checkpoint từ Google Drive (khuyến nghị bản **w/ ImageNet-1k**):

| Initialization | AP | F1 | Config File | STEP 1 (Pre-training) | STEP 2 (Embeddings) | STEP 3 (Fine-tuning) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| w/o ImageNet-1k | 55.16 | 51.32 | `SCRL_pretrain_without_imagenet1k.yaml` | [ckp and log](https://drive.google.com/drive/folders/1ZYg9PFRU_lt3G5qJrldkguA52T2oxErR?usp=sharing) | [embeddings](https://drive.google.com/drive/folders/1uen_HP3BZu8bcrPBikkgV3j9wzUjQ0C1?usp=sharing) | [ckps and log](https://drive.google.com/drive/folders/1rJbOnVbqTdPmnh2grIkePXOmwpNELnrK?usp=sharing) |
| w/ ImageNet-1k | 56.65 | 52.45 | `SCRL_pretrain_with_imagenet1k.yaml` | [ckp and log](https://drive.google.com/drive/folders/1BG5ZLqrPKKGTtDIZj8aps_QuWc6K3c3V?usp=sharing) | [embeddings](https://drive.google.com/drive/folders/1NFvGhkvRxpmEJYNjRnwp3ybuHQaG25gW?usp=sharing) | [ckps and log](https://drive.google.com/drive/folders/1dE0JFi-MDua70_CgI1CvyLNRnhwLjaUV?usp=sharing) |

*(Tùy chọn)* Nếu tự pre-train từ đầu, tải thêm weights ResNet-50 ImageNet-1k ([resnet50-19c8e357.pth](https://download.pytorch.org/models/resnet50-19c8e357.pth)) và lưu vào `nmt/SceneSegmentation-SCRL/pretrain/`.

## 2. Đặt file vào đúng thư mục

Sau khi tải về, giải nén (nếu là file `.zip`) và đặt các file vào thư mục `nmt/SceneSegmentation-SCRL/SceneSeg/output/` như sau:

```text
nmt/SceneSegmentation-SCRL/SceneSeg/output/
├── checkpoint_0099.pth.tar          # Encoder checkpoint (từ STEP 1: Pre-training)
└── checkpoints/
    ├── checkpoint.pth.tar
    └── model_best.pth.tar           # SceneSeg BiLSTM checkpoint (từ STEP 3: Fine-tuning)
```

> **Lưu ý:** Mặc định `nmt/translate_srt_scene_1.py` đọc hai biến môi trường `SCRL_ENCODER_CKPT` (`.../SceneSeg/output/checkpoint_0099.pth.tar`) và `SCRL_SEG_CKPT` (`.../SceneSeg/output/checkpoints/model_best.pth.tar`). Nếu file giải nén bị lồng thêm một thư mục `checkpoints/checkpoints/model_best.pth.tar`, hãy di chuyển ra `checkpoints/model_best.pth.tar` hoặc cấu hình lại `SCRL_SEG_CKPT` trong `.env`.

## 3. Các bước sử dụng gốc từ SCRL (tham khảo)

1. **STEP 1: Encoder Pre-training**
   ```bash
   cd nmt/SceneSegmentation-SCRL
   python pretrain_main.py --config ./config/SCRL_pretrain_default.yaml
   ```
   Checkpoint, config và log sẽ được lưu tại `./output/`.

2. **STEP 2: Feature Extraction**
   ```bash
   python extract_embeddings.py $CKP_PATH --shot_img_path $SHOT_PATH --Type all --gpu-id 0
   ```
   Embeddings (`.pkl`) và log sẽ được lưu tại `./embeddings/`.

3. **STEP 3: Video Scene Segmentation Evaluation**
   ```bash
   cd SceneSeg
   python main.py \
       -train $TRAIN_PKL_PATH \
       -test  $TEST_PKL_PATH \
       -val   $VAL_PKL_PATH \
       --seq-len 40 \
       --gpu-id 0
   ```
   Checkpoints và log sẽ được lưu tại `./SceneSeg/output/`.
