import os
import torch
import numpy as np
import re
import random
import pandas as pd
from tqdm import tqdm 
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset, DatasetDict, load_from_disk
from transformers import (
    WhisperFeatureExtractor, 
    WhisperTokenizer, 
    WhisperProcessor,
    WhisperForConditionalGeneration,
    WhisperConfig,
    GenerationConfig,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    EarlyStoppingCallback,
    TrainerCallback
)

# [LoRA] Import thêm peft
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    TaskType,
    get_peft_model_state_dict
)

import jiwer
import evaluate
from dataclasses import dataclass
from typing import Any, Dict, List, Union
import gc
import librosa
import json
import warnings
from huggingface_hub import login
from datasets import load_dataset, DatasetDict, Audio
import unicodedata

from pathlib import Path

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

os.environ["WANDB_DISABLED"] = "true"
if not os.environ.get("HF_TOKEN"):
    warnings.warn("HF_TOKEN is not set. Please define HF_TOKEN in .env or environment variables.")

print("again_5_LoRA (10+3)")
random.seed(42)
print("push model", flush=True)
warnings.filterwarnings("ignore")
print("try_full_lora")

# Configuration
MODEL_NAME = "openai/whisper-large-v2"
OUTPUT_DIR = str(BASE_DIR / "ASR_ckpt" / "large_v2_base_film_gameshow")  # [LoRA] đổi output dir
CHECKPOINT_DIR = None  # [LoRA] Đặt đường dẫn checkpoint nếu muốn resume, hoặc None để train từ đầu
MAX_INPUT_LENGTH = 30.0  # seconds
MAX_TARGET_LENGTH = 320  # tokens
CACHE_FOLDER = os.getenv("HF_CACHE_DIR", str(ROOT_DIR / "cache"))
S2T_MERGED_DIR = Path(os.getenv("S2T_MERGED_DIR", str(BASE_DIR / "s2t_merged")))
TS_RE = re.compile(r"(<\|\s*\d+(?:\.\d+)?\s*\|>)")

# [LoRA] Cấu hình LoRA
LORA_R = 32                # rank của LoRA (thường 8, 16, 32, 64)
LORA_ALPHA = 64            # alpha = 2 * r là thông lệ phổ biến
LORA_DROPOUT = 0.05
# Các module của Whisper Encoder+Decoder để áp dụng LoRA
# q_proj, v_proj là tối thiểu; thêm k_proj, out_proj để tốt hơn
LORA_TARGET_MODULES = ["q_proj", "v_proj", "k_proj", "out_proj"]

train_cers = []
eval_cers = []
best_test_cer = 100.0


# ===================== TEXT PROCESSING =====================

def clean_text_only(s: str) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFC", s)
    music_symbols = [
        "♪", "♫", "♬", "♩", "♭", "♮", "♯",
        "🎵", "🎶", "🎼", "♪♪", "♫♫",
        "[Music]", "[music]", "(Music)", "(music)", "[MUSIC]", "(MUSIC)",
        "🎤", "🎧", "🎹"
    ]
    for sym in music_symbols:
        s = s.replace(sym, " ")
    s = re.sub(r"\[.*?music.*?\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\(.*?music.*?\)", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[.*?playing.*?\]", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"\[.*?singing.*?\]", " ", s, flags=re.IGNORECASE)
    trans = {
        ord("，"): " ", ord("。"): " ", ord("？"): "?",
        ord("！"): " ", ord("…"): " ", ord("·"): " "
    }
    s = s.translate(trans)
    s = re.sub(r"[-–—]+", " ", s)
    s = re.sub(r"[^\w\s가-힣?]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"\s+\?", "?", s)
    s = re.sub(r"\?{2,}", "?", s)
    s = re.sub(r"\?(?=\S)", "? ", s)
    return s.strip()


def clean_transcript(s: str) -> str:
    if not s:
        return ""
    # s = re.sub(r"\|>\s+<\|", "|><|", s)

    def process_block(match):
        block = match.group(0)
        if block.startswith("<|") and block.endswith("|>"):
            return block
        block = re.sub(r"[.,?!:;\"'*–—\-_]+", " ", block)
        block = re.sub(r"\s+", " ", block)
        return block.strip()

    s = re.sub(r"<\|.*?\|>|[^<]+", process_block, s)
    s = re.sub(r"(<\|.*?\|>)\s+", r"\1", s)
    s = re.sub(r"\s+(<\|.*?\|>)", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def strip_timestamps(s: str) -> str:
    if s is None: return ""
    s = TS_RE.sub("", s)
    s = s.replace("<|ko|>", "")
    s = s.replace("<|transcribe|>", "")
    s = s.replace("<|startoftext|>", "")
    s = s.replace("<|endoftext|>", "")
    s = s.replace("<|notimestamps|>", "")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_punctuation(s: str) -> str:
    if s is None: return ""
    s = re.sub(r"[^\w\s가-힣]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ===================== FINE-TUNER CLASS =====================

class WhisperFineTuner:
    def __init__(self, model_name: str, output_dir: str):
        self.model_name = model_name
        self.output_dir = output_dir
        
        print(f"Initializing Whisper LoRA fine-tuning with {model_name}")
        
        self.feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name, cache_dir=CACHE_FOLDER)
        self.tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-large-v2", cache_dir=CACHE_FOLDER)
        self.processor = WhisperProcessor.from_pretrained("openai/whisper-large-v2", cache_dir=CACHE_FOLDER)
        
        config = WhisperConfig.from_pretrained("openai/whisper-large-v2")
        config.dropout = 0.1

        # [LoRA] Load base model - KHÔNG freeze toàn bộ như trước
        self.model = WhisperForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=CACHE_FOLDER,
            config=config
        )
        
        # [LoRA] Freeze toàn bộ model trước, sau đó LoRA sẽ unfreeze các adapter layer
        for param in self.model.parameters():
            param.requires_grad = False
        
        # [LoRA] Với Whisper, cần đặt use_cache=False vì dùng gradient checkpointing
        self.model.config.use_cache = False

        # [LoRA] Tắt forced_decoder_ids trong model.generate() để tương thích với peft
        # (peft wrapper đôi khi conflict với forced_decoder_ids)
        self.model.config.forced_decoder_ids = self.processor.get_decoder_prompt_ids(
            language="ko",
            task="transcribe",
            no_timestamps=False
        )
        self.model.generation_config.forced_decoder_ids = self.model.config.forced_decoder_ids
        self.model.config.suppress_tokens = self.processor.tokenizer.all_special_ids

        # [LoRA] Tạo LoRA config và wrap model
        lora_config = LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            target_modules=LORA_TARGET_MODULES,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            # TaskType.SEQ_2_SEQ_LM phù hợp với Whisper (encoder-decoder)
            task_type=None,
        )
        
        self.model = get_peft_model(self.model, lora_config)
        self.model.config.use_cache = False
        self.model.enable_input_require_grads()
        # [LoRA] In số lượng tham số trainable vs total
        self.model.print_trainable_parameters()
        
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"Model loaded with LoRA successfully!")
        print(f"Vocabulary size: {len(self.tokenizer)}")
        print(f"Max input length: {MAX_INPUT_LENGTH}s")
        print(f"Max target length: {MAX_TARGET_LENGTH} tokens")

    def prepare_dataset(self, dataset_dict):
        for split in ["train", "valid", "test"]:
            if dataset_dict[split] is None:
                continue
            dataset_dict[split] = dataset_dict[split].map(
                self.preprocess_function,
                remove_columns=dataset_dict[split].column_names,
                num_proc=1,
                desc=f"Processing {split}"
            )
        return dataset_dict

    def preprocess_function(self, batch):
        audio = batch["audio"]["array"]
        sampling_rate = batch["audio"]["sampling_rate"]
        
        if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        
        if sampling_rate != self.feature_extractor.sampling_rate:
            audio = librosa.resample(
                audio, 
                orig_sr=sampling_rate, 
                target_sr=self.feature_extractor.sampling_rate
            )
    
        input_features = self.feature_extractor(
            audio, 
            sampling_rate=self.feature_extractor.sampling_rate
        ).input_features[0]
        
        transcription = clean_transcript(batch["sentence"])
        
        start_token_id = self.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
        lang_token_id = self.tokenizer.convert_tokens_to_ids("<|ko|>")
        task_token_id = self.tokenizer.convert_tokens_to_ids("<|transcribe|>")
        end_token_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")

        transcription_tokens = self.tokenizer(
            transcription,
            add_special_tokens=False,
            truncation=True,
            max_length=MAX_TARGET_LENGTH
        ).input_ids
        
        labels = [start_token_id, lang_token_id, task_token_id] + transcription_tokens + [end_token_id]

        vocab_size = len(self.tokenizer)
        if any(t >= vocab_size for t in labels if t >= 0):
            print(f"WARNING: Out-of-vocab token found! Max token: {max(labels)}, Vocab size: {vocab_size}")
            labels = [t for t in labels if t < vocab_size]

        return {
            "input_features": input_features,
            "labels": labels
        }


# ===================== DATA COLLATOR =====================

@dataclass
class WhisperDataCollator:
    processor: Any
    decoder_start_token_id: int

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")
        
        original_pad_token_id = self.processor.tokenizer.pad_token_id
        if hasattr(self.processor.tokenizer, 'unk_token_id') and self.processor.tokenizer.unk_token_id is not None:
            temp_pad_token_id = self.processor.tokenizer.unk_token_id
        else:
            temp_pad_token_id = 0
        
        self.processor.tokenizer.pad_token_id = temp_pad_token_id
        
        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        self.processor.tokenizer.pad_token_id = original_pad_token_id
        
        if (labels[:, 0] == self.decoder_start_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch


# ===================== METRICS =====================

def compute_metrics(eval_pred, processor):
    pred_ids = eval_pred.predictions
    label_ids = eval_pred.label_ids
    label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
    pred_str = processor.tokenizer.batch_decode(pred_ids, skip_special_tokens=True)
    label_str = processor.tokenizer.batch_decode(label_ids, skip_special_tokens=True)
    cer_metric = evaluate.load("cer")
    cer = 100 * cer_metric.compute(predictions=pred_str, references=label_str)
    return {"cer": cer}


# ===================== CALLBACK =====================

class SampleGenerationCallback(TrainerCallback):
    def __init__(self, processor, train_dataset, eval_dataset, output_folder="./result", data_collator=None):
        self.processor = processor
        self.train_dataset = train_dataset.shuffle(seed=42).select(range(min(len(train_dataset), 100)))
        self.train_dataset_film = train_dataset.select(range(min(len(train_dataset), 100)))
        self.eval_dataset = eval_dataset.select(range(min(len(eval_dataset), 400)))
        # self.raw_dataset = raw_dataset
        self.output_folder = output_folder   
        self.data_collator = data_collator
        
    def _run_inference(self, dataset, model, split_name=""):
        predicts_nor, references_nor = [], []
        predicts_org, references_org = [], []
        cers = []
        
        # Chinh batch_size = 1 de ko gap loi khi padding
        loader = DataLoader(
            dataset,
            batch_size=1,
            collate_fn=self.data_collator,
            shuffle=False
        )
        
        for batch_idx, batch in enumerate(tqdm(loader)):
            input_features = batch["input_features"].to(model.device)
            
            if isinstance(input_features, list):
                input_features = torch.tensor(input_features)
            elif not isinstance(input_features, torch.Tensor):
                input_features = torch.tensor(input_features)
            
            # 2. LẤY VÀ ÉP KIỂU EOS_TOKEN_ID VỀ SỐ NGUYÊN ĐỂ SỬA BUG THƯ VIỆN
            gen_config = getattr(model, "generation_config", None)
            eos_token_id = getattr(gen_config, "eos_token_id", None) or getattr(model.config, "eos_token_id", 50257)
            
            if isinstance(eos_token_id, (list, tuple)):
                eos_token_id = eos_token_id[0]
            elif hasattr(eos_token_id, "item"): # Nếu là một Tensor
                eos_token_id = eos_token_id.item()
            eos_token_id = int(eos_token_id) # Đảm bảo 100% là kiểu int thuần túy
            
            try:
                # Bat eval de ko bi drop_out
                model.eval()
                with torch.no_grad():
                    # [LoRA] Gọi generate qua peft model wrapper
                    pred_ids = model.generate(
                        input_features,
                        language="ko",
                        task="transcribe",
                        return_timestamps=True,
                        max_length=MAX_TARGET_LENGTH,
                        do_sample=False,
                        eos_token_id=eos_token_id # <--- TRUYỀN BIẾN INT ĐÃ ÉP KIỂU VÀO ĐÂY
                    )

                transcriptions = self.processor.batch_decode(
                    pred_ids, 
                    decode_with_timestamps=True, 
                    skip_special_tokens=True
                )
                labels = batch["labels"]

                for i in range(len(transcriptions)):
                    transcription = transcriptions[i]
                    cleaned_transcription = clean_transcript(strip_timestamps(transcription))

                    label_ids = [l for l in labels[i].tolist() if l != -100]
                    ref = self.processor.decode(label_ids, decode_with_timestamps=True, skip_special_tokens=True)
                    cleaned_ref = clean_transcript(strip_timestamps(ref))

                    cer = jiwer.cer(cleaned_ref, cleaned_transcription)

                    predicts_nor.append(cleaned_transcription)
                    references_nor.append(cleaned_ref)
                    predicts_org.append(transcription)
                    references_org.append(ref)
                    cers.append(cer)

                    if batch_idx < 1:
                        print(f"{split_name} eval sample {i}:", flush=True)
                        print(f"Token ids: {pred_ids[i]}", flush=True)
                        print("Ref :", ref, flush=True)
                        print("Pred:", transcription, flush=True)
                # [LoRA] Quan trọng: sau khi inference xong, phải gọi model.train() lại để bật dropout cho các batch tiếp theo
                model.train()
            except Exception as e:
                # print(f"\nError processing batch {batch_idx}: {str(e)}", flush=True)
                # print(batch, flush=True)
                # torch.cuda.empty_cache()
                # continue
                import traceback # Thêm dòng này
                
                print(f'\n{"="*40}')
                print(f"LỖI TẠI BATCH {batch_idx}")
                print(f'{"="*40}')
                
                # Hàm này sẽ in ra chi tiết file/hàm bên trong thư viện gây ra lỗi
                traceback.print_exc() 
                
                torch.cuda.empty_cache()
                continue

        return predicts_nor, references_nor, predicts_org, references_org, cers

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        global best_test_cer
        os.makedirs(self.output_folder, exist_ok=True)
        current_epoch = state.epoch

        # --- Train eval ---
        print("Evaluation train_dataset", flush=True)
        pn, rn, po, ro, cers = self._run_inference(self.train_dataset, model, "Train")
        cer_score = evaluate.load("cer").compute(predictions=pn, references=rn)
        print(f"[Train] CER (Normalized): {cer_score}")
        train_cers.append(cer_score)
        pd.DataFrame({"predict": po, "reference": ro, "cer": cers}).to_csv(
            f"{self.output_folder}/train_data_result_epoch_{current_epoch}.csv",
            index=False, encoding="utf-8"
        )

        # # --- Train #Alive sample eval ---
        # print("Evaluation train_dataset_film (alive samples)", flush=True)
        # pn, rn, po, ro, cers = self._run_inference(self.train_dataset_film, model, "Train_Alive")
        # cer_score = evaluate.load("cer").compute(predictions=pn, references=rn)
        # print(f"[Train_Alive] CER (Normalized): {cer_score}")
        # pd.DataFrame({"predict": po, "reference": ro, "wer": cers}).to_csv(
        #     f"{self.output_folder}/train_alive_data_result_epoch_{current_epoch}.csv",
        #     index=False, encoding="utf-8"
        # )
        
        # --- Eval eval ---
        print("Evaluation test_dataset", flush=True)
        pn, rn, po, ro, cers = self._run_inference(self.eval_dataset, model, "Eval")
        cer_score = evaluate.load("cer").compute(predictions=pn, references=rn)
        print(f"[Eval] CER (Normalized): {cer_score}")

        if cer_score < best_test_cer:
            best_test_cer = cer_score
            best_dir = f"{self.output_folder}/best_model"
            os.makedirs(best_dir, exist_ok=True)

            # [LoRA] Lưu chỉ LoRA adapter weights (rất nhỏ, ~vài MB)
            model.save_pretrained(best_dir)
            self.processor.save_pretrained(best_dir)
            print(f"New best LoRA model saved with CER: {best_test_cer:.4f}")

        eval_cers.append(cer_score)
        pd.DataFrame({"predict": po, "reference": ro, "wer": cers}).to_csv(
            f"{self.output_folder}/eval_data_result_epoch_{current_epoch}.csv",
            index=False, encoding="utf-8"
        )
        print(f"Saved eval result epoch {current_epoch}", flush=True)

    def on_train_end(self, args, state, control, model=None, **kwargs):
        results = {"train_cers": train_cers, "test_cers": eval_cers}
        with open(f"{self.output_folder}/cer_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)


# ===================== MAIN =====================

def main():
    # Loai bo nhung phim trong danh sach khoi tap train
    # EXCLUSIVE = ["Carter", "Wonderland", "Believer 2", "Gyeongseong Creature", "Svaha  The Sixth Finger", "Dream"]
    EXCLUSIVE = []
    print(">>> Loading dataset...")
    ds1 = load_dataset("PThi35/S2T_Korean_Merge_2_fixed4")
    
    ds2 = load_from_disk(str(S2T_MERGED_DIR))
    ds2 = load_dataset(
        "parquet",
        data_files={
            "train": str(S2T_MERGED_DIR / "data" / "train*.parquet"),
        },
    )
    ds2 = ds2.filter(lambda x: x['tag'] == "gameshow")
    ds2['train'] = ds2['train'].rename_column("Audio", "audio")
    
    lst = ds1['train'].column_names
    print(lst)

    remove_columns = [
        col for col in ds2['train'].column_names
        if col not in lst
    ]
    
    # Xóa cột thừa
    ds2['train'] = ds2['train'].remove_columns(remove_columns) 
    
    print(ds2['train']['audio'][:10])
    
    ds3 = load_dataset("PThi35/Additional_Data")["train"]
    ds3 = ds3.add_column(
        "vi_text", [""]*(len(ds2))
    )
    
    ds = DatasetDict()
    # ds['train'] = ds2['train']
    ds['train'] = concatenate_datasets([ds1['train'], ds2['train'], ds3])
    ds['valid'] = ds1['valid']
    ds['test']  = ds1['test']
    
    print("Dataset loaded successfully!")

    def is_long_enough(example):
        return example['duration'] <= 30

    def is_valid_to_train(example):
        return not any(example['movie_name'].startswith(p) for p in EXCLUSIVE)
    
    print("Length before filter:")
    for split in ["train", "valid", "test"]:
        print(f"  {split}: {len(ds[split])}")
        
    common_voice = DatasetDict({
        "train": ds["train"].filter(is_long_enough, num_proc=2),
        "valid": ds["valid"].filter(is_long_enough),
        "test": ds["test"].filter(is_long_enough).select(range(1))  # [LoRA] Chỉ dùng 100 samples test để đánh giá nhanh hơn,
    })
    
    # raw_common_voice = common_voice.copy()

    print("Length after filter:")
    for split in ["train", "valid", "test"]:
        print(f"  {split}: {len(common_voice[split])}")

    print(">> Print to check dataset\n")
    for row in common_voice['train'].select(range(1)):
        print(row)

    for split in common_voice:
        if common_voice[split] is None:
            continue
        if "korean_text" in common_voice[split].column_names:
            common_voice[split] = common_voice[split].rename_column("korean_text", "sentence")
        common_voice[split] = common_voice[split].cast_column("audio", Audio(sampling_rate=16000))
        print(f"Cast column audio for {split} completed!")

    print("\nStarting Whisper LoRA Fine-tuning")
    print(f"Model: {MODEL_NAME}")
    print(f"Output directory: {OUTPUT_DIR}")
    
    fine_tuner = WhisperFineTuner(MODEL_NAME, OUTPUT_DIR)
    
    print("\n" + "="*50)
    print("PREPARING DATASET")
    print("="*50)
    dataset = fine_tuner.prepare_dataset(common_voice)
    print(dataset)

    # [LoRA] decoder_start_token_id lấy từ base model (vẫn accessible qua peft wrapper)
    data_collator = WhisperDataCollator(
        processor=fine_tuner.processor,
        decoder_start_token_id=fine_tuner.model.config.decoder_start_token_id
    )

    # Check batch
    print("Check a data batch: ")
    dataloader = DataLoader(
        common_voice['train'],
        batch_size=4,
        collate_fn=data_collator,
    )
    batch = next(iter(dataloader))
    print(f"input_features shape : {batch['input_features'].shape}")
    print(f"labels shape         : {batch['labels'].shape}")
    print(f"labels max value     : {batch['labels'][batch['labels'] != -100].max()}")
    print(f"batch: {batch}")
    # [LoRA] Training arguments - một số thay đổi so với full fine-tuning
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR + "/checkpoints",
        per_device_train_batch_size=4,       # [LoRA] Tăng được batch size vì ít param hơn
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,                  # [LoRA] LR cao hơn full FT (thường 1e-4 ~ 3e-4)
        warmup_ratio=0.1,
        num_train_epochs=3,                 # [LoRA] Thường cần ít epoch hơn (5-10 epochs là đủ)
        evaluation_strategy="no",
        logging_steps=100,
        save_total_limit=5,
        save_strategy="epoch",
        load_best_model_at_end=False,
        max_grad_norm=1.0,
        push_to_hub=False,
        report_to=None,
        fp16=True,
        generation_max_length=MAX_TARGET_LENGTH,
        predict_with_generate=True,
        # [LoRA] Quan trọng: tắt gradient checkpointing nếu gặp lỗi với peft
        # gradient_checkpointing=True,  # Bật nếu cần tiết kiệm VRAM hơn nữa
    )
    
    print("\n" + "="*50)
    print("TRAINING CONFIGURATION (LoRA)")
    print("="*50)
    print(f"LoRA rank (r)             : {LORA_R}")
    print(f"LoRA alpha                : {LORA_ALPHA}")
    print(f"LoRA target modules       : {LORA_TARGET_MODULES}")
    print(f"Batch size per device     : {training_args.per_device_train_batch_size}")
    print(f"Gradient accumulation     : {training_args.gradient_accumulation_steps}")
    print(f"Effective batch size      : {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
    print(f"Learning rate             : {training_args.learning_rate}")
    print(f"Number of epochs          : {training_args.num_train_epochs}")
    print(f"FP16                      : {training_args.fp16}")
    
    trainer = Seq2SeqTrainer(
        model=fine_tuner.model,
        args=training_args,
        train_dataset=dataset["train"],
        data_collator=data_collator,
        compute_metrics=None,
        tokenizer=fine_tuner.processor.feature_extractor,
        callbacks=[SampleGenerationCallback(
            fine_tuner.processor,
            train_dataset=dataset["train"],
            eval_dataset=dataset["valid"],
            # raw_dataset = raw_common_voice,
            output_folder=OUTPUT_DIR + "/results_epoch",
            data_collator=data_collator
        )]
    )
    
    print("\n" + "="*50)
    print("STARTING LORA TRAINING")
    print("="*50)
    
    try:
        checkpoint_dir = CHECKPOINT_DIR  # [LoRA] Đặt None nếu train từ đầu

        # Uncomment nếu muốn resume từ checkpoint LoRA:
        try:
            if checkpoint_dir:
                with open(f"{OUTPUT_DIR}/results_epoch/cer_results.json", "r") as f:
                    data = json.load(f)
                global best_test_cer
                train_cers.extend(data["train_cers"])
                eval_cers.extend(data["test_cers"])
                best_test_cer = min(eval_cers)
        except Exception as e:
            print(e)
            
        train_result = trainer.train(resume_from_checkpoint=checkpoint_dir)
        
        trainer.save_state()
        
        # [LoRA] Lưu LoRA adapter weights (không phải toàn bộ model)
        lora_save_dir = os.path.join(OUTPUT_DIR, "lora_adapter_final")
        fine_tuner.model.save_pretrained(lora_save_dir)
        fine_tuner.processor.save_pretrained(lora_save_dir)
        print(f"\n[LoRA] LoRA adapter saved to: {lora_save_dir}")
        
        print("\n" + "="*50)
        print("TRAINING COMPLETED")
        print("="*50)
        print(f"Training loss: {train_result.training_loss:.4f}")
        print(f"Training steps: {train_result.global_step}")
        
        with open(os.path.join(OUTPUT_DIR, "training_results.json"), "w") as f:
            json.dump(train_result.metrics, f, indent=2)
        
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current state...")
        lora_save_dir = os.path.join(OUTPUT_DIR, "lora_adapter_interrupted")
        fine_tuner.model.save_pretrained(lora_save_dir)
        fine_tuner.processor.save_pretrained(lora_save_dir)
        
    except Exception as e:
        print(f"\nTraining failed: {str(e)}")
        try:
            trainer.save_state()
        except:
            pass
        raise e

    fine_tuner.processor.save_pretrained(OUTPUT_DIR)
    fine_tuner.tokenizer.save_pretrained(OUTPUT_DIR)
    
    print(f"\nModel saved to: {OUTPUT_DIR}")
    print("LoRA Fine-tuning completed!")
    
    print("\nMerging LoRA adapter into full model...")

    # Path chứa best adapter
    best_adapter_path = OUTPUT_DIR + "/results_epoch/best_model"

    # Load lại base Whisper
    base_model = WhisperForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        cache_dir=CACHE_FOLDER
    )

    # Load adapter
    merged_model = PeftModel.from_pretrained(
        base_model,
        best_adapter_path
    )

    # Merge LoRA weights vào model gốc
    merged_model = merged_model.merge_and_unload()

    # Save full merged model
    full_model_path = OUTPUT_DIR + "/full_model"

    merged_model.save_pretrained(full_model_path)
    fine_tuner.processor.save_pretrained(full_model_path)

    print(f"Full merged model saved to: {full_model_path}")
    del trainer, fine_tuner
    torch.cuda.empty_cache()
    gc.collect()


# ===================== INFERENCE HELPER =====================
# [LoRA] Hàm tiện ích để load lại model sau khi train

def load_lora_model_for_inference(base_model_name, lora_adapter_dir, cache_folder=CACHE_FOLDER):
    """
    Load base Whisper model + LoRA adapter để inference.
    
    Usage:
        model, processor = load_lora_model_for_inference(
            "openai/whisper-medium",
            "./ASR_ckpt/.../lora_adapter_final"
        )
        inputs = processor(audio, return_tensors="pt")
        pred = model.generate(**inputs)
    """
    processor = WhisperProcessor.from_pretrained(lora_adapter_dir)
    base_model = WhisperForConditionalGeneration.from_pretrained(
        base_model_name,
        cache_dir=cache_folder
    )
    # Merge LoRA weights vào base model (nhanh hơn khi inference)
    model = PeftModel.from_pretrained(base_model, lora_adapter_dir)
    model = model.merge_and_unload()   # Merge để loại bỏ overhead của peft
    model.eval()
    print(f"Loaded and merged LoRA model from {lora_adapter_dir}")
    return model, processor


if __name__ == "__main__":
    main()