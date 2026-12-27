# #!/usr/bin/env python3
# import os
# import re
# import torch
# import pandas as pd
# import sacrebleu
# from tqdm import tqdm
# from datasets import load_dataset, DatasetDict
# from transformers import (
#     AutoModelForCausalLM,
#     AutoTokenizer,
#     BitsAndBytesConfig,
#     EarlyStoppingCallback,
#     TrainerCallback,
# )
# from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
# from trl import SFTConfig, SFTTrainer

# os.environ["TMPDIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/tmp"
# os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/inductor"
# os.environ["TRITON_CACHE_DIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/triton"
# os.environ["HF_HOME"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/hf"
# os.environ["CUDA_CACHE_PATH"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/cuda"

# for p in [
#     "/data/ndloc_bk/PDThi/NMT/finetune/cache/tmp",
#     "/data/ndloc_bk/PDThi/NMT/finetune/cache/inductor",
#     "/data/ndloc_bk/PDThi/NMT/finetune/cache/triton",
#     "/data/ndloc_bk/PDThi/NMT/finetune/cache/hf",
#     "/data/ndloc_bk/PDThi/NMT/finetune/cache/cuda",
#     "/data/ndloc_bk/PDThi/NMT/finetune/outputs",
#     "/data/ndloc_bk/PDThi/NMT/finetune/lora_model",
# ]:
#     os.makedirs(p, exist_ok=True)

# MAX_SEQ_LENGTH = 2048
# LOAD_IN_4BIT = True
# # GemmaX2-28-9B-v0.1: mô hình dịch dựa trên kiến trúc gemma2, do ModelSpace phát hành trên HF.
# # Đổi lại nếu bạn dùng checkpoint local hoặc bản khác (vd. GemmaX2-28-9B-Pretrain).
# MODEL_NAME = "xiaomi-research/GemmaX2-28-9B-v0.2"

# BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
# DATA_DIR = os.path.join(BASE_DIR, "final")
# OUTPUT_EXCEL_DIR = os.path.join(BASE_DIR, "sample_inference")
# os.makedirs(OUTPUT_EXCEL_DIR, exist_ok=True)

# TRAIN_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_train.json")
# VALIDATION_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_validation.json")
# TEST_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_test.json")

# ALPACA_PROMPT = """Below is an instruction for a translation task. Write a translation that accurately completes the request.

# ### Instruction:
# {}

# ### Input:
# {}

# ### Response:
# {}"""


# def setup_model_and_tokenizer():
#     print("Loading model and tokenizer...")
#     tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
#     if tokenizer.pad_token is None:
#         tokenizer.pad_token = tokenizer.eos_token
#     tokenizer.padding_side = "right"

#     bnb_config = None
#     if LOAD_IN_4BIT:
#         bnb_config = BitsAndBytesConfig(
#             load_in_4bit=True,
#             bnb_4bit_quant_type="nf4",
#             bnb_4bit_compute_dtype=torch.bfloat16,
#             bnb_4bit_use_double_quant=True,
#         )

#     model = AutoModelForCausalLM.from_pretrained(
#         MODEL_NAME,
#         quantization_config=bnb_config,
#         torch_dtype=torch.bfloat16,
#         device_map="auto",
#         attn_implementation="eager",  # gemma2 khuyến nghị "eager" khi dùng soft-capping/4-bit
#     )
#     model.config.use_cache = False

#     if LOAD_IN_4BIT:
#         model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
#     else:
#         model.gradient_checkpointing_enable()

#     lora_config = LoraConfig(
#         r=32,
#         lora_alpha=32,
#         target_modules=[
#             "q_proj", "k_proj", "v_proj", "o_proj",
#             "gate_proj", "up_proj", "down_proj",
#         ],
#         lora_dropout=0,
#         bias="none",
#         task_type="CAUSAL_LM",
#     )
#     model = get_peft_model(model, lora_config)
#     model.print_trainable_parameters()
#     return model, tokenizer


# _CLEAN_PUNCT_RE = re.compile(r"[.,!]")
# _WHITESPACE_RE = re.compile(r"\s+")


# def clean_input_text(s: str) -> str:
#     if not isinstance(s, str):
#         return s
#     s = _CLEAN_PUNCT_RE.sub("", s)
#     s = _WHITESPACE_RE.sub(" ", s)
#     return s.strip()


# def formatting_prompts_func(examples, tokenizer):
#     instructions = examples["instruction"]
#     inputs = examples["input"]
#     outputs = examples["output"]
#     texts = []
#     for instruction, input_text, output in zip(instructions, inputs, outputs):
#         text = ALPACA_PROMPT.format(instruction, input_text, output) + tokenizer.eos_token
#         texts.append(text)
#     return {"text": texts}


# def load_and_prepare_dataset(tokenizer):
#     print("Loading dataset...")
#     dataset = load_dataset(
#         "json",
#         data_files={
#             "train": TRAIN_DATA_PATH,
#             "validation": VALIDATION_DATA_PATH,
#             "test": TEST_DATA_PATH,
#         },
#     )

#     def map_clean_inputs(batch):
#         cleaned_inputs = [clean_input_text(x) for x in batch["input"]]
#         return {"input": cleaned_inputs}

#     dataset = dataset.map(map_clean_inputs, batched=True)
#     dataset = dataset.map(lambda x: formatting_prompts_func(x, tokenizer), batched=True)

#     val_set = dataset["validation"]
#     target_size = 700
#     if len(val_set) > target_size:
#         print(f"Selecting random {target_size} samples from {len(val_set)} validation samples...")
#         val_set = val_set.shuffle(seed=3407).select(range(target_size))
#     else:
#         print(f"Validation set has only {len(val_set)} samples -> using full set.")

#     dataset = DatasetDict({
#         "train": dataset["train"],
#         "validation": val_set,
#         "test": dataset["test"],
#     })
#     print(f"Final validation size: {len(dataset['validation'])}")
#     return dataset


# def generate_output(model, tokenizer, instruction, inp):
#     prompt = ALPACA_PROMPT.format(instruction, inp, "")
#     inputs = tokenizer(
#         prompt,
#         return_tensors="pt",
#         padding=True,
#         truncation=True,
#         max_length=MAX_SEQ_LENGTH,
#     ).to(model.device)
#     with torch.no_grad():
#         outputs = model.generate(
#             **inputs,
#             max_new_tokens=512,
#             temperature=0.7,
#             do_sample=False,
#             use_cache=True,
#             pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
#             no_repeat_ngram_size=4,
#         )
#     decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
#     if "### Response:" in decoded:
#         decoded = decoded.split("### Response:")[-1].strip()
#     if decoded.lower().startswith("vietnamese:"):
#         decoded = decoded[len("vietnamese:"):].strip()
#     return decoded


# def evaluate_model(model, tokenizer, dataset, split_name):
#     print(f"Evaluating on {split_name} set...")
#     data = dataset[split_name]
#     model.eval()
#     preds, refs, instructions, inputs = [], [], [], []
#     for sample in tqdm(data, desc=f"Generating on {split_name} set"):
#         pred = generate_output(model, tokenizer, sample["instruction"], sample["input"])
#         preds.append(pred)
#         refs.append(sample["output"])
#         instructions.append(sample["instruction"])
#         inputs.append(sample["input"])
#     sentence_bleus = [
#         sacrebleu.sentence_bleu(p, [r]).score
#         for p, r in zip(preds, refs)
#     ]
#     corpus_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
#     df = pd.DataFrame({
#         "instruction": instructions,
#         "input": inputs,
#         "reference": refs,
#         "prediction": preds,
#         "sentence_bleu": sentence_bleus,
#     })
#     df["corpus_bleu"] = corpus_bleu
#     print(f"✅ {split_name.upper()} corpus BLEU: {corpus_bleu:.4f}")
#     return df, corpus_bleu


# class CorpusBleuCallback(TrainerCallback):
#     def __init__(self, dataset, tokenizer):
#         self.dataset = dataset
#         self.tokenizer = tokenizer

#     def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
#         model.config.use_cache = True
#         _, bleu_val = evaluate_model(model, self.tokenizer, self.dataset, "validation")
#         model.config.use_cache = False
#         model.train()
#         if metrics is not None:
#             metrics["eval_corpus_bleu"] = float(bleu_val)
#         print(f"[Callback] Eval step {state.global_step} -> corpus BLEU = {bleu_val:.4f}")


# def train_model(model, tokenizer, dataset):
#     print("Starting training...")
#     early_stopping = EarlyStoppingCallback(early_stopping_patience=4)
#     bleu_cb = CorpusBleuCallback(dataset, tokenizer)
#     trainer = SFTTrainer(
#         model=model,
#         tokenizer=tokenizer,
#         train_dataset=dataset["train"],
#         eval_dataset=dataset["validation"],
#         dataset_text_field="text",
#         max_seq_length=MAX_SEQ_LENGTH,
#         dataset_num_proc=2,
#         packing=False,
#         args=SFTConfig(
#             per_device_train_batch_size=4,
#             per_device_eval_batch_size=8,
#             gradient_accumulation_steps=4,
#             warmup_ratio=0.1,
#             num_train_epochs=12,
#             learning_rate=1e-4,
#             logging_steps=20,
#             optim="adamw_8bit",
#             weight_decay=0.01,
#             max_grad_norm=1.0,
#             lr_scheduler_type="inverse_sqrt",
#             seed=3407,
#             bf16=True,
#             output_dir="/data/ndloc_bk/Thai/outputs",
#             report_to="none",
#             eval_strategy="epoch",
#             save_strategy="epoch",
#             save_total_limit=3,
#             save_safetensors=True,
#             load_best_model_at_end=True,
#             metric_for_best_model="eval_corpus_bleu",
#             greater_is_better=True,
#             gradient_checkpointing=True,
#             gradient_checkpointing_kwargs={"use_reentrant": False},
#         ),
#         callbacks=[bleu_cb, early_stopping],
#     )
#     gpu_stats = torch.cuda.get_device_properties(0)
#     start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
#     max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
#     print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
#     print(f"{start_gpu_memory} GB of memory reserved.")
#     trainer_stats = trainer.train()
#     used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
#     used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
#     print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
#     print(f"Peak reserved memory = {used_memory} GB.")
#     print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
#     return model, trainer_stats


# def save_model(model, tokenizer, output_dir="/data/ndloc_bk/Thai/lora_model"):
#     print(f"Saving model to {output_dir}...")
#     model.save_pretrained(output_dir)
#     tokenizer.save_pretrained(output_dir)
#     print(f"Model saved to {output_dir}")


# def main():
#     print("Starting GemmaX2-28-9B fine-tuning with transformers + peft (no unsloth)...")
#     model, tokenizer = setup_model_and_tokenizer()
#     dataset = load_and_prepare_dataset(tokenizer)
#     print("\nSample from dataset:")
#     print(dataset["train"][0]["text"][:500] + "...")
#     trained_model, _ = train_model(model, tokenizer, dataset)
#     trained_model.config.use_cache = True
#     val_df, val_bleu = evaluate_model(trained_model, tokenizer, dataset, "validation")
#     test_df, test_bleu = evaluate_model(trained_model, tokenizer, dataset, "test")
#     valid_path = os.path.join(OUTPUT_EXCEL_DIR, "valid_bleu_results.xlsx")
#     test_path = os.path.join(OUTPUT_EXCEL_DIR, "test_bleu_results.xlsx")
#     val_df.to_excel(valid_path, index=False)
#     test_df.to_excel(test_path, index=False)
#     print(f"\n📘 Validation results saved to: {valid_path}")
#     print(f"📘 Test results saved to: {test_path}")
#     print(f"Validation BLEU: {val_bleu:.4f} | Test BLEU: {test_bleu:.4f}")

#     train_subset_size = 3500
#     train_split = dataset["train"]
#     if len(train_split) <= train_subset_size:
#         train_subset = train_split
#     else:
#         train_subset = train_split.shuffle(seed=3407).select(range(train_subset_size))
#     train_subset_ds = DatasetDict({"train_subset": train_subset})
#     train_subset_df, train_subset_bleu = evaluate_model(
#         trained_model,
#         tokenizer,
#         train_subset_ds,
#         "train_subset",
#     )
#     train_subset_path = os.path.join(
#         OUTPUT_EXCEL_DIR,
#         "train_subset_3500_bleu_results.xlsx"
#     )
#     train_subset_df.to_excel(train_subset_path, index=False)
#     print(f"\n📘 Train subset (n={len(train_subset)}) results saved to: {train_subset_path}")
#     print(f"Train subset BLEU (3500 random samples): {train_subset_bleu:.4f}")
#     save_model(trained_model, tokenizer)
#     print("\n🎉 Training and evaluation completed successfully!")


# if __name__ == "__main__":
#     main()

import os
import re
import torch
import pandas as pd
import sacrebleu
from tqdm import tqdm
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    EarlyStoppingCallback,
    TrainerCallback,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

os.environ["TMPDIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/tmp"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/inductor"
os.environ["TRITON_CACHE_DIR"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/triton"
os.environ["HF_HOME"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/hf"
os.environ["CUDA_CACHE_PATH"] = "/data/ndloc_bk/PDThi/NMT/finetune/cache/cuda"

for p in [
    "/data/ndloc_bk/PDThi/NMT/finetune/cache/tmp",
    "/data/ndloc_bk/PDThi/NMT/finetune/cache/inductor",
    "/data/ndloc_bk/PDThi/NMT/finetune/cache/triton",
    "/data/ndloc_bk/PDThi/NMT/finetune/cache/hf",
    "/data/ndloc_bk/PDThi/NMT/finetune/cache/cuda",
    "/data/ndloc_bk/PDThi/NMT/finetune/outputs",
    "/data/ndloc_bk/PDThi/NMT/finetune/lora_model",
]:
    os.makedirs(p, exist_ok=True)

MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True
# GemmaX2-28-9B-v0.1: mô hình dịch dựa trên kiến trúc gemma2, do ModelSpace phát hành trên HF.
# Đổi lại nếu bạn dùng checkpoint local hoặc bản khác (vd. GemmaX2-28-9B-Pretrain).
MODEL_NAME = "xiaomi-research/GemmaX2-28-9B-v0.2"

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DATA_DIR = os.path.join(BASE_DIR, "final")
OUTPUT_EXCEL_DIR = os.path.join(BASE_DIR, "sample_inference")
os.makedirs(OUTPUT_EXCEL_DIR, exist_ok=True)

TRAIN_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_train.json")
VALIDATION_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_validation.json")
TEST_DATA_PATH = os.path.join(DATA_DIR, "gemma_sft_test.json")

ALPACA_PROMPT = """Below is an instruction for a translation task. Write a translation that accurately completes the request.

### Instruction:
{}

### Input:
{}

### Response:
{}"""


def setup_model_and_tokenizer():
    print("Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = None
    if LOAD_IN_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",  # gemma2 khuyến nghị "eager" khi dùng soft-capping/4-bit
    )
    model.config.use_cache = False

    if LOAD_IN_4BIT:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=32,
        lora_alpha=32,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


_CLEAN_PUNCT_RE = re.compile(r"[.,!]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_input_text(s: str) -> str:
    if not isinstance(s, str):
        return s
    s = _CLEAN_PUNCT_RE.sub("", s)
    s = _WHITESPACE_RE.sub(" ", s)
    return s.strip()


def formatting_prompts_func(examples, tokenizer):
    instructions = examples["instruction"]
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    for instruction, input_text, output in zip(instructions, inputs, outputs):
        text = ALPACA_PROMPT.format(instruction, input_text, output) + tokenizer.eos_token
        texts.append(text)
    return {"text": texts}


def load_and_prepare_dataset(tokenizer):
    print("Loading dataset...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": TRAIN_DATA_PATH,
            "validation": VALIDATION_DATA_PATH,
            "test": TEST_DATA_PATH,
        },
    )

    def map_clean_inputs(batch):
        cleaned_inputs = [clean_input_text(x) for x in batch["input"]]
        return {"input": cleaned_inputs}

    dataset = dataset.map(map_clean_inputs, batched=True)
    dataset = dataset.map(lambda x: formatting_prompts_func(x, tokenizer), batched=True)

    val_set = dataset["validation"]
    target_size = 700
    if len(val_set) > target_size:
        print(f"Selecting random {target_size} samples from {len(val_set)} validation samples...")
        val_set = val_set.shuffle(seed=3407).select(range(target_size))
    else:
        print(f"Validation set has only {len(val_set)} samples -> using full set.")

    dataset = DatasetDict({
        "train": dataset["train"],
        "validation": val_set,
        "test": dataset["test"],
    })
    print(f"Final validation size: {len(dataset['validation'])}")
    return dataset


def generate_output(model, tokenizer, instruction, inp):
    prompt = ALPACA_PROMPT.format(instruction, inp, "")
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=MAX_SEQ_LENGTH,
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.7,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            no_repeat_ngram_size=4,
        )
    decoded = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "### Response:" in decoded:
        decoded = decoded.split("### Response:")[-1].strip()
    if decoded.lower().startswith("vietnamese:"):
        decoded = decoded[len("vietnamese:"):].strip()
    return decoded


def evaluate_model(model, tokenizer, dataset, split_name):
    print(f"Evaluating on {split_name} set...")
    data = dataset[split_name]
    model.eval()
    preds, refs, instructions, inputs = [], [], [], []
    for sample in tqdm(data, desc=f"Generating on {split_name} set"):
        pred = generate_output(model, tokenizer, sample["instruction"], sample["input"])
        preds.append(pred)
        refs.append(sample["output"])
        instructions.append(sample["instruction"])
        inputs.append(sample["input"])
    sentence_bleus = [
        sacrebleu.sentence_bleu(p, [r]).score
        for p, r in zip(preds, refs)
    ]
    corpus_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    df = pd.DataFrame({
        "instruction": instructions,
        "input": inputs,
        "reference": refs,
        "prediction": preds,
        "sentence_bleu": sentence_bleus,
    })
    df["corpus_bleu"] = corpus_bleu
    print(f"✅ {split_name.upper()} corpus BLEU: {corpus_bleu:.4f}")
    return df, corpus_bleu


class CorpusBleuCallback(TrainerCallback):
    def __init__(self, dataset, tokenizer):
        self.dataset = dataset
        self.tokenizer = tokenizer

    def on_evaluate(self, args, state, control, model=None, metrics=None, **kwargs):
        model.config.use_cache = True
        _, bleu_val = evaluate_model(model, self.tokenizer, self.dataset, "validation")
        model.config.use_cache = False
        model.train()
        if metrics is not None:
            metrics["eval_corpus_bleu"] = float(bleu_val)
        print(f"[Callback] Eval step {state.global_step} -> corpus BLEU = {bleu_val:.4f}")


def train_model(model, tokenizer, dataset):
    print("Starting training...")
    early_stopping = EarlyStoppingCallback(early_stopping_patience=4)
    bleu_cb = CorpusBleuCallback(dataset, tokenizer)
    sft_config = SFTConfig(
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        gradient_accumulation_steps=4,
        warmup_ratio=0.1,
        num_train_epochs=4,
        learning_rate=1e-4,
        logging_steps=20,
        optim="adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        lr_scheduler_type="inverse_sqrt",
        seed=3407,
        bf16=True,
        output_dir="/data/ndloc_bk/Thai/outputs",
        report_to="none",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,
        save_safetensors=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_corpus_bleu",
        greater_is_better=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_text_field="text",
        max_length=MAX_SEQ_LENGTH,
        dataset_num_proc=2,
        packing=False,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=sft_config,
        callbacks=[bleu_cb, early_stopping],
    )
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"GPU = {gpu_stats.name}. Max memory = {max_memory} GB.")
    print(f"{start_gpu_memory} GB of memory reserved.")
    trainer_stats = trainer.train()
    used_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    used_memory_for_lora = round(used_memory - start_gpu_memory, 3)
    print(f"{trainer_stats.metrics['train_runtime']} seconds used for training.")
    print(f"Peak reserved memory = {used_memory} GB.")
    print(f"Peak reserved memory for training = {used_memory_for_lora} GB.")
    return model, trainer_stats


def save_model(model, tokenizer, output_dir="/data/ndloc_bk/Thai/lora_model"):
    print(f"Saving model to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")


def main():
    print("Starting GemmaX2-28-9B fine-tuning with transformers + peft (no unsloth)...")
    model, tokenizer = setup_model_and_tokenizer()
    dataset = load_and_prepare_dataset(tokenizer)
    print("\nSample from dataset:")
    print(dataset["train"][0]["text"][:500] + "...")
    trained_model, _ = train_model(model, tokenizer, dataset)
    trained_model.config.use_cache = True
    val_df, val_bleu = evaluate_model(trained_model, tokenizer, dataset, "validation")
    test_df, test_bleu = evaluate_model(trained_model, tokenizer, dataset, "test")
    valid_path = os.path.join(OUTPUT_EXCEL_DIR, "valid_bleu_results.xlsx")
    test_path = os.path.join(OUTPUT_EXCEL_DIR, "test_bleu_results.xlsx")
    val_df.to_excel(valid_path, index=False)
    test_df.to_excel(test_path, index=False)
    print(f"\n📘 Validation results saved to: {valid_path}")
    print(f"📘 Test results saved to: {test_path}")
    print(f"Validation BLEU: {val_bleu:.4f} | Test BLEU: {test_bleu:.4f}")

    train_subset_size = 3500
    train_split = dataset["train"]
    if len(train_split) <= train_subset_size:
        train_subset = train_split
    else:
        train_subset = train_split.shuffle(seed=3407).select(range(train_subset_size))
    train_subset_ds = DatasetDict({"train_subset": train_subset})
    train_subset_df, train_subset_bleu = evaluate_model(
        trained_model,
        tokenizer,
        train_subset_ds,
        "train_subset",
    )
    train_subset_path = os.path.join(
        OUTPUT_EXCEL_DIR,
        "train_subset_3500_bleu_results.xlsx"
    )
    train_subset_df.to_excel(train_subset_path, index=False)
    print(f"\n📘 Train subset (n={len(train_subset)}) results saved to: {train_subset_path}")
    print(f"Train subset BLEU (3500 random samples): {train_subset_bleu:.4f}")
    save_model(trained_model, tokenizer)
    print("\n🎉 Training and evaluation completed successfully!")


if __name__ == "__main__":
    main()