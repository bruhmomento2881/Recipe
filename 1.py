import torch
from datasets import load_dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

model_id = "Qwen/Qwen2.5-1.5B-Instruct"
use_bf16 = torch.cuda.is_bf16_supported()
compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

tokenizer = AutoTokenizer.from_pretrained(model_id)
quantization = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=compute_dtype,
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=quantization,
    device_map={"": 0},
)
model = prepare_model_for_kbit_training(model)
model.config.use_cache = False

data = load_dataset("json", data_files={
    "train": "train.jsonl",
    "validation": "validation.jsonl",
})
adapter = LoraConfig(
    task_type="CAUSAL_LM",
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules="all-linear",
)
settings = SFTConfig(
    output_dir="recipe-training",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=8,
    learning_rate=0.0001,
    max_length=512,
    completion_only_loss=True,
    bf16=use_bf16,
    fp16=not use_bf16,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    report_to="none",
)
trainer = SFTTrainer(
    model=model,
    args=settings,
    train_dataset=data["train"],
    eval_dataset=data["validation"],
    processing_class=tokenizer,
    peft_config=adapter,
)
trainer.train()
trainer.save_model("recipe-adapter")
tokenizer.save_pretrained("recipe-adapter")

messages = [
    data["train"][0]["prompt"][0],  # Та же системная инструкция
    {"role": "user", "content":
        ""},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to("cuda")
trainer.model.eval()
with torch.inference_mode():
    output = trainer.model.generate(
        **inputs, max_new_tokens=160, do_sample=False
    )
answer = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True))