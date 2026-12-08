import json
import math
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


LIST_FIELDS = ("available", "required", "preferred", "excluded", "allergens")
NUMBER_FIELDS = ("max_minutes", "max_calories")

EXTRACTION_PROMPT = (
    "Извлеки условия для рецепта. Верни JSON с полями available, required, "
    "preferred, excluded, allergens, max_minutes, max_calories. "
    "Для отсутствующих списков верни [], для неизвестного времени и калорий — null. В списках ни в коем случае null не должно находиться в списках."
    "Не добавляй условия от себя. "
    "available содержит только продукты, которые уже есть у пользователя. "
    "required содержит то, что он явно требует добавить. "
    "preferred содержит необязательные пожелания. excluded содержит запреты. "
    "allergens заполняй только при прямом упоминании аллергии. "
    "Если аллергия не упомянута, allergens должен быть []. "
    "Сохраняй названия продуктов из запроса, не подменяй их другими. "
    "Выведи только JSON без объяснений."
)

RECIPE_PROMPT = """
Ты кулинарный помощник. Отвечай по-русски. Предложи один рецепт на одну порцию.
Используй исходный запрос и JSON с условиями как данные о пожеланиях пользователя.
available — продукты в наличии. required — обязательные продукты или требования.
preferred — пожелания. excluded — запреты. allergens — указанные аллергены.
max_minutes — предел общего времени. max_calories — предел ккал на порцию.
null означает, что ограничение не задано. Пустой список означает отсутствие
явно перечисленных условий в этом поле.
Соблюдай запреты и учитывай аллергены, включая состав соусов и приправ.
Если условия противоречат друг другу, задай уточняющий вопрос.
Учитывай способ приготовления и другие пожелания из исходного запроса.
Старайся использовать доступные продукты. Дополнительные продукты явно отметь.
Напиши название блюда, ингредиенты с количеством, нумерованные шаги,
время подготовки и приготовления. Указанную калорийность обозначай как
приблизительную оценку. Пиши коротко и последовательно.
""".strip()


def load_model(adapter_dir):
    adapter_dir = Path(adapter_dir)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Не найден adapter_config.json в {adapter_dir}")
    if not torch.cuda.is_available():
        raise RuntimeError("Для этого примера требуется доступная NVIDIA CUDA.")

    adapter_config = PeftConfig.from_pretrained(str(adapter_dir))
    compute_dtype = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        adapter_config.base_model_name_or_path,
        revision=adapter_config.revision,
        quantization_config=quantization,
        dtype=compute_dtype,
        device_map={"": 0},
    )
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    model = PeftModel.from_pretrained(
        base_model, str(adapter_dir), is_trainable=False
    )
    model.eval()
    model.config.use_cache = True
    return model, tokenizer


def generate_text(model, tokenizer, messages, max_new_tokens):
    """Преобразуем диалог в токены и получаем текст нового ответа."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt, return_tensors="pt", add_special_tokens=False
    ).to("cuda:0")
    if inputs["input_ids"].shape[1] > 2048:
        raise ValueError("Для этого примера сократите запрос до 2048 токенов.")

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer_tokens = output[0, inputs["input_ids"].shape[1]:]
    eos_ids = model.generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    if (
        len(answer_tokens) >= max_new_tokens
        and answer_tokens[-1].item() not in (eos_ids or [])
    ):
        raise ValueError(
            "Ответ достиг ограничения длины. "
            "Упростите запрос или увеличьте max_new_tokens."
        )
    return tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()


def parse_constraints(text):
    """Проверяем JSON и типы полей. Смысл ответа оцениваем отдельно."""
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        cleaned = "\n".join(cleaned.splitlines()[1:-1]).strip()

    constraints = json.loads(cleaned)
    expected_fields = set(LIST_FIELDS + NUMBER_FIELDS)
    if not isinstance(constraints, dict) or set(constraints) != expected_fields:
        raise ValueError("JSON должен содержать ровно семь полей из инструкции.")

    for field in LIST_FIELDS:
        values = constraints[field]
        if not isinstance(values, list) or any(
            not isinstance(value, str) or not value.strip() for value in values
        ):
            raise ValueError(f"Поле {field} должно содержать список непустых строк.")

    for field in NUMBER_FIELDS:
        value = constraints[field]
        if value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Поле {field} должно содержать положительное число или null.")

    required = {value.strip().casefold() for value in constraints["required"]}
    forbidden = {
        value.strip().casefold()
        for value in constraints["excluded"] + constraints["allergens"]
    }
    conflicts = required & forbidden
    if conflicts:
        raise ValueError(
            "Продукты одновременно обязательны и запрещены: "
            + ", ".join(sorted(conflicts))
        )

    return constraints


def extract_constraints(model, tokenizer, user_request):
    """Вызываем модель с включённым обученным адаптером."""
    messages = [
        {"role": "system", "content": EXTRACTION_PROMPT},
        {"role": "user", "content": user_request},
    ]
    raw_answer = generate_text(model, tokenizer, messages, max_new_tokens=512)
    try:
        return parse_constraints(raw_answer)
    except ValueError as error:
        raise ValueError(
            f"Не удалось разобрать ограничения: {error}\n"
            f"Исходный ответ модели:\n{raw_answer}"
        ) from error


def create_recipe(model, tokenizer, user_request, constraints):
    """Передаём условия базовой Qwen и получаем рецепт."""
    constraints_json = json.dumps(constraints, ensure_ascii=False, indent=2)
    messages = [
        {"role": "system", "content": RECIPE_PROMPT},
        {
            "role": "user",
            "content": (
                f"Исходный запрос:\n{user_request}\n\n"
                f"Распознанные условия JSON:\n{constraints_json}"
            ),
        },
    ]
    with model.disable_adapter():
        return generate_text(model, tokenizer, messages, max_new_tokens=900)


def main():
    project_dir = Path(__file__).resolve().parent.parent
    print("Загружаем модель и адаптер...")
    model, tokenizer = load_model(project_dir / "recipe-adapter")
    print("Модель готова. Введите запрос или слово 'выход'.")

    while True:
        user_request = input("\nВаш запрос: ").strip()
        if user_request.lower() in ("выход", "exit"):
            break
        if not user_request:
            continue

        try:
            constraints = extract_constraints(model, tokenizer, user_request)
            print("\nРаспознанные условия:")
            print(json.dumps(constraints, ensure_ascii=False, indent=2))
            print("\nСоставляем рецепт...")
            recipe = create_recipe(model, tokenizer, user_request, constraints)
            print("\n" + recipe)
        except ValueError as error:
            print(f"\nОшибка обработки запроса: {error}")


if __name__ == "__main__":
    main()
