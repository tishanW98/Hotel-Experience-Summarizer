import os
import re
import random
import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSeq2SeqLM,
    Trainer, TrainingArguments, DataCollatorForSeq2Seq
)
from peft import get_peft_model, LoraConfig, TaskType
import evaluate

# --------- SETTINGS ----------
MODEL_NAME = "facebook/bart-large-cnn"
HF_REPO = "your-username/bart-hotel-summary"  # 👈 change this to your HF repo
EPOCHS = 3
BATCH_SIZE = 2
LEARNING_RATE = 2e-4
# -----------------------------

# Download NLTK
nltk.download("stopwords")
nltk.download("wordnet")
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)


def load_dataset():
    df = pd.read_csv("tripadvisor_hotel_reviews.csv",
                     quotechar='"', doublequote=True)
    df["clean_review"] = df["Review"].apply(preprocess_text)
    df["word_count"] = df["clean_review"].apply(lambda x: len(x.split()))
    df = df[(df["word_count"] >= 50) & (df["word_count"] <= 200)]
    df = df.sample(n=8000, random_state=42).reset_index(drop=True)

    grouped = []
    for i in range(0, len(df), 5):
        chunk = df.iloc[i:i+5]["Review"].tolist()
        if len(chunk) == 5:
            grouped.append(" ".join(chunk))
    grouped_df = pd.DataFrame({"reviews": grouped})

    return grouped_df


def tokenize_dataset(grouped_df, tokenizer):
    dataset = Dataset.from_pandas(grouped_df[["reviews", "summary"]])

    def preprocess(batch):
        inputs = tokenizer(batch["reviews"], max_length=512,
                           truncation=True, padding="max_length")
        outputs = tokenizer(
            batch["summary"], max_length=128, truncation=True, padding="max_length")
        inputs["labels"] = outputs["input_ids"]
        return inputs
    return dataset.map(preprocess, batched=True, remove_columns=["reviews", "summary"])


def main():
    grouped_df = load_dataset()

    # Bootstrap labels using base summarizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    from transformers import pipeline
    summarizer = pipeline("summarization", model=MODEL_NAME,
                          device=0 if torch.cuda.is_available() else -1)

    summaries = []
    for text in grouped_df["reviews"].tolist():
        prompt = "Summarize the following hotel reviews into 2-3 sentences with pros and cons:\n"
        safe_text = tokenizer.decode(tokenizer.encode(
            prompt + text, truncation=True, max_length=1024), skip_special_tokens=True)
        summary = summarizer(safe_text, max_length=120,
                             min_length=40, do_sample=False)[0]["summary_text"]
        summaries.append(summary)

    grouped_df["summary"] = summaries
    grouped_df.to_csv("hotel_summary_dataset_v2.csv", index=False)

    dataset = tokenize_dataset(grouped_df, tokenizer)
    train_test = dataset.train_test_split(test_size=0.1, seed=42)

    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # Apply LoRA for efficient fine-tuning
    peft_config = LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.1,
    )
    model = get_peft_model(model, peft_config)

    training_args = TrainingArguments(
        output_dir="./results",
        evaluation_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        save_total_limit=2,
        fp16=False,
        push_to_hub=True,  # 👈 Push to HF Hub
        hub_model_id=HF_REPO
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_test["train"],
        eval_dataset=train_test["test"],
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
    )

    trainer.train()
    trainer.push_to_hub()

    # Quick Eval
    rouge = evaluate.load("rouge")
    pipe = pipeline("summarization", model=model, tokenizer=tokenizer)
    preds = [pipe(t, max_length=120, min_length=40)[0]["summary_text"]
             for t in grouped_df["reviews"][:20]]
    refs = grouped_df["summary"][:20].tolist()
    print(rouge.compute(predictions=preds, references=refs))


if __name__ == "__main__":
    main()
