import os
import torch
import librosa
import numpy as np
import pandas as pd
import evaluate
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoProcessor,
    AutoModelForAudioClassification,
    TrainingArguments,
    Trainer,
    DefaultDataCollator
)

from dotenv import load_dotenv

import warnings
warnings.filterwarnings("ignore", category=Warning) 

load_dotenv()

# --- Configuration ---
MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
TARGET_SAMPLE_RATE = 16000
MAX_DURATION_S = 10.0  # Truncate/pad all clips to 10 seconds
OUTPUT_DIR = os.getenv("AST_MODEL")
BATCH_SIZE = 8         # Reduce if you get CUDA OOM errors
NUM_EPOCHS = 3
LEARNING_RATE = 3e-5
# ---------------------

def main():
    # --- 0. Set up GPU ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Available GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # --- 1. Load Custom Dataset ---
    print("Loading datasets from CSVs...")
    dataset = load_dataset('csv', data_files={'train': 'train.csv', 'test': 'val.csv'}, cache_dir="./.cache")

    # --- 2. Load Label Mappings ---
    # We need to re-create the label mappings from the split script
    df = pd.read_csv("train.csv")
    label2id = dict(zip(df['style'], df['label']))
    id2label = dict(zip(df['label'], df['style']))
    num_labels = len(label2id)

    print(f"Found {num_labels} unique labels.")

    # --- 3. Load Pre-trained Processor ---
    # The processor converts raw audio into the model's expected input (mel spectrogram)
    print(f"Loading processor for {MODEL_ID}...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    # --- 4. Preprocessing Function ---
    def preprocess_function(examples):
        audio_arrays = []
        for path in examples["file_path"]:
            try:
                # Load and resample audio
                y, sr = librosa.load(path, sr=TARGET_SAMPLE_RATE, mono=True)
                yt, _ = librosa.effects.trim(y, top_db=50, ref=1.0)
                if yt.size / y.size < 0.95:
                    # print(f"Max: {y.max():0.1f} {yt.size/y.size*100.0:5.1f}% {yt.size} {path}")
                    pass
                y = yt
                
                # Truncate or pad to MAX_DURATION_S
                total_samples = int(MAX_DURATION_S * TARGET_SAMPLE_RATE)
                if len(y) > total_samples:
                    idx_randomize = np.random.randint(0, len(y) // 2 - total_samples) + len(y) // 4
                    y = y[idx_randomize:idx_randomize + total_samples]
                else:
                    y = np.pad(y, (0, total_samples - len(y)), 'constant')
                
                audio_arrays.append(y)
            except Exception as e:
                print(f"Error loading {path}: {e}. Skipping with silent audio.")
                audio_arrays.append(np.zeros(int(MAX_DURATION_S * TARGET_SAMPLE_RATE), dtype=np.float32))
        
        # Use the processor to create the 'input_values' (spectrogram)
        inputs = processor(
            audio_arrays, 
            sampling_rate=TARGET_SAMPLE_RATE, 
            return_tensors="pt"
        )
        
        # 'input_values' needs to be (batch_size, num_mel_bins, num_frames)
        # The processor returns it as (batch_size, num_frames, num_mel_bins)
        # We must permute it.
        inputs["input_values"] = inputs["input_values"].permute(0, 2, 1)

        # Pass along the labels
        inputs["labels"] = examples["label"]
        return inputs

    print("Mapping preprocessing function to dataset...")
    # This will take time. It's processing all your audio files.
    # Set batched=True to process multiple items at once
    processed_dataset = dataset.map(
        preprocess_function, 
        batched=True, 
        batch_size=BATCH_SIZE, 
        remove_columns=["file_path", "style", "label"]
    )
    
    print("Dataset mapping complete.")

    # --- 5. Load Pre-trained Model ---
    print(f"Loading pre-trained model {MODEL_ID}...")
    # We load the classification model.
    # We provide our new labels and set ignore_mismatched_sizes=True.
    # This will discard the pre-trained 527-class head and
    # initialize a new, untrained 20-class (or whatever) head.
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_ID,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        ignore_mismatched_sizes=True, # This is the key!
    )

    # --- 6. Define Metrics and Training ---
    
    # Standard data collator. Pads batches dynamically.
    data_collator = DefaultDataCollator()
    
    # Load accuracy metric
    accuracy = evaluate.load("accuracy")

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        # Get the class with the highest probability
        predictions = np.argmax(predictions, axis=1)
        return accuracy.compute(predictions=predictions, references=labels)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LEARNING_RATE,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=NUM_EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_steps=10,
        fp16=torch.cuda.is_available(),  # Enable mixed precision training on GPU
        dataloader_num_workers=4,  # Parallel data loading
        # torch_compile_backend="ipex",
        # use_ipex=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=processed_dataset["train"],
        eval_dataset=processed_dataset["test"],
        tokenizer=processor, # The 'processor' acts as the tokenizer here
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # --- 7. Start Training ---
    print("\n--- Starting Fine-Tuning Training ---")
    trainer.train()
    print("--- Training Complete ---")

    # --- 8. Save the Final Model ---
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"Fine-tuned model saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
