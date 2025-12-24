#!/usr/bin/env python3
"""
Prepare Audio Spectrogram Transformer model for ONNX Runtime with INT8 quantization.

This script:
1. Converts the PyTorch AST model to ONNX format
2. Applies INT8 dynamic quantization for CPU inference
3. Saves the quantized model usable with ONNX Runtime
4. Verifies the model works correctly
"""

import os
import numpy as np
from pathlib import Path
from optimum.onnxruntime import ORTModelForAudioClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoFeatureExtractor
import librosa

# --- Configuration ---
model_checkpoint = "./ast-finetuned-all-styles"
onnx_quantized_path = "./ast_onnx_int8"

# --- Model Preparation ---

print(f"Loading and exporting model from {model_checkpoint} to ONNX...")

# Load the feature extractor (audio models use feature extractors, not tokenizers)
feature_extractor = AutoFeatureExtractor.from_pretrained(model_checkpoint)

# Load and export model to ONNX format
# export=True will convert PyTorch -> ONNX
ort_model = ORTModelForAudioClassification.from_pretrained(
    model_checkpoint, 
    export=True
)

print("ONNX model exported successfully.")

# --- Quantization ---

print("Creating INT8 dynamic quantization configuration...")
# Dynamic quantization: quantizes weights to INT8, keeps activations in float
# Skip Conv layers to avoid ConvInteger ops that aren't supported

from optimum.onnxruntime.configuration import QuantizationConfig
from onnxruntime.quantization import QuantFormat, QuantType

quantization_config = QuantizationConfig(
    is_static=False,
    format=QuantFormat.QDQ,
    mode="IntegerOps",  # Use IntegerOps mode
    activations_dtype=QuantType.QUInt8,
    weights_dtype=QuantType.QInt8,
    per_channel=False,
    reduce_range=False,
    operators_to_quantize=["MatMul", "Add", "Mul"],  # Only quantize these ops, skip Conv
)

# Create quantizer
print("Quantizing model to INT8...")
quantizer = ORTQuantizer.from_pretrained(ort_model)

# Apply quantization
quantizer.quantize(
    save_dir=onnx_quantized_path,
    quantization_config=quantization_config,
)

# Save the feature extractor
feature_extractor.save_pretrained(onnx_quantized_path)
print(f"Quantized ONNX model and feature extractor saved to {onnx_quantized_path}")

# --- Verification ---

print("\nVerifying quantized ONNX model...")

# Reload the quantized model (specify the quantized file name)
quantized_model = ORTModelForAudioClassification.from_pretrained(
    onnx_quantized_path,
    file_name="model_quantized.onnx"
)
quantized_extractor = AutoFeatureExtractor.from_pretrained(onnx_quantized_path)

# Test with synthetic audio or a real file
print("Running test inference...")

# Generate a synthetic test audio (10 seconds at 16kHz)
sample_rate = 16000
duration = 10
test_audio = np.random.randn(sample_rate * duration).astype(np.float32)

# Or load a real audio file if available:
# test_audio, sample_rate = librosa.load("path/to/test.mp3", sr=16000, mono=True)

# Preprocess
inputs = quantized_extractor(
    test_audio, 
    sampling_rate=sample_rate, 
    return_tensors="pt"
)

# Run inference
outputs = quantized_model(**inputs)
logits = outputs.logits

# Get predictions
predicted_class_idx = logits.argmax(-1).item()
predicted_label = quantized_model.config.id2label[predicted_class_idx]

print(f"✓ Test inference successful!")
print(f"  Predicted class: {predicted_label} (index: {predicted_class_idx})")
print(f"  Logits shape: {logits.shape}")
print(f"  First 5 logits: {logits[0][:5].tolist()}")

# Get model size
model_path = Path(onnx_quantized_path) / "model_quantized.onnx"
if model_path.exists():
    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"  Quantized model size: {size_mb:.2f} MB")

print("\n=== ONNX Runtime Model Ready ===")
print(f"Model saved to: {onnx_quantized_path}")
print("\nUsage example:")
print("  from optimum.onnxruntime import ORTModelForAudioClassification")
print("  from transformers import AutoFeatureExtractor")
print(f"  model = ORTModelForAudioClassification.from_pretrained('{onnx_quantized_path}')")
print(f"  extractor = AutoFeatureExtractor.from_pretrained('{onnx_quantized_path}')")