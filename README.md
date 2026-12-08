# Gemma Labs

This repository contains hands-on labs for **Gemma 4** (as well as earlier Gemma models, PaliGemma, and Google Cloud Gemini Platform deployments):

* **Local Inference (`inference-local/`)**:
  * [inference_gemma4_unsloth.ipynb](inference-local/inference_gemma4_unsloth.ipynb): Multimodal inference (text, image, and audio) with **Gemma 4-E4B-IT** (4-bit quantized) using Unsloth.
* **Local Fine-tuning (`tuning-local/`)**:
  * [qlora_gemma4_unsloth.ipynb](tuning-local/qlora_gemma4_unsloth.ipynb): QLoRA fine-tuning of **Gemma 4-E2B-IT** on `mlabonne/FineTome-100k` using Unsloth.
* **Cloud Run GPU Inference (`inference-cloudrun-gpu/`)**:
  * [Dockerfile](inference-cloudrun-gpu/Dockerfile): Serving Gemma with Ollama on **Cloud Run** with an NVIDIA L4 GPU.
* **PaliGemma (`inference-paligemma/`)**:
  * [Segmentation_and_Detection_with_PaliGemma.ipynb](inference-paligemma/Segmentation_and_Detection_with_PaliGemma.ipynb): Object detection and segmentation with **PaliGemma**.
* **Gemini Platform Training (`tuning-vertexai/`)**:
  * [custom_training.py](tuning-vertexai/custom_training.py), [trainer.py](tuning-vertexai/trainer.py), [Dockerfile](tuning-vertexai/Dockerfile): Fine-tuning **Gemma 1-7B** (8.54B parameters) with 4-bit [NF4](https://arxiv.org/abs/2305.14314) QLoRA on a `g2-standard-12` (1x NVIDIA L4 GPU) in **Vertex AI Training**.
* **Archive (`archive/`)**:
  * Previous labs and scripts for Gemma 1, CodeGemma, Gemma 2, Gemma 3, and Gemma 3n.


## The model: Gemma 4

[Gemma 4](https://ai.google.dev/gemma) is Google DeepMind's family of lightweight, state-of-the-art open-weight multimodal models built from the same research and technology used to create the Gemini models. Gemma 4 is released under the permissive **Apache 2.0 license**.

Gemma 4 models are engineered for high intelligence-per-parameter efficiency, advanced multi-step reasoning, agentic workflows (native system prompts, function calling, and structured JSON output), coding, and multilingual support across **over 140 languages**.

Key capabilities:
* **Multimodal**: Native support for text and variable-resolution image/video inputs across all variants, plus **native audio input** on E2B, E4B, and 12B.
* **Configurable Reasoning**: Built-in thinking mode (`enable_thinking` / `<|think|>`) for step-by-step reasoning before generating the final answer.
* **Long Context & Hybrid Attention**: Interleaved local sliding-window and global attention with Proportional RoPE (p-RoPE), supporting **128K** context on edge models and **256K** on larger models.
* **Edge & Local Efficiency**: Per-Layer Embeddings (PLE) on edge variants, Quantization-Aware Training (QAT) checkpoints, and Multi-Token Prediction (MTP) support.

Available sizes:

* **Gemma 4 E2B** (~2.3B active / ~5.1B total incl. PLE, 128K context — text, image, video, audio)
* **Gemma 4 E4B** (~4B effective, 128K context — text, image, video, audio)
* **Gemma 4 12B** (Dense, 256K context — text, image, video, audio)
* **Gemma 4 26B A4B** (Mixture-of-Experts, 25.2B total / 3.8B active, 256K context — text, image, video)
* **Gemma 4 31B** (Dense, 256K context — text, image, video)

Gemma 4 instruction-tuned turn format:
```xml
<bos><|turn>user
Hello<turn|>
<|turn>model
Hey there!<turn|>
```



## References

* [Gemma Documentation](https://ai.google.dev/gemma)
* Codelab: [Showcasing Agile Safety Classifiers with Gemma](https://codelabs.developers.google.com/codelabs/responsible-ai/agile-classifiers)     
* Codelab: [Using LIT to Analyze Gemma Models in Keras](https://codelabs.developers.google.com/codelabs/responsible-ai/lit-gemma)
* Medium article: [Host Your Own System 1 Decision Model: Serving DiffusionGemma 26B on the Gemini Enterprise Agent Platform](https://medium.com/google-cloud/host-your-own-system-1-decision-model-serving-diffusiongemma-26b-on-the-gemini-enterprise-agent-f8bbdaf9ddf8)
