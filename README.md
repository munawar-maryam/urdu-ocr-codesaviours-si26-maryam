# Urdu OCR Text Extraction | Code Saviours SI-26

## What it does
An early prototype that tries to read Urdu text from images, built during my machine learning internship. It covers the whole pipeline: preparing images, fine-tuning a model, measuring it and putting it online. **It isn't accurate yet** (see Results).

## Why this matters
Reading Urdu automatically is difficult because of how complex the Nastaliq script is. A tool that does it well would make printed Urdu documents searchable and editable.

## Live Demo & Walkthrough
* **Live App:** [https://huggingface.co/spaces/Maryam657775/urdu-ocr-codesaviours-si26-maryam](https://huggingface.co/spaces/Maryam657775/urdu-ocr-codesaviours-si26-maryam)
* **Video Demo:** 
https://github.com/user-attachments/assets/4775f985-aed6-4239-9836-f8b7cf4649a6

## How it works
This project utilizes a fine-tuned version of the TrOCR (Transformer-based Optical Character Recognition) architecture. The model takes an image of Urdu text, processes it with an image transformer, and produces a string of Urdu characters using a language model head. 

## Results
| Test | Character Error Rate (lower is better) |
|---|---|
| Week 4, 40 held-out images | 119% |
| Week 5, all 200 images (including the ones it was trained on) | 87% |

Most characters are still read wrongly. The model was fine-tuned on only 160 labelled images (40 more were kept for testing), so the next step is a much larger dataset.

## How to run locally
```bash
pip install gradio transformers torch safetensors pillow
python app.py
```

Built by: Maryam Munawar | Code Saviours SI-26 | 2026
