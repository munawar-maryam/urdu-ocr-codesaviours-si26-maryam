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
| Test | Character Error Rate (lower is better) | Images read exactly right |
|---|---|---|
| Original TrOCR, before Urdu training, 40 held-out images | 99% | 0 of 40 |
| Fine-tuned model, 40 held-out images | 88% | 0 of 40 |
| Fine-tuned model, all 200 images (including the ones it was trained on) | 87% | not counted |

After training, the model writes in Urdu letters instead of English ones, but most of the letters are still wrong. It was fine-tuned on only 160 labelled images, so the next step is a much larger dataset.

<sub>The first two rows are calculated from the predictions printed in the Week 4 notebook, over all characters together. Predictions there were cut off at about 20 to 30 tokens. The 1.19 average printed in that notebook belongs to the first row: those predictions are in English, which shows the original model was loaded.</sub>

## How to run locally
```bash
pip install gradio transformers torch safetensors pillow
python app.py
```

Built by: Maryam Munawar | Code Saviours SI-26 | 2026
