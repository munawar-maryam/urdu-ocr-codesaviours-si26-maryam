# Urdu OCR Text Extraction | Code Saviours SI-26

## What it does
An Optical Character Recognition (OCR) pipeline that instantly extracts digital text from images of Urdu documents.

## Why this matters
Digitizing Urdu text is a notoriously difficult problem due to the complexity of the Nastaliq script. This tool bridges the gap, allowing physical Urdu documents to be digitized, searched, and edited instantly without manual data entry.

## Live Demo & Walkthrough
* **Live App:** [https://huggingface.co/spaces/Maryam657775/urdu-ocr-codesaviours-si26-maryam](https://huggingface.co/spaces/Maryam657775/urdu-ocr-codesaviours-si26-maryam)
* **Video Demo:** 
https://github.com/user-attachments/assets/4775f985-aed6-4239-9836-f8b7cf4649a6

## How it works
This project utilizes a fine-tuned version of the TrOCR (Transformer-based Optical Character Recognition) architecture. The model takes an image of Urdu text as input, processes the visual features using an image transformer, and decodes those features into a sequential string of Urdu characters using a language model head. 

## Results
* Successfully fine-tuned and deployed on Hugging Face Spaces with robust extraction capabilities for standard Urdu fonts.
* Training loss decreased steadily across epochs, dropping from an initial batch high of 17.2922 down to an average final epoch loss of 3.5272.
```bash python app.py ```bash
Built by: Maryam Munawar | Code Saviours SI-26 | 2026

## How to run locally
```bash
pip install gradio transformers torch safetensors pillow
