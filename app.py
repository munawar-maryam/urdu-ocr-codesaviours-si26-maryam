import gradio as gr
from transformers import RobertaTokenizerFast, ViTImageProcessor, TrOCRProcessor, VisionEncoderDecoderModel, VisionEncoderDecoderConfig
import torch
from safetensors.torch import load_file

base_model_path = 'microsoft/trocr-base-printed'

tokenizer = RobertaTokenizerFast.from_pretrained("roberta-large")
image_processor = ViTImageProcessor.from_pretrained(base_model_path)
processor = TrOCRProcessor(image_processor=image_processor, tokenizer=tokenizer)

# 1. Load the model directly from your local hard drive
state_dict = load_file("model.safetensors")

# 2. Rename keys to perfectly match the updated Transformers architecture
new_state_dict = {}
for key, value in state_dict.items():
    new_key = key
    if "encoder.encoder.layer" in new_key:
        new_key = new_key.replace("encoder.encoder.layer", "encoder.layers")
        new_key = new_key.replace("attention.attention.query", "attention.q_proj")
        new_key = new_key.replace("attention.attention.key", "attention.k_proj")
        new_key = new_key.replace("attention.attention.value", "attention.v_proj")
        new_key = new_key.replace("attention.output.dense", "attention.o_proj")
        new_key = new_key.replace("intermediate.dense", "mlp.fc1")
        new_key = new_key.replace("output.dense", "mlp.fc2")
    new_state_dict[new_key] = value

# 3. Load the EMPTY base architecture scaffolding (Bypasses the 1.33 GB download!)
config = VisionEncoderDecoderConfig.from_pretrained(base_model_path)
model = VisionEncoderDecoderModel(config)

# 4. Inject your custom Urdu weights safely
model.load_state_dict(new_state_dict, strict=False)
model.eval()

def extract_urdu_text(image):
    if image is None:
        return 'Please upload an image'
    pixel_values = processor(image, return_tensors='pt').pixel_values
    with torch.no_grad():
        generated_ids = model.generate(pixel_values)
    
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
    return text if text else 'Could not extract text from this image'

interface = gr.Interface(
    fn=extract_urdu_text,
    inputs=gr.Image(type='pil', label='Upload Urdu Image'),
    outputs=gr.Textbox(label='Extracted Urdu Text'),
    title='Urdu OCR - Code Saviours SI-26 (Local Video Proof)',
    description='Upload an image containing Urdu text and get the extracted text.'
)

interface.launch()