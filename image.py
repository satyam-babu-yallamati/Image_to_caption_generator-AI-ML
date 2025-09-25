import streamlit as st
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

# Load BLIP model and processor
@st.cache_resource()
def load_model():
    with st.spinner("Loading model... Please wait ⏳"):
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return processor, model  # Ensure return is outside the 'with' block but inside the function

processor, model = load_model()

def generate_caption(image):
    inputs = processor(image, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs)
    caption = processor.batch_decode(output, skip_special_tokens=True)[0]
    return caption

# Streamlit UI
st.title("🤖 AI-Powered Image Caption Generator")
if "caption_generated" not in st.session_state:
    st.session_state.caption_generated = False

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    if not st.session_state.caption_generated:
        st.session_state.caption_generated = True
         
        with st.spinner("Generating caption..."):
            caption = generate_caption(image)
            st.success("Caption Generated!")
            st.write(f"**Caption:** {caption}")