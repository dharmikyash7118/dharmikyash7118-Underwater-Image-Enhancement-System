# import streamlit as st
# import torch
# import torch.nn as nn
# from PIL import Image
# from torchvision import transforms
# import numpy as np

# # --- 1. MODEL ARCHITECTURE (Must match ImageEnhancement_V2.py) ---
# class ResBlock(nn.Module):
#     def __init__(self, channels):
#         super().__init__()
#         self.block = nn.Sequential(
#             nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
#             nn.InstanceNorm2d(channels),
#             nn.ReLU(True),
#             nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
#             nn.InstanceNorm2d(channels)
#         )
#     def forward(self, x): return x + self.block(x)

# class Generator(nn.Module):
#     def __init__(self):
#         super().__init__()
#         self.enc1 = nn.Sequential(nn.Conv2d(3, 64, 7, 1, 3), nn.ReLU(True))
#         self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True))
#         self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.InstanceNorm2d(256), nn.ReLU(True))
#         self.res = nn.Sequential(*[ResBlock(256) for _ in range(9)])
#         self.up1 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.PixelShuffle(2), nn.InstanceNorm2d(128), nn.ReLU(True))
#         self.up2 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.PixelShuffle(2), nn.InstanceNorm2d(64), nn.ReLU(True))
#         self.out = nn.Sequential(nn.Conv2d(128, 3, 7, 1, 3), nn.Tanh())

#     def forward(self, x):
#         e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)
#         r = self.res(e3)
#         u1 = self.up1(torch.cat([r, e3], dim=1))
#         u2 = self.up2(torch.cat([u1, e2], dim=1))
#         return self.out(torch.cat([u2, e1], dim=1))

# # --- 2. MODEL LOADING ---
# @st.cache_resource
# def load_model():
#     device = torch.device("cpu")
#     model = Generator()
#     # Ensure your checkpoint file is named correctly in the same directory
#     checkpoint = torch.load("clarity_gan_checkpoint_V2.pth", map_location=device)
#     model.load_state_dict(checkpoint['G_state'])
#     model.eval()
#     return model

# # --- 3. STREAMLIT INTERFACE ---
# st.set_page_config(page_title="Underwater Image Enhancer V2", layout="wide")
# st.title("Underwater Clarity-GAN V2")
# st.write("Upload an underwater image to enhance clarity and color using U-Net Skip Connections.")

# uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

# if uploaded_file is not None:
#     input_img = Image.open(uploaded_file).convert("RGB")
    
#     # Pre-processing (Match training transforms)
#     transform = transforms.Compose([
#         transforms.Resize((256, 256)),
#         transforms.ToTensor(),
#         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
#     ])
    
#     input_tensor = transform(input_img).unsqueeze(0)
    
#     # Inference
#     model = load_model()
#     with torch.no_grad():
#         output_tensor = model(input_tensor)
    
#     # Post-processing (Denormalize)
#     output_tensor = output_tensor.squeeze(0).cpu()
#     output_tensor = output_tensor * 0.5 + 0.5 # Convert from (-1, 1) to (0, 1)
#     output_tensor = torch.clamp(output_tensor, 0, 1)
#     enhanced_img = transforms.ToPILImage()(output_tensor)
    
#     # Side-by-Side Display
#     col1, col2 = st.columns(2)
#     with col1:
#         st.subheader("Raw (Before)")
#         st.image(input_img, use_container_width=True)
#     with col2:
#         st.subheader("Enhanced (After)")
#         st.image(enhanced_img, use_container_width=True)


import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import numpy as np

# --- 1. MODEL ARCHITECTURE (U-Net with Skip Connections) ---
# Ensure this exactly matches your ImageEnhancement_V2.py file
class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(True),
            nn.Conv2d(channels, channels, 3, 1, 1, bias=False),
            nn.InstanceNorm2d(channels)
        )
    def forward(self, x): return x + self.block(x)

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 64, 7, 1, 3), nn.ReLU(True))
        self.enc2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.InstanceNorm2d(128), nn.ReLU(True))
        self.enc3 = nn.Sequential(nn.Conv2d(128, 256, 3, 2, 1), nn.InstanceNorm2d(256), nn.ReLU(True))
        self.res = nn.Sequential(*[ResBlock(256) for _ in range(9)])
        self.up1 = nn.Sequential(nn.Conv2d(512, 512, 3, 1, 1), nn.PixelShuffle(2), nn.InstanceNorm2d(128), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.Conv2d(256, 256, 3, 1, 1), nn.PixelShuffle(2), nn.InstanceNorm2d(64), nn.ReLU(True))
        self.out = nn.Sequential(nn.Conv2d(128, 3, 7, 1, 3), nn.Tanh())

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(e1); e3 = self.enc3(e2)
        r = self.res(e3)
        u1 = self.up1(torch.cat([r, e3], dim=1))
        u2 = self.up2(torch.cat([u1, e2], dim=1))
        return self.out(torch.cat([u2, e1], dim=1))

# --- 2. RESOLUTION ENHANCEMENT FUNCTION ---
def enhance_resolution(input_img, model, device):
    """Processes image and restores it to original resolution."""
    original_size = input_img.size # (Width, Height)
    
    # Pre-processing for the model (256x256)
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    input_tensor = transform(input_img).unsqueeze(0).to(device)
    
    # Run Inference
    with torch.no_grad():
        output_tensor = model(input_tensor)
    
    # Post-processing (Denormalization)
    output_tensor = output_tensor.squeeze(0).cpu()
    output_tensor = output_tensor * 0.5 + 0.5 # Denorm from (-1, 1)
    output_tensor = torch.clamp(output_tensor, 0, 1)
    enhanced_pil = transforms.ToPILImage()(output_tensor)
    
    # Upscale back to original resolution using high-quality Lanczos resampling
    return enhanced_pil.resize(original_size, Image.Resampling.LANCZOS)

# --- 3. STREAMLIT UI ---
@st.cache_resource
def load_cached_model():
    device = torch.device("cpu")
    model = Generator().to(device)
    checkpoint = torch.load("clarity_gan_checkpoint_V2.pth", map_location=device)
    model.load_state_dict(checkpoint['G_state'])
    model.eval()
    return model, device

st.title("Underwater Image Enhancer")
uploaded_file = st.file_uploader("Upload an underwater image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    model, device = load_cached_model()
    
    with st.spinner("Enhancing details..."):
        enhanced_img = enhance_resolution(img, model, device)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(img, use_container_width=True)
    with col2:
        st.subheader("Enhanced (High-Res)")
        st.image(enhanced_img, use_container_width=True)