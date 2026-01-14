
import streamlit as st
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import torch.nn.functional as F

# -------------------------
# Load CNN Model
# -------------------------
@st.cache_resource
def load_model(path):
    model = models.resnet18(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, 2)  # 2 classes
    state_dict = torch.load(path, map_location='cpu')
    model.load_state_dict(state_dict)
    model.eval()
    return model

model = load_model("cnn_food_ai_detector.pth")

# -------------------------
# Image Preprocessing
# -------------------------
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)

# -------------------------
# Streamlit UI
# -------------------------
# Page config
st.set_page_config(
    page_title="Food AI Detector 🍔",
    page_icon="🍴",
    layout="wide"
)

# Header
st.markdown(
    """
    <div style='background-color:#4CAF50;padding:15px;border-radius:10px'>
        <h1 style='color:white;text-align:center;'>🍔 Food Image AI Detector 🍟</h1>
        <p style='color:white;text-align:center;'>Detect if your food image is Real or AI-edited!</p>
    </div>
    """, unsafe_allow_html=True
)

# Instructions
with st.expander("ℹ️ How to Use"):
    st.write("""
    1. Upload a food image (jpg, jpeg, or png).  
    2. Click the **Predict** button.  
    3. The model will tell you if the image is **Real** or **AI-edited** with confidence.  
    4. Enjoy testing images from Swiggy, Zomato, or any source! 🍽️
    """)

# Upload image
uploaded_file = st.file_uploader("Choose a food image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    
    # Layout with columns
    col1, col2 = st.columns(2)
    
    # Show uploaded image
    with col1:
        st.image(image, caption='Uploaded Image', use_container_width=True)
    
    # Predict button
    with col2:
        if st.button("Predict"):
            # Preprocess
            input_tensor = preprocess_image(image)

            # Prediction
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = F.softmax(outputs, dim=1).squeeze()

                # Fix class order
                classes = ["Fake", "Real"]  # swapped
                pred = torch.argmax(probs).item()
                conf = probs[pred].item() * 100

            # Display result nicely
            if classes[pred] == "Real":
                st.success(f"✅ Prediction: {classes[pred]} ({conf:.2f}% confidence)")
            else:
                st.error(f"❌ Prediction: {classes[pred]} ({conf:.2f}% confidence)")
