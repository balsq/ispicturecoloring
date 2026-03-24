import base64
import time
from PIL import Image
from torchvision import transforms
from ProjekatIS import build_unet, MainModel, lab_to_rgb
import streamlit as st
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BACKBONE = "resnet18"
CHECKPOINT_PATH = r"C:\Users\luca\Desktop\IS website\gan_checkpoint.pt"
IMAGE_SIZE = 256

st.set_page_config(
    page_title="Image Colorization",
    layout="centered"
)

def to_base64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_path = r"C:\Users\luca\Desktop\IS website\pozadina.jpg"
bg_b64 = to_base64(bg_path)

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    background-image: url("data:image/jpg;base64,{bg_b64}");
    background-size: cover;
    background-repeat: no-repeat;
    background-attachment: fixed;
}}

.resultBox {{
    border-radius: 12px;
    padding: 15px;
    background-color: #11111111;
    margin-top: 20px;
}}
</style>
""", unsafe_allow_html=True)

def load_model():
    net_G = build_unet(BACKBONE, n_input=1, n_output=2, size=IMAGE_SIZE)
    model = MainModel(net_G=net_G)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=True)
    model.net_G.load_state_dict(checkpoint["net_G_state_dict"])
    model.net_G.eval()
    return model

model = load_model()

st.title(":blue[GAN kolorizacija slika]")
st.markdown(":violet[Pretvori crno-bele slike u obojene slike!]")

with st.container():
    st.markdown('<div class="uploadBox">', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(":green[Uploduj crno-belu sliku:]", type=["jpg", "jpeg", "png"])
    st.markdown('</div>', unsafe_allow_html=True)

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))

    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption="Uplodovana slika", use_container_width=True)

    transform = transforms.ToTensor()
    L = transform(img).unsqueeze(0).to(DEVICE)
    L = (L * 2.) - 1.

    with st.spinner("Thinking..."):
        with torch.no_grad():
            fake_ab = model.net_G(L)
            colorized = lab_to_rgb(L.cpu(), fake_ab.cpu())[0]

    st.balloons()

    with col2:
        st.image(colorized, caption="Rezultat modela", use_container_width=True)

    st.markdown("""
    <div class="resultBox">
    Slika je uspešno obojena.
    </div>
    """, unsafe_allow_html=True)

else:
    placeholder = st.empty()
    dots = ""
    for i in range(30):
        dots = dots + "."
        if len(dots) > 3:
            dots = "."
        placeholder.info(f"Čeka se upload{dots}")
        time.sleep(0.5)