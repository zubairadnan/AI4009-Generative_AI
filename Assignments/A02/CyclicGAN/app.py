import torch
import torch.nn as nn
import numpy as np
import base64
import io
import time
from PIL import Image
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware # <-- NEW IMPORT
from torchvision import transforms
from typing import Any

# --- 1. PyTorch Model Definitions (Matching User's Training Architecture) ---

class ResidualBlock(nn.Module):
    """Defines a Residual Block with two convolutional layers."""
    def __init__(self, features):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(features, features, 3),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(features, features, 3),
            nn.InstanceNorm2d(features)
        )

    def forward(self, x):
        return x + self.block(x)

class Generator(nn.Module):
    """ResNet Generator with user-specified arguments (e.g., n_residual_blocks=6)"""
    def __init__(self, input_channels=3, output_channels=3, n_residual_blocks=9):
        super(Generator, self).__init__()
        
        # Initial convolution block
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]

        # Downsampling
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2

        # Residual blocks
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]

        # Upsampling
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2

        # Output layer
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, 7),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    """PatchGAN Discriminator with user-specified structure (stride=1 in final downsample)"""
    def __init__(self, input_channels=3):
        super(Discriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, stride=2, normalization=True):
            """Returns downsampling layers of each discriminator block"""
            layers = [nn.Conv2d(in_filters, out_filters, 4, stride=stride, padding=1)]
            if normalization:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            # C64
            *discriminator_block(input_channels, 64, normalization=False),
            # C128
            *discriminator_block(64, 128),
            # C256
            *discriminator_block(128, 256),
            # C512 (Note: uses stride=1 as per user's definition)
            *discriminator_block(256, 512, stride=1),
            # Output 1 channel
            nn.Conv2d(512, 1, 4, padding=1)
        )

    def forward(self, x):
        return self.model(x)

# --- 2. Setup and Global Variables ---

# Define the model paths (ensure these files are present in the directory)
MODEL_G_AB_PATH = "G_AB_27.pth" # Face (A) -> Sketch (B)
MODEL_G_BA_PATH = "G_BA_27.pth" # Sketch (B) -> Face (A)
MODEL_D_A_PATH = "D_A_27.pth" # Discriminator for Real Faces
MODEL_D_B_PATH = "D_B_27.pth" # Discriminator for Real Sketches

INPUT_SIZE = 256
CHANNELS = 3

# Global variables for models and device
G_AB, G_BA = None, None
D_A, D_B = None, None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="CycleGAN Image Translation API")

# --- CORS Configuration to allow communication from the HTML file ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # Allows all origins, necessary when running HTML directly from filesystem
    allow_credentials=True,
    allow_methods=["*"], # Allows all HTTP methods (GET, POST, OPTIONS)
    allow_headers=["*"], # Allows all headers, including Content-Type
)
# --- End CORS Configuration ---

# Define the expected request body structure
class ConversionRequest(BaseModel):
    image: str
    filename: str

# --- 3. Model Loading Utility ---

def load_models():
    """Loads all four models, initializing the Generators with 6 residual blocks."""
    global G_AB, G_BA, D_A, D_B

    try:
        print(f"Loading models on device: {device}")

        # Initialize Models (using n_residual_blocks=6 to match the user's training script)
        G_AB = Generator(input_channels=CHANNELS, output_channels=CHANNELS, n_residual_blocks=6).to(device)
        G_BA = Generator(input_channels=CHANNELS, output_channels=CHANNELS, n_residual_blocks=6).to(device)
        D_A = Discriminator(input_channels=CHANNELS).to(device)
        D_B = Discriminator(input_channels=CHANNELS).to(device)

        # Load Weights
        G_AB.load_state_dict(torch.load(MODEL_G_AB_PATH, map_location=device))
        G_BA.load_state_dict(torch.load(MODEL_G_BA_PATH, map_location=device))
        D_A.load_state_dict(torch.load(MODEL_D_A_PATH, map_location=device))
        D_B.load_state_dict(torch.load(MODEL_D_B_PATH, map_location=device))
        
        # Set to evaluation mode (important for inference)
        G_AB.eval()
        G_BA.eval()
        D_A.eval()
        D_B.eval()
        print("All models loaded successfully.")

    except Exception as e:
        print(f"Error loading models: {e}")
        # Raise a critical error if loading fails
        raise RuntimeError(f"Failed to load required models. Please ensure the four .pth files are present and match the defined architecture: {e}")

# --- 4. Image Processing Utilities ---

# Transformation for input image (resize and normalize to [-1, 1])
input_transform = transforms.Compose([
    transforms.Resize((INPUT_SIZE, INPUT_SIZE), Image.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)) # Normalize to [-1, 1]
])

def base64_to_tensor(base64_data: str) -> torch.Tensor:
    """Converts a Base64 string to a preprocessed PyTorch tensor."""
    img_data = base64.b64decode(base64_data)
    image = Image.open(io.BytesIO(img_data)).convert("RGB")
    tensor = input_transform(image)
    # Add batch dimension
    return tensor.unsqueeze(0).to(device)

def tensor_to_base64(tensor: torch.Tensor) -> str:
    """Converts a PyTorch tensor output to a Base64 encoded JPEG string."""
    # Remove batch dimension and move to CPU
    tensor = tensor.squeeze(0).cpu()

    # De-normalize tensor from [-1, 1] back to [0, 1]
    image_tensor = (tensor * 0.5) + 0.5

    # Convert to PIL Image (HWC format, 0-255 range)
    image = transforms.ToPILImage()(image_tensor)

    # Save to buffer and encode to base64
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='JPEG')
    return base64.b64encode(img_byte_arr.getvalue()).decode('utf-8')

# --- 5. Input Detection Logic ---

def detect_domain(input_tensor: torch.Tensor) -> str:
    """
    Uses the discriminators to determine if the input is a Real Face (A) or a Sketch (B).
    The domain with the higher confidence score (closer to 1.0) wins.
    """
    with torch.no_grad():
        # D_A predicts if an image is a Real Face (Domain A)
        pred_A = D_A(input_tensor)
        # D_B predicts if an image is a Real Sketch (Domain B)
        pred_B = D_B(input_tensor)

    # Average the discriminator output (PatchGAN outputs a feature map)
    # We use a simple mean score to represent the overall "realness" in that domain.
    score_A = torch.mean(pred_A).item()
    score_B = torch.mean(pred_B).item()

    print(f"Detection Scores: Face (A): {score_A:.4f}, Sketch (B): {score_B:.4f}")

    # The domain with the higher score (closer to the 'real' target of 1.0) is the input domain.
    if score_A > score_B:
        return 'FACE'
    elif score_B > score_A:
        return 'SKETCH'
    else:
        # If scores are too close, default to the Face domain (A) to force A->B (Face->Sketch) conversion
        return 'FACE'


# --- 6. FastAPI Routes ---

@app.on_event("startup")
async def startup_event():
    """Load models when the FastAPI application starts."""
    load_models()

@app.get("/")
def read_root():
    """Basic health check route."""
    return {"status": "ok", "message": "CycleGAN API is running."}


@app.post("/convert")
async def convert_image(request_data: ConversionRequest):
    """
    Handles the image conversion request.
    1. Detects the input domain (Face or Sketch) using discriminators.
    2. Runs the appropriate generator model (G_AB for A->B, G_BA for B->A).
    3. Returns the converted image as a Base64 string.
    """
    if G_AB is None or G_BA is None:
         # Check if models are loaded before processing
         raise HTTPException(status_code=503, detail="Models are not loaded or initialized. Check startup logs for errors.")
         
    try:
        # 1. Decode and Preprocess
        input_tensor = base64_to_tensor(request_data.image)
        
        # 2. Detect Domain
        input_domain = detect_domain(input_tensor)
        
        # 3. Select Generator and Run Inference
        with torch.no_grad():
            if input_domain == 'FACE':
                # Input is Face (A) -> Convert to Sketch (B)
                print(f"Input detected as FACE. Using G_AB ({MODEL_G_AB_PATH}).")
                output_tensor = G_AB(input_tensor)
                conversion_type = "Face -> Sketch"
            elif input_domain == 'SKETCH':
                # Input is Sketch (B) -> Convert to Face (A)
                print(f"Input detected as SKETCH. Using G_BA ({MODEL_G_BA_PATH}).")
                output_tensor = G_BA(input_tensor)
                conversion_type = "Sketch -> Face"
            else:
                 raise ValueError("Could not determine input image domain.")

        # 4. Post-process and Encode
        converted_image_base64 = tensor_to_base64(output_tensor)
        
        # 5. Return Result
        return {
            "converted_image": converted_image_base64,
            "conversion_type": conversion_type
        }

    except Exception as e:
        print(f"An error occurred during conversion: {e}")
        # Return a 500 status code with a helpful error message
        raise HTTPException(status_code=500, detail=f"Image conversion failed: {str(e)}")


# --- 7. Execution Instructions ---
# To run this file:
# 1. Ensure you have the model files (D_A_27.pth, D_B_27.pth, G_AB_27.pth, G_BA_27.pth)
#    in the same directory.
# 2. Install dependencies: pip install fastapi uvicorn torch torchvision pillow
# 3. Run the application: uvicorn main:app --reload