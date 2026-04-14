import os
import io
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
from torchvision.utils import save_image
import warnings

# Ignore warning messages
warnings.filterwarnings("ignore")

app = Flask(__name__)

# Creating upload and results catalogues
UPLOAD_FOLDER = 'static/uploads'
RESULT_FOLDER = 'static/results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

# Setting up the Flask Configuration
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB limit


# Define the image restoration model class
class CTSDG:
    def __init__(self):
        # Loading the generator model
        self.generator = Generator(image_in_channels=3, edge_in_channels=2, out_channels=3)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.generator.to(self.device)

        # Load pre-training weights
        snapshot_path = 'snapshots/ckpt_celeba/110000.pt'
        if os.path.exists(snapshot_path):
            self.generator.load_state_dict(
                torch.load(snapshot_path, map_location=self.device)['generator'])
        else:
            print(f"Warning: Model weights not found at {snapshot_path}")

        self.generator.eval()

        # Image pre-processing
        load_size = (256, 256)
        self.image_transforms = self.get_image_transforms(load_size)
        self.mask_transforms = self.get_mask_transforms(load_size)

    def get_image_transforms(self, size):
        # Simplified image pre-processing
        return lambda img: img.resize(size).convert('RGB')

    def get_mask_transforms(self, size):
        # Simplified mask preprocessing
        return lambda mask: mask.resize(size).convert('L')

    def image_to_edge(self, image):
        # Simplified edge detection
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        edge = cv2.Canny(gray, 100, 200)
        return Image.fromarray(edge), Image.fromarray(gray)

    def repair(self, image, mask_points, filename):
        # Creating a mask image
        mask_img = Image.new('L', image.size, 255)
        draw = ImageDraw.Draw(mask_img)

        # Drawing Graffiti Paths
        if len(mask_points) > 1:
            for i in range(len(mask_points) - 1):
                x1, y1 = mask_points[i]
                x2, y2 = mask_points[i + 1]
                draw.line([(x1, y1), (x2, y2)], fill=0, width=10)

        # Pre-processed images
        image_t = self.image_transforms(image)
        mask_t = self.mask_transforms(mask_img)

        # Convert to Tensor
        image_t = torch.tensor(np.array(image_t).transpose(2, 0, 1)).float() / 255.0
        mask_t = torch.tensor(np.array(mask_t)).float() / 255.0

        # application threshold
        mask_t = (mask_t > 0.5).float()

        # Getting the Edge
        edge, gray = self.image_to_edge(image_t.permute(1, 2, 0).numpy())
        edge = torch.tensor(np.array(edge)).float() / 255.0
        gray = torch.tensor(np.array(gray)).float() / 255.0

        # Move to device
        image_t = image_t.to(self.device).unsqueeze(0)
        mask_t = mask_t.to(self.device).unsqueeze(0)
        edge = edge.to(self.device).unsqueeze(0)
        gray = gray.to(self.device).unsqueeze(0)

        # modelled reasoning
        with torch.no_grad():
            input_image = image_t * mask_t
            input_edge = edge * mask_t
            input_gray = gray * mask_t

            # input for splicing  
            combined_input = torch.cat((input_edge, input_gray), dim=1)

            # Generate repair results
            output, _, _ = self.generator(input_image, combined_input, mask_t)
            output_comp = image_t * mask_t + output * (1 - mask_t)

        # reprocess
        output_comp = output_comp.squeeze(0).cpu().permute(1, 2, 0).numpy()
        output_comp = (output_comp * 255).clip(0, 255).astype(np.uint8)

        # Save results
        result_img = Image.fromarray(output_comp)
        result_path = os.path.join(app.config['RESULT_FOLDER'], filename)
        result_img.save(result_path)

        return result_path


# Simplified generator model definition
class Generator(nn.Module):
    def __init__(self, image_in_channels=3, edge_in_channels=2, out_channels=3):
        super(Generator, self).__init__()
        # Simplified model structure
        self.conv1 = nn.Conv2d(image_in_channels + edge_in_channels, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, out_channels, kernel_size=3, padding=1)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def forward(self, image, edge, mask):
        # Simplified forward propagation
        x = torch.cat([image, edge], dim=1)
        x = torch.relu(self.conv1(x))
        x = self.upsample(x)
        x = torch.relu(self.conv2(x))
        x = self.upsample(x)
        x = torch.sigmoid(self.conv3(x))
        return x, None, None


# Initialising the model
try:
    model = CTSDG()
    print("Model initialized successfully!")
except Exception as e:
    print(f"Error initializing model: {e}")
    model = None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_image():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        # Save uploaded images
        filename = file.filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Returns the image URL
        image_url = f"static/uploads/{filename}"
        return jsonify({'image_url': image_url})


@app.route('/repair', methods=['POST'])
def repair_image():
    data = request.json
    image_url = data.get('image_url')
    points = data.get('points', [])

    if not image_url:
        return jsonify({'error': 'No image URL provided'}), 400

    # Get original image path
    image_path = os.path.join('static', image_url.split('static/')[-1])

    try:
        # Open the original image
        orig_image = Image.open(image_path)

        # Restoration of images
        if model:
            filename = os.path.basename(image_path)
            result_path = model.repair(orig_image, points, filename)
            result_url = f"static/results/{filename}"
        else:
            # If there is no model, return the original image as a placeholder
            result_url = image_url

        return jsonify({'result_url': result_url})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)