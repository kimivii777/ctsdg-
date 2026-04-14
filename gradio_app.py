import gradio as gr
import numpy as np
import torch
from PIL import Image
import cv2
import os
import sys
import warnings
warnings.filterwarnings("ignore")

# Importing models and pre-processing related modules
from models.generator.generator import Generator
from utils.misc import postprocess
from transform import mask_transforms, image_transforms
from utils.canny import image_to_edge

def get_model():
    # Initialise and load the model only once
    model = Generator(image_in_channels=3, edge_in_channels=2, out_channels=3)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    root = sys.path[0]
    weights_path = os.path.join(root, 'snapshots', 'ckpt_celeba', '110000.pt')
    model.load_state_dict(torch.load(weights_path, map_location=device)['generator'])
    model.eval()
    return model, device

model, device = get_model()
load_size = (256, 256)
image_tf = image_transforms(load_size)
mask_tf = mask_transforms(load_size)

import tempfile
from dataseta import create_image_dataset

def gradio_infer(img_and_mask):
    if img_and_mask is None:
        return None, None, None
    img, mask = img_and_mask
    if img is None or mask is None:
        return None, None, None
    # 1. Save the original image and mask to a temporary directory
    tmp_dir = tempfile.mkdtemp()
    image_root = os.path.join(tmp_dir, 'images')
    mask_root = os.path.join(tmp_dir, 'masks')
    os.makedirs(image_root, exist_ok=True)
    os.makedirs(mask_root, exist_ok=True)
    # Ensure that img_pil and mask_pil are PIL.Image objects
    if isinstance(img, str):
        img_pil = Image.open(img).convert('RGB')
    elif isinstance(img, np.ndarray):
        img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    elif isinstance(img, Image.Image):
        img_pil = img
    else:
        raise ValueError('Unsupported image type: {}'.format(type(img)))
    if isinstance(mask, str):
        mask_pil = Image.open(mask).convert('L')
    elif isinstance(mask, np.ndarray) and mask.ndim==3:
        mask_pil = Image.fromarray(mask[:,:,0])
    elif isinstance(mask, np.ndarray):
        mask_pil = Image.fromarray(mask)
    elif isinstance(mask, Image.Image):
        mask_pil = mask
    else:
        raise ValueError('Unsupported mask type: {}'.format(type(mask)))
    img_pil = img_pil.resize(load_size).convert('RGB')
    mask_pil = mask_pil.resize(load_size).convert('L')
    img_path = os.path.join(image_root, '0.png')
    mask_path = os.path.join(mask_root, '0.png')
    img_pil.save(img_path)
    mask_pil.save(mask_path)
    # 2. tectonic dataset
    dataset = create_image_dataset(image_root=image_root, mask_root=mask_root, load_size=load_size, sigma=2., mode='test')
    image, mask_tensor, edge, gray_image = dataset[0]
    image = image.to(device).unsqueeze(0)
    mask_tensor = mask_tensor.to(device).unsqueeze(0)
    edge = edge.to(device).unsqueeze(0)
    gray_image = gray_image.to(device).unsqueeze(0)
    input_image = image * mask_tensor
    input_edge = edge * mask_tensor
    input_gray = gray_image * mask_tensor
    with torch.no_grad():
        output, _, _ = model(input_image, torch.cat((input_edge, input_gray), dim=1), mask_tensor)
        _output_comp = image * mask_tensor + output * (1 - mask_tensor)
        _output_comp = postprocess(_output_comp)
        out_img = (_output_comp.detach().cpu().squeeze(0).permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    # 3. Back to Santo
    orig = np.array(img_pil)
    mask_show = np.array(mask_pil.convert('RGB'))
    result = cv2.cvtColor(out_img, cv2.COLOR_BGR2RGB)
    return orig, mask_show, result

with gr.Blocks() as demo:
    gr.Markdown("# Image Restoration System (Gradio Edition)")
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(label="Upload and doodle pictures", tool="sketch", type="numpy")
            repair_btn = gr.Button("fix")
        with gr.Column():
            orig_img = gr.Image(label="original figure", type="numpy")
            mask_img = gr.Image(label="Graffiti area", type="numpy")
            out_img = gr.Image(label="Repair result", type="numpy")
    repair_btn.click(
        gradio_infer,
        inputs=input_img,
        outputs=[orig_img, mask_img, out_img]
    )

if __name__ == "__main__":
    demo.launch(share=True)
