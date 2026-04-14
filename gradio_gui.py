import sys
import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
from torchvision.utils import save_image
from PIL import Image
import io
import cv2
import gradio as gr

from models.generator.generator import Generator
from utils.misc import postprocess
from transform import mask_transforms, image_transforms
from utils.canny import image_to_edge

# Compatible with the original PyQt5 code fix class
class CTSDG:
    def __init__(self):
        super(CTSDG, self).__init__()
        root = sys.path[0]
        self.result_root = os.path.join(root, 'result')
        os.makedirs(self.result_root, exist_ok=True)
        self.generator = Generator(image_in_channels=3, edge_in_channels=2, out_channels=3)
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.generator.to(self.device)
        self.generator.load_state_dict(torch.load(os.path.join(root, 'snapshots', 'ckpt_celeba', '110000.pt'), map_location=self.device)['generator'])
        self.generator.eval()
        load_size = (256, 256)
        self.image_files_transforms = image_transforms(load_size)
        self.mask_files_transforms = mask_transforms(load_size)

    def repair(self, image, cv_mask, save_path):
        with torch.no_grad():
            image = self.image_files_transforms(image)
            mask = Image.fromarray(cv_mask)
            mask = self.mask_files_transforms(mask)
            threshold = 0.5
            ones = mask >= threshold
            zeros = mask < threshold
            mask.masked_fill_(ones, 1.0)
            mask.masked_fill_(zeros, 0.0)
            edge, gray_image = image_to_edge(image, sigma=2.)
            image, mask, edge, gray_image = image.to(self.device).unsqueeze(0), mask.to(self.device).unsqueeze(0), edge.to(self.device).unsqueeze(0), gray_image.to(self.device).unsqueeze(0)
            input_image, input_edge, input_gray_image = image * mask, edge * mask, gray_image * mask
            image_save_path = os.path.join(self.result_root, 'image_save.png')
            mask_save_path = os.path.join(self.result_root, 'mask_save.png')
            save_image(image, image_save_path)
            save_image(mask, mask_save_path)
            output, _, _ = self.generator(input_image, torch.cat((input_edge, input_gray_image), dim=1), mask)
            _output_comp = image * mask + output * (1 - mask)
            output_comp = torch.cat([input_image, _output_comp], dim=-1)
            output_comp = postprocess(output_comp)
            save_path = os.path.join(self.result_root, f'{os.path.split(save_path)[-1]}')
            save_image(output_comp, save_path)
            print('Picture saved to', save_path)
            _output_comp = postprocess(_output_comp)
            return (_output_comp.detach().cpu().squeeze(0).permute(1,2,0).numpy() * 255).astype(np.uint8)

# Gradio interface function
def gradio_repair(input_img):
    # input_img: dict with 'image' (np.array HWC RGB) and 'mask' (np.array HWC RGBA, mask part is lack Graffiti, Transparent Background)
    if input_img is None or input_img.get("image") is None:
        return None, None, None
    orig = input_img["image"]
    mask_rgba = input_img.get("mask")
    if mask_rgba is None:
        # Unpainted, mask all black (all zeros)
        mask = np.zeros((256,256), np.float32)
    else:
        if mask_rgba.shape[2] == 4:
            black = np.all(mask_rgba[:, :, :3] == 0, axis=2)
        else:
            black = np.all(mask_rgba == 0, axis=2)
        mask = np.zeros((256,256), np.float32)
        mask[black] = 1.0
    # Guaranteed input for PIL
    pil_img = Image.fromarray(orig.astype(np.uint8)).convert("RGB").resize((256,256))
    # mask(256,256) float32 0/1
    ctsdg = gradio_repair.ctsdg
    repaired = ctsdg.repair(pil_img, mask, "gradio_result.png")
    # mask visualisation: 0 is black, 1 is white
    mask_vis = (mask * 255).astype(np.uint8)
    mask_vis = np.stack([mask_vis]*3, axis=2)
    return pil_img, mask_vis, repaired
# Initialise the model only once
ctsdg_instance = CTSDG()
gradio_repair.ctsdg = ctsdg_instance

with gr.Blocks() as demo:
    gr.Markdown("# Image Restoration System")
    with gr.Row():
        input_img = gr.Image(label="Upload and doodle pictures", tool="sketch", shape=(256,256), type="numpy")
    with gr.Row():
        orig_out = gr.Image(label="Original Figure", shape=(256,256))
        mask_out = gr.Image(label="Mask", shape=(256,256))
        repaired_out = gr.Image(label="Repair result", shape=(256,256))
    btn = gr.Button("fix")
    btn.click(fn=gradio_repair, inputs=input_img, outputs=[orig_out, mask_out, repaired_out])

demo.launch(share=True)
