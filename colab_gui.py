#!/usr/bin/env python
# -*- coding: UTF-8 -*-
import sys
from PyQt5.QtWidgets import QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QHBoxLayout, QFileDialog
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QImage
from PyQt5.QtCore import Qt, QPoint, QBuffer, QIODevice
import cv2
import numpy as np
import warnings
warnings.filterwarnings("ignore")
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image
from models.generator.generator import Generator
from utils.misc import sample_data, postprocess
from transform import mask_transforms, image_transforms
from utils.canny import image_to_edge
from PIL import Image
import io

class CTSDG:
    def __init__(self):
        super(CTSDG, self).__init__()
        root = os.getcwd()
        self.result_root = os.path.join(root, 'result')
        os.makedirs(self.result_root, exist_ok=True)
        self.generator = Generator(image_in_channels=3, edge_in_channels=2, out_channels=3)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.generator.to(self.device)
        model_path = os.path.join(root, 'snapshots', 'ckpt_celeba', '110000.pt')
        if not os.path.exists(model_path):
            print("Downloading pretrained model...")
            !wget -O snapshots/ckpt_celeba/110000.pt https://github.com/KumapowerLIU/CTSDG-Completion/releases/download/pretrained/110000.pt
        self.generator.load_state_dict(torch.load(model_path, map_location=self.device)['generator'])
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
            output, _, _ = self.generator(input_image, torch.cat((input_edge, input_gray_image), dim=1), mask)
            _output_comp = image * mask + output * (1 - mask)
            output_comp = torch.cat([input_image, _output_comp], dim=-1)
            output_comp = postprocess(output_comp)
            save_path = os.path.join(self.result_root, f'{os.path.split(save_path)[-1]}')
            save_image(output_comp, save_path)
            print('Picture saved to', save_path)
            _output_comp = postprocess(_output_comp)
            return (_output_comp.detach().cpu().squeeze(0).permute(1,2,0).numpy() * 255).astype(np.uint8)

def cv2_to_pixmap(cv_img):
    height, width, channel = cv_img.shape
    bytes_per_line = channel * width
    q_img = QImage(cv_img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
    return QPixmap.fromImage(q_img)

def qpixmap_to_pil(qpixmap):
    qimage = qpixmap.toImage()
    buffer = QBuffer()
    buffer.open(QIODevice.ReadWrite)
    qimage.save(buffer, "PNG")
    pil_image_data = io.BytesIO(buffer.data())
    pil_image = Image.open(pil_image_data)
    return pil_image

class DoodleApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Image Restoration System')
        self.image_label = QLabel(self)
        self.image_label.setFixedSize(256, 256)
        self.doodle_label = QLabel(self)
        self.doodle_label.setFixedSize(256, 256)
        self.repair_label = QLabel(self)
        self.repair_label.setFixedSize(256, 256)
        self.image = None
        self.doodle = None
        self.repair = None
        self.last_point = QPoint()

        image_select_button = QPushButton("Image Selection", self)
        image_select_button.clicked.connect(self.select_image)
        draw_button = QPushButton("Prepare", self)
        draw_button.clicked.connect(self.draw_doodle)
        show_doodle_button = QPushButton("Restoration", self)
        show_doodle_button.clicked.connect(self.show_repair)

        button_layout = QHBoxLayout()
        button_layout.addWidget(image_select_button)
        button_layout.addWidget(draw_button)
        button_layout.addWidget(show_doodle_button)

        image_layout = QHBoxLayout()
        image_layout.addWidget(self.image_label)
        image_layout.addWidget(self.doodle_label)
        image_layout.addWidget(self.repair_label)

        main_layout = QVBoxLayout()
        main_layout.addLayout(button_layout)
        main_layout.addLayout(image_layout)

        self.setLayout(main_layout)
        self.Graffiti = []
        self.setFixedSize(800, 600)
        self.ctsdg = CTSDG()

    def select_image(self):
        file_dialog = QFileDialog()
        file_dialog.setNameFilter("Images (*.png *.jpg *.jpeg *.bmp)")
        if file_dialog.exec_():
            self.file_path = file_dialog.selectedFiles()[0]
            self.image = QPixmap(self.file_path)
            self.image = self.image.scaled(256, 256, Qt.KeepAspectRatio)
            self.image_label.setPixmap(self.image)
            self.doodle_label.setPixmap(QPixmap())
            self.repair_label.setPixmap(QPixmap())

    def draw_doodle(self):
        self.Graffiti = []
        if self.image is not None:
            self.doodle = self.image.copy()
            self.doodle_label.setPixmap(self.doodle)
            self.doodle_label.mousePressEvent = self.mouse_press_event
            self.doodle_label.mouseMoveEvent = self.mouse_move_event

    def show_repair(self):
        if len(self.Graffiti) > 2:
            mask = np.ones((256, 256), np.uint8) * 255
            old_p = self.Graffiti[0]
            for new_p in self.Graffiti[1:]:
                thickness = 5
                color = 0
                cv2.line(mask, old_p, new_p, color, thickness)
                old_p = new_p
            image = qpixmap_to_pil(self.image)
            repair = self.ctsdg.repair(image, mask, self.file_path)
            repair = cv2.cvtColor(repair, cv2.COLOR_BGR2RGB)
            repair = cv2_to_pixmap(repair)
            self.repair_label.setPixmap(repair)

    def mouse_press_event(self, event):
        self.last_point = event.pos()

    def mouse_move_event(self, event):
        painter = QPainter(self.doodle)
        painter.setRenderHint(QPainter.Antialiasing)
        pen = QPen()
        pen.setColor(QColor(Qt.black))
        pen.setWidth(5)
        painter.setPen(pen)
        painter.drawLine(self.last_point, event.pos())
        self.last_point = event.pos()
        self.Graffiti.append((self.last_point.x(), self.last_point.y()))
        self.doodle_label.setPixmap(self.doodle)

def main():
    app = QApplication(sys.argv)
    doodle_app = DoodleApp()
    doodle_app.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
