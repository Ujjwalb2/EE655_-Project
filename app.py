import os
import uuid
import time
import threading
from flask import Flask, request, jsonify, send_file, render_template_string
from flask_cors import CORS

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import copy

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# --- NST Model Code ---
IMAGE_SIZE = 512 if torch.cuda.is_available() else 256
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

loader = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

unloader = transforms.Compose([
    transforms.Normalize(
        mean=[-m/s for m, s in zip(IMAGENET_MEAN, IMAGENET_STD)],
        std=[1/s for s in IMAGENET_STD]
    ),
    transforms.Lambda(lambda x: x.clamp(0, 1))
])

def load_image(path):
    img = Image.open(path).convert('RGB')
    img = loader(img).unsqueeze(0)
    return img.to(device)

def tensor_to_pil(tensor):
    img = tensor.squeeze(0).cpu()
    img = unloader(img)
    return transforms.ToPILImage()(img)

def gram_matrix(feature_maps):
    b, c, h, w = feature_maps.shape
    F = feature_maps.view(b, c, h * w)
    G = torch.bmm(F, F.transpose(1, 2))
    G = G / (c * h * w)
    return G

class VGG19Features(nn.Module):
    STYLE_LAYERS   = {'0': 'conv1_1', '5': 'conv2_1', '10': 'conv3_1', '19': 'conv4_1', '28': 'conv5_1'}
    CONTENT_LAYERS = {'21': 'conv4_2'}

    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        self.features = vgg.features[:29]
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    def forward(self, x):
        features = {}
        all_layers = {**self.STYLE_LAYERS, **self.CONTENT_LAYERS}
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if str(idx) in all_layers:
                features[all_layers[str(idx)]] = x
        return features

class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
    def forward(self, x):
        return nn.functional.mse_loss(x, self.target)

class StyleLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target_gram = gram_matrix(target).detach()
    def forward(self, x):
        return nn.functional.mse_loss(gram_matrix(x), self.target_gram)

class TVLoss(nn.Module):
    def forward(self, img):
        h_var = torch.sum(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]))
        v_var = torch.sum(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]))
        return (h_var + v_var) / img.numel()

print("Loading VGG-19...")
vgg = VGG19Features().to(device)
print("VGG-19 ready.")

# --- Job tracking ---
jobs = {}

def run_style_transfer(job_id, content_path, style_path, num_steps=300,
                        content_weight=1e4, style_weight=1e7, tv_weight=1e-2):
    try:
        jobs[job_id]['status'] = 'running'
        jobs[job_id]['progress'] = 0

        content_img = load_image(content_path)
        style_img   = load_image(style_path)

        with torch.no_grad():
            content_feats = vgg(content_img)
            style_feats   = vgg(style_img)

        content_loss_fn = ContentLoss(content_feats['conv4_2'])
        style_loss_fns  = {l: StyleLoss(style_feats[l])
                           for l in ['conv1_1','conv2_1','conv3_1','conv4_1','conv5_1']}
        tv_loss_fn = TVLoss()

        generated = content_img.clone().requires_grad_(True)
        optimizer = optim.LBFGS([generated], lr=1.0)

        def closure():
            with torch.no_grad():
                generated.clamp_(-3, 3)
            optimizer.zero_grad()
            feats = vgg(generated)
            c_loss = content_loss_fn(feats['conv4_2']) * content_weight
            s_loss = sum(style_loss_fns[l](feats[l]) for l in style_loss_fns) * style_weight
            t_loss = tv_loss_fn(generated) * tv_weight
            total  = c_loss + s_loss + t_loss
            total.backward()
            return total

        for step in range(1, num_steps + 1):
            optimizer.step(closure)
            jobs[job_id]['progress'] = int(step / num_steps * 100)

        out_img = tensor_to_pil(generated)
        out_path = os.path.join(OUTPUT_FOLDER, f"{job_id}.png")
        out_img.save(out_path)
        jobs[job_id]['status'] = 'done'
        jobs[job_id]['output'] = out_path
        jobs[job_id]['progress'] = 100

    except Exception as e:
        jobs[job_id]['status'] = 'error'
        jobs[job_id]['error'] = str(e)
        print(f"Job {job_id} error: {e}")

# --- Routes ---
HTML = open(os.path.join(os.path.dirname(__file__), 'index.html')).read()

@app.route('/')
def index():
    return render_template_string(HTML)

@app.route('/transfer', methods=['POST'])
def transfer():
    content_file = request.files.get('content')
    style_file   = request.files.get('style')
    if not content_file or not style_file:
        return jsonify({'error': 'Both images required'}), 400

    num_steps      = int(request.form.get('num_steps', 300))
    content_weight = float(request.form.get('content_weight', 1e4))
    style_weight   = float(request.form.get('style_weight', 1e7))

    job_id = str(uuid.uuid4())[:8]
    c_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_content.jpg")
    s_path = os.path.join(UPLOAD_FOLDER, f"{job_id}_style.jpg")
    content_file.save(c_path)
    style_file.save(s_path)

    jobs[job_id] = {'status': 'queued', 'progress': 0}
    thread = threading.Thread(target=run_style_transfer,
        args=(job_id, c_path, s_path, num_steps, content_weight, style_weight))
    thread.daemon = True
    thread.start()

    return jsonify({'job_id': job_id})

@app.route('/status/<job_id>')
def status(job_id):
    job = jobs.get(job_id)
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    return jsonify(job)

@app.route('/result/<job_id>')
def result(job_id):
    job = jobs.get(job_id)
    if not job or job['status'] != 'done':
        return jsonify({'error': 'Not ready'}), 404
    return send_file(job['output'], mimetype='image/png', as_attachment=False)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)