
import torch
import torchvision
import os
import numpy as np
import cv2
import typing
import matplotlib.pyplot as plt
import scipy.signal
import skimage.draw
from tools.EchoTechnician import echo_images

def savevideo(filename: str, array: np.ndarray, fps: typing.Union[float, int] = 1):
    c, _, height, width = array.shape

    if c != 3:
        raise ValueError("savevideo expects array of shape (channels=3, frames, height, width), got shape ({})".format(", ".join(map(str, array.shape))))
    fourcc = cv2.VideoWriter_fourcc('M', 'J', 'P', 'G')
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    for frame in array.transpose((1, 2, 3, 0)):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame)

def load_echoseg_model(model_name="deeplabv3_resnet50", modelpath=None, pretrained=True, device=None):
    segmodelpath = modelpath
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model_file = os.path.join(segmodelpath, "segment.pt")
    if not os.path.exists(model_file):
        raise FileNotFoundError(f"Model file not found: {model_file}")
    try:
        if pretrained:
            weights = 'DEFAULT'  
        else:
            weights = None
            
        model = torchvision.models.segmentation.__dict__[model_name](weights=weights, aux_loss=True)

        model.classifier[-1] = torch.nn.Conv2d(
            model.classifier[-1].in_channels, 
            1, 
            kernel_size=model.classifier[-1].kernel_size
        )
        
        if device.type == "cuda":
            model = torch.nn.DataParallel(model)
        
        model.to(device)
        print(f"Loading model from: {model_file}")
        checkpoint = torch.load(model_file, map_location=device, weights_only=False)
        
        state_dict = checkpoint['state_dict']
        filtered_state_dict = {}
        for key, value in state_dict.items():
            if 'aux_classifier' not in key:
                filtered_state_dict[key] = value

        model.load_state_dict(filtered_state_dict, strict=False)
        model.eval()
        print(f"Model loaded successfully on {device}")
        return model
        
    except Exception as e:
        print(f"Error loading model: {e}")
        raise

def EchoSeg(echo_read,save_seg='./',save_beats='./',model_name="deeplabv3_resnet50", modelpath= './checkpoint/EchoSeg/',  device=None):
    view_files = echo_read['input_ids'][2]
    model = load_echoseg_model(model_name=model_name, modelpath=modelpath)
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # view_files is (3, 16, 224, 224) -> convert to (16, 3, 224, 224)
    try:   
        frames = torch.tensor(view_files).permute(1, 0, 2, 3)  # (C,T,H,W) -> (T,C,H,W)
        frames = torch.nn.functional.interpolate(
            frames, size=(112, 112), mode='bilinear', align_corners=False)
    except Exception as e:
        print(f"Error processing tensor data: {e}")
        return None
    
    os.makedirs(save_seg, exist_ok=True)
    os.makedirs(os.path.join(save_seg, "videos"), exist_ok=True)
    os.makedirs(os.path.join(save_seg, "size"), exist_ok=True)
    
    segmentation_masks = []
    original_frames = []
    
    # normalize frames
    mean = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1)
    std = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1)
    
    with torch.no_grad():
        for i, frame in enumerate(frames):
            frame_cpu = frame.cpu().numpy()  # Shape: (C, H, W)
            frame_denormalized = frame_cpu * std.numpy() + mean.numpy()
            frame_denormalized = np.clip(frame_denormalized, 0, 255).astype(np.uint8)
            original_frames.append(frame_denormalized)
            
            frame_tensor = frame.float() / 255.0 
            frame_tensor = frame.unsqueeze(0)
            frame_tensor = frame_tensor.to(device)

            output = model(frame_tensor)
            if isinstance(output, dict):
                pred = output['out']
            else:
                pred = output
            
            pred = torch.sigmoid(pred)
            mask = (pred > 0.5).squeeze().cpu().numpy()
            segmentation_masks.append(mask)
            
            if i % 10 == 0:
                print(f"Processed {i+1}/{len(frames)} frames")

    video = np.array(original_frames)  # Shape: (frames, C, H, W)
    # Ensure video is in correct format: (frames, channels, height, width)
    if len(video.shape) == 3:
        # If grayscale, replicate to 3 channels
        video = np.stack([video, video, video], axis=1)  # (frames, 3, H, W)
    
    f, c, h, w = video.shape
    assert c == 3, f"Expected 3 channels, got {c}"
    
    logit = np.array(segmentation_masks)  # (frames, height, width)
    video = video.astype(np.float32)

    video_left = video.copy()  
    video_right = video.copy() 
    for i in range(f):
        # Apply segmentation overlay on red channel
        video_right[i, 0, :, :] = np.maximum(255.0 * logit[i], video_right[i, 0, :, :])
    
    video = np.concatenate((video_left, video_right), 3)  # width
    video = np.concatenate((video, np.zeros_like(video)), 2)  # heigh
    size = (logit > 0).sum((1, 2))
    
    trim_min = sorted(size)[round(len(size) ** 0.05)]
    trim_max = sorted(size)[round(len(size) ** 0.95)]
    trim_range = trim_max - trim_min
    systole = set(scipy.signal.find_peaks(-size, distance=20, prominence=(0.50 * trim_range))[0])
    diastole = set(scipy.signal.find_peaks(size, distance=20, prominence=(0.50 * trim_range))[0])
    
    fig = plt.figure(figsize=(size.shape[0] / 50 * 1.5, 3))
    plt.scatter(np.arange(size.shape[0]) / 50, size, s=1)
    ylim = plt.ylim()
    for s in systole:
        plt.plot(np.array([s, s]) / 50, ylim, linewidth=1, color='red', label='Systole' if s == list(systole)[0] else "")
    for s in diastole:
        plt.plot(np.array([s, s]) / 50, ylim, linewidth=1, color='blue', label='Diastole' if s == list(diastole)[0] else "")
    plt.ylim(ylim)
    plt.title("Cardiac Segmentation Size Over Time")
    plt.xlabel("Time (seconds)")
    plt.ylabel("Segmentation Size (pixels)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(save_seg, "size", "example_video.png"))
    plt.close(fig)
    
    size_normalized = size.copy()
    size_normalized -= size_normalized.min()
    if size_normalized.max() > 0:
        size_normalized = size_normalized / size_normalized.max()
    size_normalized = 1 - size_normalized 
    
    for (frame_idx, s) in enumerate(size_normalized):
        x_pos = int(round(frame_idx / len(size_normalized) * (w * 2 - 20) + 10)) 
        y_pos = int(round(h + 15 + 100 * s))  

        if 0 <= y_pos < video.shape[2] and 0 <= x_pos < video.shape[3]:
            video[:, :, y_pos, x_pos] = 255.0
        
        if frame_idx in systole:
            y_start = h + 15
            y_end = min(h + 115, video.shape[2])
            if 0 <= x_pos < video.shape[3] and y_start < video.shape[2]:
                for channel in range(3):
                    if channel == 0:  # r
                        video[:, channel, y_start:y_end, x_pos] = 255
                    else:
                        video[:, channel, y_start:y_end, x_pos] = 0
        
        if frame_idx in diastole:
            y_start = h + 15
            y_end = min(h + 115, video.shape[2])
            if 0 <= x_pos < video.shape[3] and y_start < video.shape[2]:
                for channel in range(3):
                    if channel == 2:  # b
                        video[:, channel, y_start:y_end, x_pos] = 255
                    else:
                        video[:, channel, y_start:y_end, x_pos] = 0

        if 0 <= y_pos < video.shape[2] and 0 <= x_pos < video.shape[3]:
            try:
                r, c = skimage.draw.disk((y_pos, x_pos), 3.0)
                valid_indices = (r >= 0) & (r < video.shape[2]) & (c >= 0) & (c < video.shape[3])
                valid_r = r[valid_indices]
                valid_c = c[valid_indices]
                
                if len(valid_r) > 0 and len(valid_c) > 0:
                    video[frame_idx, :, valid_r, valid_c] = 255.0
            except Exception as e:
                print(f"Warning: Could not draw circle at frame {frame_idx}: {e}")
    
    video = video.transpose(1, 0, 2, 3)  # (3, frames, height, width)
    video = video.astype(np.uint8)
    output_video_path = os.path.join(save_seg, "video_segmentation.avi")
    savevideo(output_video_path, video, 30)
    echo_images(video, image_path=save_beats)
    return 
