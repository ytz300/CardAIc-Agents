import os
import glob
import torch
import torchvision
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import cv2
import pydicom
import csv
from PIL import Image
import torchvision.transforms as T
import torch.nn.functional as F

frames_to_take=32
frame_stride=2
video_size=224
mean = torch.tensor([29.110628, 28.076836, 29.096405]).reshape(3, 1, 1, 1)
std = torch.tensor([47.989223, 46.456997, 47.20083]).reshape(3, 1, 1, 1)
COARSE_VIEWS=['A2C',
 'A3C',
 'A4C',
 'A5C',
 'Apical_Doppler',
 'Doppler_Parasternal_Long',
 'Doppler_Parasternal_Short',
 'Parasternal_Long',
 'Parasternal_Short',
 'SSN',
 'Subcostal']

# fill none
video_frames = torch.zeros(16,3, 224, 224) 
mean_ = torch.tensor([29.110628, 28.076836, 29.096405])  # RGB mean values
std_ = torch.tensor([47.989223, 46.456997, 47.20083])   # RGB std values
mean_ = mean_.view(1, 3, 1, 1)  # [1, 3, 1, 1]
std_ = std_.view(1, 3, 1, 1)    # [1, 3, 1, 1]
video_frames = video_frames.sub(mean_).div(std_)
video_frames_fill = video_frames.permute(1,0,2,3)



def echo_video(tensor_list):
    echo_list = []
    for i in range(tensor_list.shape[0]):
        x = tensor_list[i]  # Shape: [3, 16, 224, 224]
        x_min = x.min()
        x_max = x.max()
        x_norm = (x - x_min) / (x_max - x_min + 1e-8)  # Avoid division by zero
        x_permuted = x_norm.permute(1, 0, 2, 3)
        echo_list.append(x_permuted)
    return echo_list

def save_videos_images(ordered_files, video_path,image_path='output_images'):
    final_images = []
    to_pil = T.ToPILImage()
    for idx, video_clip in enumerate(ordered_files):
        if isinstance(video_clip, np.ndarray):
            temp = torch.from_numpy(video_clip).float()  
        else:
            temp = video_clip
        
        video_clip = temp.permute(1, 2, 3, 0)  # Shape will be [16, 224, 224, 3]
        # Define the video writer
        video_filename = os.path.join(video_path, f"video_{idx + 1}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for mp4
        frame_height, frame_width = video_clip.shape[1], video_clip.shape[2]
        out = cv2.VideoWriter(video_filename, fourcc, 30, (frame_width, frame_height))
        
        # Write each frame to the video file
        for frame in video_clip:
            frame_normalized = (frame - torch.min(frame)) / (torch.max(frame) - torch.min(frame)+ 1e-8)  # Normalize to [0, 1]
            frame_scaled = torch.clip(frame_normalized * 255, 0, 255)  # Scale to [0, 255] and clip
            frame_bgr = frame_scaled.to(torch.uint8)  
            
            frame_bgr_np = frame_bgr.cpu().numpy() 
            frame_bgr = cv2.cvtColor(frame_bgr_np, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)  # Write the frame to the video
        out.release()
        print(f"Video {idx + 1} saved to {video_filename}")
        
        
        # image processing
        # x_reshaped = temp.permute(1, 0, 2, 3)# Shape: (16, 224, 224)
        x_down = F.interpolate(temp, size=(84, 84), mode='bilinear', align_corners=False)
        # Step 2: Create 4x4 grid of frames
        rows = []
        for j in range(0, 16, 4):
            row = torch.cat([x_down[:, k, :, :] for k in range(j, j + 4)], dim=2)  # Concat horizontally
            rows.append(row)
        final_image = torch.cat(rows, dim=1)  
        
        final_images.append(to_pil(final_image))# Concat vertically

        # Step 3: Convert to image and save  (here we save firstly)
        os.makedirs(image_path, exist_ok=True)
        img_np = final_image.detach().cpu().permute(1, 2, 0).numpy()  # [H, W, C]
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min()+ 1e-8)  # Normalize to [0, 1]
        img_np = (img_np * 255).astype('uint8')  # Convert to [0, 255] uint8

        img_pil = Image.fromarray(img_np)
        save_path = os.path.join(image_path, f'final_image_video_{idx}.png')
        img_pil.save(save_path)

        print(f"Image for video {idx} has been saved to {save_path}")
    # final_image.shape #[3, 336, 336]


def echo_images(tensor_list, image_path='output_images'):
    final_images = []
    to_pil = T.ToPILImage()

    if isinstance(tensor_list, np.ndarray):
        temp = torch.from_numpy(tensor_list).float()  
    else:
        temp = tensor_list
    
    if temp.dim() == 3:
        temp = temp.unsqueeze(0)
    _, _, H, W = temp.shape
    temp_cropped = temp[:, :, 0:H//2, W//2:W]

    x_down = F.interpolate(temp_cropped, size=(84, 84), mode='bilinear', align_corners=False)
    # Step 2: Create 4x4 grid of frames
    rows = []
    for j in range(0, 16, 4):
        row = torch.cat([x_down[:, k, :, :] for k in range(j, j + 4)], dim=2)  # Concat horizontally
        rows.append(row)
    final_image = torch.cat(rows, dim=1)  
    
    final_images.append(to_pil(final_image))# Concat vertically

    # Step 3: Convert to image and save  (here we save firstly)
    os.makedirs(image_path, exist_ok=True)
    img_np = final_image.detach().cpu().permute(1, 2, 0).numpy()  # [H, W, C]
    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min()+ 1e-8)  # Normalize to [0, 1]
    img_np = (img_np * 255).astype('uint8')  # Convert to [0, 255] uint8

    img_pil = Image.fromarray(img_np)
    save_path = os.path.join(image_path, f'seg_image_video.png')
    img_pil.save(save_path)

    print(f"Image for video has been saved to {save_path}")
    # print(final_image.shape) #[3, 336, 336]
    return final_images
                    
def crop_and_scale(img, res=(224, 224), interpolation=cv2.INTER_CUBIC, zoom=0.1):
    in_res = (img.shape[1], img.shape[0])
    r_in = in_res[0] / in_res[1]
    r_out = res[0] / res[1]

    if r_in > r_out:
        padding = int(round((in_res[0] - r_out * in_res[1]) / 2))
        img = img[:, padding:-padding]
    if r_in < r_out:
        padding = int(round((in_res[1] - in_res[0] / r_out) / 2))
        img = img[padding:-padding]
    if zoom != 0:
        pad_x = round(int(img.shape[1] * zoom))
        pad_y = round(int(img.shape[0] * zoom))
        img = img[pad_y:-pad_y, pad_x:-pad_x]

    img = cv2.resize(img, res, interpolation=interpolation)
    return img

def mask_outside_ultrasound(original_pixels: np.array) -> np.array:
    try:
        testarray=np.copy(original_pixels)
        vid=np.copy(original_pixels)
        ##################### CREATE MASK #####################
        # Sum all the frames
        frame_sum = testarray[0].astype(np.float32)  # Start off the frameSum with the first frame
        frame_sum = cv2.cvtColor(frame_sum, cv2.COLOR_YUV2RGB)
        frame_sum = cv2.cvtColor(frame_sum, cv2.COLOR_RGB2GRAY)
        frame_sum = np.where(frame_sum > 0, 1, 0) # make all non-zero values 1
        frames = testarray.shape[0]
        for i in range(frames): # Go through every frame
            frame = testarray[i, :, :, :].astype(np.uint8)
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2RGB)
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            frame = np.where(frame>0,1,0) # make all non-zero values 1
            frame_sum = np.add(frame_sum,frame)

        # Erode to get rid of the EKG tracing
        kernel = np.ones((3,3), np.uint8)
        frame_sum = cv2.erode(np.uint8(frame_sum), kernel, iterations=10)

        # Make binary
        frame_sum = np.where(frame_sum > 0, 1, 0)

        # Make the difference frame fr difference between 1st and last frame
        # This gets rid of static elements
        frame0 = testarray[0].astype(np.uint8)
        frame0 = cv2.cvtColor(frame0, cv2.COLOR_YUV2RGB)
        frame0 = cv2.cvtColor(frame0, cv2.COLOR_RGB2GRAY)
        frame_last = testarray[testarray.shape[0] - 1].astype(np.uint8)
        frame_last = cv2.cvtColor(frame_last, cv2.COLOR_YUV2RGB)
        frame_last = cv2.cvtColor(frame_last, cv2.COLOR_RGB2GRAY)
        frame_diff = abs(np.subtract(frame0, frame_last))
        frame_diff = np.where(frame_diff > 0, 1, 0)

        # Ensure the upper left hand corner 20x20 box all 0s.
        # There is a weird dot that appears here some frames on Stanford echoes
        frame_diff[0:20, 0:20] = np.zeros([20, 20])

        # Take the overlap of the sum frame and the difference frame
        frame_overlap = np.add(frame_sum,frame_diff)
        frame_overlap = np.where(frame_overlap > 1, 1, 0)

        # Dilate
        kernel = np.ones((3,3), np.uint8)
        frame_overlap = cv2.dilate(np.uint8(frame_overlap), kernel, iterations=10).astype(np.uint8)

        # Fill everything that's outside the mask sector with some other number like 100
        cv2.floodFill(frame_overlap, None, (0,0), 100)
        # make all non-100 values 255. The rest are 0
        frame_overlap = np.where(frame_overlap!=100,255,0).astype(np.uint8)
        contours, hierarchy = cv2.findContours(frame_overlap, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        # contours[0] has shape (445, 1, 2). 445 coordinates. each coord is 1 row, 2 numbers
        # Find the convex hull
        for i in range(len(contours)):
            hull = cv2.convexHull(contours[i])
            cv2.drawContours(frame_overlap, [hull], -1, (255, 0, 0), 3)
        frame_overlap = np.where(frame_overlap > 0, 1, 0).astype(np.uint8) #make all non-0 values 1
        # Fill everything that's outside hull with some other number like 100
        cv2.floodFill(frame_overlap, None, (0,0), 100)
        # make all non-100 values 255. The rest are 0
        frame_overlap = np.array(np.where(frame_overlap != 100, 255, 0),dtype=bool)
        ################## Create your .avi file and apply mask ##################
        # Store the dimension values

        # Apply the mask to every frame and channel (changing in place)
        for i in range(len(vid)):
            frame = vid[i, :, :, :].astype('uint8')
            frame = cv2.cvtColor(frame, cv2.COLOR_YUV2BGR)
            frame = cv2.bitwise_and(frame, frame, mask = frame_overlap.astype(np.uint8))
            vid[i,:,:,:]=frame
        return vid
    except Exception as e:
        print("Error masking returned as is.")
        return vid

def append_to_csv(confidence, view_list, filename,file_path_csv,stack_of_nf,d_path):    
    headers = ["filename", "confidence", "view_list","stack_of_nf","d_path"]
    row = [filename, confidence, view_list,stack_of_nf,d_path]
    try:
        with open(file_path_csv, mode='a', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(headers)
            writer.writerow(row)
    except Exception as e:
        print(f"An error occurred while writing to the CSV file: {e}")
        
def select_top_unique_views(confidence, view_list, top_n=11):
    # Convert confidence to float if it's a string
    if isinstance(confidence[0], str):
        confidence_float = [float(conf) for conf in confidence]
    else:
        confidence_float = confidence
        
    # Create a DataFrame with views, confidence values, and their original indices
    df = pd.DataFrame({
        'view': view_list,
        'confidence': confidence_float
    })

    # Sort by confidence in descending order and drop duplicates
    df_sorted = df.sort_values(by='confidence', ascending=False).drop_duplicates(subset='view')

    # Select the top N unique views based on sorted confidence
    selected_df = df_sorted.head(top_n)
    
    # Get the original indices of the selected views
    selected_indices = selected_df.index.tolist()
    selected_views = selected_df['view'].tolist()
    selected_confidence = selected_df['confidence'].tolist()
    
    # Sort selected views according to the order in COARSE_VIEWS
    selected_views_sorted = sorted(selected_views, key=lambda x: COARSE_VIEWS.index(x))
    selected_confidence_sorted = [selected_confidence[selected_views.index(view)] for view in selected_views_sorted]
    selected_indices_sorted = [selected_indices[selected_views.index(view)] for view in selected_views_sorted]
    return selected_confidence_sorted, selected_views_sorted, selected_indices_sorted


def process_dicoms(INPUT):
    dicom_paths = glob.glob(f'{INPUT}/*.dcm',recursive=True)
    stack_of_videos=[]
    stack_of_nf=[]
    d_path=[]
    for _, dicom_path in tqdm(enumerate(dicom_paths),total=len(dicom_paths)):
        try:
            # simple dicom_processing
            dcm=pydicom.dcmread(dicom_path)
            pixels = dcm.pixel_array
            
            # exclude images like (600,800) or (600,800,3)
            if pixels.ndim < 3 or pixels.shape[2]==3:
                continue 
                
            # if single channel repeat to 3 channels    
            if pixels.ndim==3:
                
                pixels = np.repeat(pixels[..., None], 3, axis=3)
            
            # mask everything outside ultrasound region
            pixels=mask_outside_ultrasound(dcm.pixel_array)
            
            #model specific preprocessing
            x = np.zeros((len(pixels),224,224,3))
            for i in range(len(x)):
                x[i] = crop_and_scale(pixels[i])
            
            x = torch.as_tensor(x, dtype=torch.float).permute([3,0,1,2])
            # normalize
            x.sub_(mean).div_(std)
        
            ## if not enough frames add padding
            if x.shape[1] < frames_to_take:
                padding = torch.zeros(
                (
                    3,
                    frames_to_take - x.shape[1],
                    video_size,
                    video_size,
                ),
                dtype=torch.float,
                )
                x = torch.cat((x, padding), dim=1)
                
            nframe = x.shape[1]   
            start=0
            stack_of_videos.append(x[:, start : ( start + frames_to_take) : frame_stride, : , : ])
            stack_of_nf.append(x.shape[1])
            d_path.append(dicom_path.split("/")[-1])
            
        except Exception as e:
            print("corrupt file")
            print(str(e))
            
    if not stack_of_videos:
        print("Error: No valid videos were processed. The stack_of_videos list is empty.")
        return None,None,None  # Or handle this case as needed
    else:
        stack_of_videos=torch.stack(stack_of_videos)
        return stack_of_videos,stack_of_nf,d_path

        
def get_view_list(stack_of_videos,filename,save_dir,stack_of_nf,d_path,visualize=False): 
    file_path_csv = os.path.join(save_dir, 'pred.csv')
    if stack_of_videos is None:
        confidence, view_list = None, None
        append_to_csv(confidence, view_list, filename,file_path_csv,stack_of_nf,d_path)
        return confidence, view_list,filename,file_path_csv,stack_of_nf,d_path,None
    else:
        stack_of_first_frames = stack_of_videos[:,:,0,:,:].to(device) # [42, 3, 16, 224, 224]
        with torch.no_grad():
            out_logits=view_classifier(stack_of_first_frames)   # 1,3,224,224 [50, 3, 224, 224]
            
        import torch.nn.functional as F
        pred_softmax = F.softmax(out_logits, dim=1)
        if isinstance(out_logits, torch.Tensor):
            confidence = ["{0:.3f}".format(torch.amax(p).item()) for p in pred_softmax]
        else:
            confidence = ["{0:.3f}".format(np.amax(p)) for p in pred_softmax]
                
        out_views=torch.argmax(out_logits,dim=1)
        view_list = [COARSE_VIEWS[v] for v in out_views]
        
        confidence, view_list,selected_indices=select_top_unique_views(confidence, view_list, top_n=11)

        # visualize images and the assigned views
        ordered_files=[]
        nf=[]
        dpath=[]
        if len(view_list)>0 and visualize:
            print("Preprocessed and normalized video inputs")
            rows, cols = (len(view_list) // 12 + (len(view_list) % 9 > 0)), 12
            if rows <= 0:
                rows = 1  # Set a default value
            if cols <= 0:
                cols = 1  # Set a default value
            fig, axes = plt.subplots(rows, cols, figsize=(cols, rows))
            axes = axes.flatten()
            
            aligned_view_list = []
            for view in COARSE_VIEWS:
                if view in view_list:
                    aligned_view_list.append(view)  
                else:
                    aligned_view_list.append(None) 

            collected_images = []
            collected_labels = []
            for i in range(len(COARSE_VIEWS)):
                if aligned_view_list[i] is None:
                    ordered_files.append(video_frames_fill)
                    continue
                else:
                    i = i - aligned_view_list[:i].count(None)
                    ix = selected_indices[i]
                    display_image = (stack_of_first_frames[ix].cpu().permute([1,2,0]) * 255).numpy()
                    
                    ######
                    img_np = display_image  # display_image is already [H, W, C] numpy array
                    img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)  # Normalize to [0, 1]
                    img_np = (img_np * 255).astype('uint8')  # Convert to [0, 255] uint8
                    # save single without text
                    from PIL import Image, ImageDraw, ImageFont  # Add ImageDraw and ImageFont here
                    os.makedirs(save_dir, exist_ok=True)  # Ensure directory exists
                    img_pil = Image.fromarray(img_np)
                    save_path = os.path.join(save_dir, f'view_{COARSE_VIEWS[i]}_{filename}.png')
                    img_pil.save(save_path)
                    print(f"Saved view {COARSE_VIEWS[i]} to {save_path}")

                    # save all with text
                    # Add text to the image using PIL
                    img_pil_temp = Image.fromarray(img_np)
                    draw = ImageDraw.Draw(img_pil_temp)
                    
                    # Add view name and confidence text
                    view_text = view_list[i].replace("_", " ")
                    conf_text = f"Conf: {confidence[i]}"
                    
                    # You might need to adjust font size or use default font
                    try:
                        font = ImageFont.truetype("arial.ttf", 40)
                    except:
                        font = ImageFont.load_default()
                    
                    draw.text((10, 10), view_text, fill=(255, 255, 0), font=font)
                    draw.text((10, 30), conf_text, fill=(255, 255, 0), font=font)
                    
                    img_with_text = np.array(img_pil_temp)
                    collected_images.append(img_with_text)
                    collected_labels.append(f"{COARSE_VIEWS[i]}: {confidence[i]}")
                    ################################################
                    # save selected.cpu().numpy()
                    temp = stack_of_videos[ix,:,:,:,:]
                    ordered_files.append(temp)
                    
                    # save nf 
                    nf.append(stack_of_nf[ix])
                    dpath.append(d_path[ix])
            
            rows, cols = 1, 11  
            img_height, img_width = 224, 224
            combined_img = np.zeros((rows * img_height, cols * img_width, 3), dtype=np.uint8)
            for idx, img in enumerate(collected_images[:11]):  # Ensure we don't exceed 12 slots
                row = idx // cols
                col = idx % cols
                start_row = row * img_height
                end_row = start_row + img_height
                start_col = col * img_width
                end_col = start_col + img_width
                combined_img[start_row:end_row, start_col:end_col] = img
            # Save the combined image
            os.makedirs(save_dir, exist_ok=True)
            combined_pil = Image.fromarray(combined_img)
            file_path_image = os.path.join(save_dir, f'{filename}.png')
            combined_pil.save(file_path_image, dpi=(300, 300))

            append_to_csv(confidence, view_list,filename,file_path_csv,nf,dpath) # nf: frame number； dpath：which dicom
        return confidence, view_list,filename,file_path_csv,nf,dpath,ordered_files


def initialize_view_classifier():
    """Initialize and load the view classifier model"""
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    vc_checkpoint = torch.load("./checkpoint/view_classifier.ckpt", map_location=device)
    vc_state_dict={key[6:]:value for key,value in vc_checkpoint['state_dict'].items()}
    view_classifier = torchvision.models.convnext_base()
    view_classifier.classifier[-1] = torch.nn.Linear(
        view_classifier.classifier[-1].in_features, 11
    )
    view_classifier.load_state_dict(vc_state_dict)
    view_classifier.to(device)
    view_classifier.eval()
    for param in view_classifier.parameters():
        param.requires_grad = False
    return view_classifier, device

def echo_process(filename,save_view_path='./',video_path='./',image_path='./', echopath=None, visualize=True):
    # Initialize the view classifier
    global view_classifier, device
    view_classifier, device = initialize_view_classifier()
    stack_of_videos, stack_of_nf, d_path = process_dicoms(echopath)  
    confidence, view_list,filename,file_path_csv,nf,dpath,view_files = get_view_list(stack_of_videos, filename, save_view_path, stack_of_nf, d_path, visualize=visualize)
    
    save_videos_images(view_files, video_path,image_path)    
    classifier_dict = {
        'confidence': confidence,
        'view_list': view_list,
        'filename': filename,
        'file_path_csv': file_path_csv,
        'nf': nf,
        'dpath': dpath
    }
    
    view_files  = {
        'input_ids': view_files,
    }
    
    print(classifier_dict)
    return view_files, classifier_dict
