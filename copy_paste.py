import os
import sys
import cv2
import torch
import json
import random
import copy
import shutil
import numpy as np
from tqdm import tqdm
from PIL import Image  # Added for OpenCV to PIL conversion

sys.path.append(os.path.join(os.getcwd(), "sam2"))
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
from diffusers import AutoPipelineForImage2Image
import argparse 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def get_annotations(coco_json):
    res = {}
    for annotation in coco_json["annotations"]:
        image_id = annotation["image_id"]
        if image_id not in res:
            res[image_id] = []
        res[image_id].append(annotation)
    return res 

def visualize_dataset(json_path, image_dir, output_vis_dir, num_samples=10):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    os.makedirs(output_vis_dir, exist_ok=True)
    
    cat_map = {cat['id']: cat['name'] for cat in data.get('categories', [])}

    img_to_anns = {}
    for ann in data['annotations']:
        iid = ann['image_id']
        if iid not in img_to_anns: img_to_anns[iid] = []
        img_to_anns[iid].append(ann)
        
    all_images = data['images']
    if len(all_images) > num_samples:
        images = random.sample(all_images, num_samples)
    else:
        images = all_images
    
    for img_info in images:
        file_name = img_info['file_name']
        img_path = os.path.join(image_dir, file_name)
            
        image = cv2.imread(img_path)        
        anns = img_to_anns.get(img_info['id'], [])
        
        for ann in anns:
            x, y, w, h = map(int, ann['bbox'])
            cat_id = ann['category_id']
            
            class_name = cat_map.get(cat_id, str(cat_id))            
            cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)            
            label = f"{class_name}"
            (w_text, h_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x, y - 20), (x + w_text, y), (0, 255, 0), -1)
            cv2.putText(image, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
        cv2.imwrite(os.path.join(output_vis_dir, f"vis_{file_name}"), image)

def transform_crop(crop_rgba, scale_range=(0.8, 1.2), angle_range=(-15, 15)):
    """Randomly resize and rotate the RGBA crop."""
    scale = random.uniform(*scale_range)
    angle = random.uniform(*angle_range)
    
    h, w = crop_rgba.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    M[0, 2] += (new_w / 2) - center[0]
    M[1, 2] += (new_h / 2) - center[1]
    
    transformed = cv2.warpAffine(
        crop_rgba, M, (new_w, new_h), 
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0)
    )
    return transformed

def check_overlap(new_box, existing_boxes):
    """Check if the new_box [x, y, w, h] overlaps with any existing_boxes."""
    nx, ny, nw, nh = new_box
    for box in existing_boxes:
        bx, by, bw, bh = box
        # Check for intersection
        if not (nx + nw <= bx or nx >= bx + bw or ny + nh <= by or ny >= by + bh):
            return True # Overlap found
    return False

def blend_transparent(background, overlay, x, y):
    """Alpha blend an RGBA overlay onto an RGB background at (x, y)."""
    h, w = overlay.shape[0], overlay.shape[1]
    
    if y + h > background.shape[0] or x + w > background.shape[1]:
        return background # Failsafe
        
    alpha_s = overlay[:, :, 3] / 255.0
    alpha_l = 1.0 - alpha_s

    for c in range(3):
        background[y:y+h, x:x+w, c] = (alpha_s * overlay[:, :, c] +
                                       alpha_l * background[y:y+h, x:x+w, c])
    return background
                
def main(args):
    input_dir = args.input_dir
    output_dir = args.output_dir
    num_epochs = args.num_epochs 
    
    os.makedirs(output_dir, exist_ok=True)

    print("Loading SAM 2...")
    sam2 = SAM2ImagePredictor(build_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2/checkpoints/sam2.1_hiera_large.pt"))
    sam2.model.to(DEVICE)
    
    flux_pipe = None
    if args.flux:
        print("Loading Flux 1...")
        flux_pipe = AutoPipelineForImage2Image.from_pretrained(
            "black-forest-labs/FLUX.1-dev", 
            torch_dtype=torch.bfloat16
        ).to(DEVICE)
    
    for dataset in tqdm(os.listdir(input_dir), desc="Datasets"):
        # Setup directories and copy test/valid sets
        shutil.copytree(os.path.join(input_dir, dataset, "valid"), os.path.join(output_dir, dataset, "valid"), dirs_exist_ok=True)
        shutil.copytree(os.path.join(input_dir, dataset, "test"), os.path.join(output_dir, dataset, "test"), dirs_exist_ok=True)
        shutil.copyfile(os.path.join(input_dir, dataset, "README.dataset.txt"), os.path.join(output_dir, dataset, "README.dataset.txt"))
            
        dataset_path = os.path.join(input_dir, dataset)
        if not os.path.isdir(dataset_path): continue

        train_dir = os.path.join(dataset_path, "train")
        anno_file = os.path.join(train_dir, "_annotations.coco.json")
        os.makedirs(os.path.join(output_dir, dataset, "train"), exist_ok=True)
        
        with open(anno_file, 'r') as f:
            train_json = json.load(f)

        annotations_dict = get_annotations(train_json)

        print(f"Extracting object crops for {dataset}...")
        crops_db = {} # Format: {category_id: [rgba_image1, rgba_image2, ...]}
        
        for image_info in tqdm(train_json["images"], desc="Extracting Crops"):
            image_id = image_info["id"]
            image_path = os.path.join(train_dir, image_info["file_name"])
            
            # Read BGR for cropping, but convert to RGB for SAM2 predictions
            image_bgr = cv2.imread(image_path)
            if image_bgr is None: continue
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            sam2.set_image(image_rgb)
            
            anns = annotations_dict.get(image_id, [])
            for ann in anns:
                cat_id = ann['category_id']
                x, y, w, h = ann['bbox']
                
                # SAM2 requires [x_min, y_min, x_max, y_max] format
                input_box = np.array([x, y, x + w, y + h])
                masks, _, _ = sam2.predict(
                    point_coords=None,
                    point_labels=None,
                    box=input_box,
                    multimask_output=False,
                )
                
                mask = masks[0] # Boolean mask of the object
                
                # Find the tight bounding box of the mask to crop it out
                y_indices, x_indices = np.where(mask)
                if len(y_indices) == 0 or len(x_indices) == 0: 
                    continue # Empty mask, skip
                
                y_min, y_max = y_indices.min(), y_indices.max()
                x_min, x_max = x_indices.min(), x_indices.max()
                
                # Extract BGR crop and the mask
                crop_bgr = image_bgr[y_min:y_max+1, x_min:x_max+1]
                crop_mask = mask[y_min:y_max+1, x_min:x_max+1]
                
                # Create RGBA crop
                crop_rgba = np.zeros((crop_bgr.shape[0], crop_bgr.shape[1], 4), dtype=np.uint8)
                crop_rgba[..., :3] = crop_bgr
                crop_rgba[..., 3] = crop_mask * 255 # Alpha channel
                
                if cat_id not in crops_db:
                    crops_db[cat_id] = []
                crops_db[cat_id].append(crop_rgba)

        augmented_json = {
            "info": train_json.get("info", {}),
            "licenses": train_json.get("licenses", []),
            "images": [],
            "annotations": [],
            "categories": train_json["categories"]
        }
        
        image_buffer = []
        MAX_BUFFER_SIZE = 20
        new_img_id = 0
        new_ann_id = 0
        
        for epoch in range(num_epochs):            
            for image_info in tqdm(train_json["images"], desc=f"Epoch {epoch+1}/{num_epochs}"):
                image_id = image_info["id"]
                image_filename = image_info["file_name"]
                image_path = os.path.join(train_dir, image_filename)
                
                image = cv2.imread(image_path)
                if image is None: continue
                img_h, img_w = image.shape[:2]
                
                anns = annotations_dict.get(image_id, [])
                bboxes = [a['bbox'] for a in anns]
                category_ids = [a['category_id'] for a in anns]

                image_buffer.append({'image': image, 'bboxes': bboxes, 'category_ids': category_ids})
                if len(image_buffer) > MAX_BUFFER_SIZE:
                    image_buffer.pop(0)
                    
                final_image = image.copy()
                final_bboxes = copy.deepcopy(bboxes)
                final_cats = copy.deepcopy(category_ids)
                
                # Determine which categories exist in the current image
                existing_cats = list(set(category_ids))
                
                # Randomly choose how many items to paste (e.g., up to 3)
                num_pastes = random.randint(1, 3) if existing_cats else 0
                any_successful_paste = False
                
                for _ in range(num_pastes):
                    # Only add crops of objects that already exist in this image
                    target_cat = random.choice(existing_cats)
                    
                    if target_cat not in crops_db or not crops_db[target_cat]:
                        continue
                        
                    # Get a random crop of this category
                    crop = random.choice(crops_db[target_cat])
                    
                    # Transform it (size and orientation)
                    transformed_crop = transform_crop(crop)
                    crop_h, crop_w = transformed_crop.shape[:2]
                    
                    # Try to find a valid location without overlap (max 50 attempts)
                    for _attempt in range(50):
                        # Ensure the crop fits inside the image bounds
                        if img_w - crop_w <= 0 or img_h - crop_h <= 0:
                            break 
                            
                        rand_x = random.randint(0, img_w - crop_w)
                        rand_y = random.randint(0, img_h - crop_h)
                        new_bbox = [rand_x, rand_y, crop_w, crop_h]
                        
                        if not check_overlap(new_bbox, final_bboxes):
                            # Paste successful
                            final_image = blend_transparent(final_image, transformed_crop, rand_x, rand_y)
                            final_bboxes.append(new_bbox)
                            final_cats.append(target_cat)
                            any_successful_paste = True
                            break
                            
                if args.flux and any_successful_paste and flux_pipe is not None:
                    # Convert BGR (OpenCV) to RGB (PIL)
                    final_image_rgb = cv2.cvtColor(final_image, cv2.COLOR_BGR2RGB)
                    composite_pil = Image.fromarray(final_image_rgb)
                    
                    # Run Flux harmonizer
                    integrated_pil = flux_pipe( 
                        prompt="high quality, photorealistic, seamless lighting and shadows", 
                        image=composite_pil, 
                        strength=0.35, 
                        guidance_scale=3.5 
                    ).images[0]
                    
                    # Convert RGB (PIL) back to BGR (OpenCV)
                    final_image = cv2.cvtColor(np.array(integrated_pil), cv2.COLOR_RGB2BGR)
                  
                # Save the new augmented image
                new_filename = f"{os.path.splitext(image_filename)[0]}_ep{epoch}.jpg"
                output_path = os.path.join(output_dir, dataset, "train", new_filename)
                cv2.imwrite(output_path, final_image)
                
                augmented_json["images"].append({
                    "id": new_img_id,
                    "file_name": new_filename,
                    "height": final_image.shape[0],
                    "width": final_image.shape[1]
                })
                
                for bbox, cat_id in zip(final_bboxes, final_cats):
                    if isinstance(bbox, np.ndarray):
                        bbox = bbox.tolist()
                    
                    bbox = [float(x) for x in bbox]
                    area = bbox[2] * bbox[3]
                    
                    augmented_json["annotations"].append({
                        "id": int(new_ann_id),           
                        "image_id": int(new_img_id),     
                        "category_id": int(cat_id),      
                        "bbox": bbox,                    
                        "area": float(area),             
                        "iscrowd": 0
                    })
                    new_ann_id += 1
                
                new_img_id += 1
        
        output_json_path = os.path.join(output_dir, dataset, "train", "_annotations.coco.json")
        with open(output_json_path, "w") as f:
            json.dump(augmented_json, f)
        
        if args.visualize:
            visualize_dataset(output_json_path, os.path.join(output_dir, dataset, "train"), 
                              os.path.join(output_dir, dataset, "visualize"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Augmentation for Image Dataset")
    parser.add_argument("--input_dir", default="/home/nperi/Workspace/copy-paste/rf20vl")
    parser.add_argument("--output_dir", default="/home/nperi/Workspace/copy-paste/rf20vl_augmented")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of times to process the dataset")
    parser.add_argument("--visualize", action='store_true', help="Visualize output samples")
    parser.add_argument("--flux", action='store_true')
    
    args = parser.parse_args()
    main(args)