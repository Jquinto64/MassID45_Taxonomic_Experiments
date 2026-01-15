# extract_and_resize_mp.py

import os
import json
import argparse
from PIL import Image
import numpy as np
from pycocotools import mask as mask_util
from tqdm import tqdm
import pandas as pd
import multiprocessing
from functools import partial
import cv2

# --- Helper functions (extract_with_bbox, extract_with_mask are unchanged) ---
def extract_with_bbox(img, bbox, padding_percentage):
    img_w, img_h = img.size
    x, y, w, h = bbox
    pad_x = w * padding_percentage
    pad_y = h * padding_percentage
    x1_clamped = max(0, x - pad_x)
    y1_clamped = max(0, y - pad_y)
    x2_clamped = min(img_w, x + w + pad_x)
    y2_clamped = min(img_h, y + h + pad_y)
    crop_box = (int(x1_clamped), int(y1_clamped), int(x2_clamped), int(y2_clamped))
    return img.crop(crop_box)

def extract_with_mask(img, segmentation, bbox, padding_percentage):
    img_w, img_h = img.size
    if isinstance(segmentation, list):
        rles = mask_util.frPyObjects(segmentation, img_h, img_w)
        rle = mask_util.merge(rles)
    elif isinstance(segmentation, dict) and 'counts' in segmentation:
        rle = segmentation
    else:
        raise TypeError("Unsupported segmentation type")
    binary_mask = mask_util.decode(rle)
    if len(binary_mask.shape) > 2:
        binary_mask = np.sum(binary_mask, axis=2)
    binary_mask = (binary_mask > 0).astype(np.uint8)
    img_rgba = img.convert("RGBA")
    img_array = np.array(img_rgba)
    img_array[:, :, 3] = img_array[:, :, 3] * binary_mask
    masked_img = Image.fromarray(img_array)
    return extract_with_bbox(masked_img, bbox, padding_percentage)

# --- NEW: Resizing functions to be used offline ---
def resize_with_letterbox(img_np, size, interpolation=cv2.INTER_CUBIC):
    """ Resizes an image while preserving aspect ratio by padding (letterboxing). """
    h, w = img_np.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized_img = cv2.resize(img_np, (new_w, new_h), interpolation=interpolation)
    
    canvas = np.full((size, size, 3), 255, dtype=np.uint8) # White canvas
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2
    
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img
    return canvas

def resize_with_crop(img_np, crop_size, resize_size, interpolation=cv2.INTER_CUBIC):
    """ Resizes shorter edge to `resize_size` and takes a center crop of `crop_size`. """
    h, w = img_np.shape[:2]
    
    # Resize shorter edge
    if h < w:
        new_h = resize_size
        new_w = int(w * (resize_size / h))
    else:
        new_w = resize_size
        new_h = int(h * (resize_size / w))
        
    resized_img = cv2.resize(img_np, (new_w, new_h), interpolation=interpolation)
    
    # Center crop
    y_offset = (new_h - crop_size) // 2
    x_offset = (new_w - crop_size) // 2
    
    cropped_img = resized_img[y_offset:y_offset + crop_size, x_offset:x_offset + crop_size]
    return cropped_img

# --- Worker function for multiprocessing (now includes resizing) ---

def process_annotation(ann_data, coco_root, output_dir, padding, method, cat_id_to_name, img_id_to_info, resize_mode, img_size):
    ann, split = ann_data
    try:
        # ... (Image loading logic is the same as before) ...
        image_id = ann['image_id']
        cat_id = ann['category_id']
        cat_name = cat_id_to_name.get(cat_id, 'unknown').replace(' ', '_')
        img_info = img_id_to_info[split].get(image_id)
        if not img_info: return None
        img_dir = os.path.join(coco_root, f'{split}2017')
        img_path = os.path.join(img_dir, img_info['file_name'])
        if not os.path.exists(img_path): return None

        with Image.open(img_path).convert('RGB') as img:
            if method == 'bbox':
                sub_image = extract_with_bbox(img, ann['bbox'], padding)
            else:
                sub_image = extract_with_mask(img, ann['segmentation'], ann['bbox'], padding)

            # *** NEW: Perform resizing before saving ***
            sub_image_np = np.array(sub_image)
            if resize_mode == 'letterbox':
                final_image_np = resize_with_letterbox(sub_image_np, size=img_size)
            elif resize_mode == 'resize_crop':
                # For resize_crop, the final size is the crop_size
                final_image_np = resize_with_crop(sub_image_np, crop_size=img_size, resize_size=int(img_size * 256/224))
            else: # 'none'
                final_image_np = sub_image_np
            
            final_image_pil = Image.fromarray(final_image_np)

            # Save the processed (and now resized) image
            images_output_dir = os.path.join(output_dir, 'images')
            output_class_dir = os.path.join(images_output_dir, cat_name)
            os.makedirs(output_class_dir, exist_ok=True)
            output_filename = f"{image_id}_{ann['id']}.png"
            output_path = os.path.join(output_class_dir, output_filename)
            final_image_pil.save(output_path, 'PNG')

            relative_path = os.path.join('images', cat_name, output_filename)
            return {'filepath': relative_path, 'class_name': cat_name, 'original_image_id': image_id}
    except Exception as e:
        print(f"Error processing annotation {ann.get('id', 'N/A')}: {e}")
        return None

# --- Main processing function (modified to pass resize args) ---

def process_dataset(coco_root, output_dir, splits, padding, method, num_workers, resize_mode, img_size):
    # ... (Loading all annotations is the same as before) ...
    all_annotations_with_split = []
    cat_id_to_name = {}
    img_id_to_info = {}
    for split in splits:
        ann_file = os.path.join(coco_root, 'annotations', f'instances_{split}2017.json')
        if not os.path.exists(ann_file): continue
        with open(ann_file, 'r') as f: data = json.load(f)
        for cat in data['categories']:
            if cat['id'] not in cat_id_to_name: cat_id_to_name[cat['id']] = cat['name']
        img_id_to_info[split] = {img['id']: img for img in data['images']}
        for ann in data['annotations']: all_annotations_with_split.append((ann, split))

    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)

    worker_func = partial(process_annotation,
                          coco_root=coco_root, output_dir=output_dir, padding=padding,
                          method=method, cat_id_to_name=cat_id_to_name,
                          img_id_to_info=img_id_to_info, resize_mode=resize_mode, img_size=img_size)

    all_metadata = []
    print(f"Starting extraction and resizing with {num_workers} workers...")
    with multiprocessing.Pool(processes=num_workers) as pool:
        results_iterator = pool.imap_unordered(worker_func, all_annotations_with_split)
        for result in tqdm(results_iterator, total=len(all_annotations_with_split)):
            if result is not None: all_metadata.append(result)

    df = pd.DataFrame(all_metadata)
    df.to_csv(os.path.join(output_dir, 'metadata.csv'), index=False)

def main():
    parser = argparse.ArgumentParser(description="Extract, resize, and save sub-images from COCO.")
    # ... (other args are the same) ...
    parser.add_argument('--coco-root', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    parser.add_argument('--padding', type=float, default=0.1)
    parser.add_argument('--method', type=str, default='bbox', choices=['bbox', 'mask'])
    parser.add_argument('--num-workers', type=int, default=os.cpu_count())
    # --- NEW: Arguments for offline resizing ---
    parser.add_argument('--resize-mode', type=str, default='letterbox', choices=['resize_crop', 'letterbox', 'none'],
                        help="How to resize images offline. 'resize_crop' is the torchvision default.")
    parser.add_argument('--img-size', type=int, default=224,
                        help="The final square size of the output images.")
    args = parser.parse_args()

    process_dataset(args.coco_root, args.output_dir, args.splits, args.padding, args.method,
                    args.num_workers, args.resize_mode, args.img_size)
    print(f"\nExtraction and resizing complete! Data is ready in: {args.output_dir}")

if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()


# # extract_coco_for_kfold_mp.py

# import os
# import json
# import argparse
# from PIL import Image
# import numpy as np
# from pycocotools import mask as mask_util
# from tqdm import tqdm
# import pandas as pd
# import multiprocessing
# from functools import partial

# # --- Helper functions (unchanged) ---

# def extract_with_bbox(img, bbox, padding_percentage):
#     img_w, img_h = img.size
#     x, y, w, h = bbox
#     pad_x = w * padding_percentage
#     pad_y = h * padding_percentage
#     x1_clamped = max(0, x - pad_x)
#     y1_clamped = max(0, y - pad_y)
#     x2_clamped = min(img_w, x + w + pad_x)
#     y2_clamped = min(img_h, y + h + pad_y)
#     crop_box = (int(x1_clamped), int(y1_clamped), int(x2_clamped), int(y2_clamped))
#     return img.crop(crop_box)

# def extract_with_mask(img, segmentation, bbox, padding_percentage):
#     img_w, img_h = img.size
#     if isinstance(segmentation, list):
#         rles = mask_util.frPyObjects(segmentation, img_h, img_w)
#         rle = mask_util.merge(rles)
#     elif isinstance(segmentation, dict) and 'counts' in segmentation:
#         rle = segmentation
#     else:
#         raise TypeError("Unsupported segmentation type")
#     binary_mask = mask_util.decode(rle)
#     if len(binary_mask.shape) > 2:
#         binary_mask = np.sum(binary_mask, axis=2)
#     binary_mask = (binary_mask > 0).astype(np.uint8)
#     img_rgba = img.convert("RGBA")
#     img_array = np.array(img_rgba)
#     img_array[:, :, 3] = img_array[:, :, 3] * binary_mask
#     masked_img = Image.fromarray(img_array)
#     return extract_with_bbox(masked_img, bbox, padding_percentage)

# # --- NEW: Worker function for multiprocessing ---

# def process_annotation(ann_data, coco_root, output_dir, padding, method, cat_id_to_name, img_id_to_info):
#     """
#     This function is executed by each worker process. It processes a single annotation.
#     It returns a metadata dictionary on success or None on failure.
#     """
#     ann, split = ann_data  # Unpack the annotation and its split
    
#     try:
#         image_id = ann['image_id']
#         cat_id = ann['category_id']
        
#         cat_name = cat_id_to_name.get(cat_id, 'unknown').replace(' ', '_')
        
#         img_info = img_id_to_info[split].get(image_id)
#         if not img_info:
#             return None
        
#         img_dir = os.path.join(coco_root, f'{split}2017')
#         img_path = os.path.join(img_dir, img_info['file_name'])
#         if not os.path.exists(img_path):
#             return None

#         with Image.open(img_path).convert('RGB') as img:
#             if method == 'bbox':
#                 sub_image = extract_with_bbox(img, ann['bbox'], padding)
#             else: # 'mask'
#                 sub_image = extract_with_mask(img, ann['segmentation'], ann['bbox'], padding)

#             images_output_dir = os.path.join(output_dir, 'images')
#             output_class_dir = os.path.join(images_output_dir, cat_name)
#             # This check is not thread-safe but is generally okay here
#             os.makedirs(output_class_dir, exist_ok=True)

#             output_filename = f"{image_id}_{ann['id']}.png"
#             output_path = os.path.join(output_class_dir, output_filename)
#             sub_image.save(output_path)

#             relative_path = os.path.join('images', cat_name, output_filename)
#             return {
#                 'filepath': relative_path,
#                 'class_name': cat_name,
#                 'original_image_id': image_id
#             }
#     except Exception as e:
#         # Log the error and return None to indicate failure for this annotation
#         print(f"Error processing annotation {ann.get('id', 'N/A')}: {e}")
#         return None

# # --- MODIFIED: Main processing function to manage the pool ---

# def process_dataset(coco_root, output_dir, splits, padding, method, num_workers):
#     """
#     Processes all specified splits using a pool of worker processes.
#     """
#     all_annotations_with_split = []
#     cat_id_to_name = {}
#     img_id_to_info = {}

#     # First, load all necessary metadata into memory
#     for split in splits:
#         ann_file = os.path.join(coco_root, 'annotations', f'instances_{split}2017.json')
#         if not os.path.exists(ann_file):
#             print(f"Warning: Annotation file not found. Skipping split '{split}'.")
#             continue
        
#         print(f"Loading annotations for split: {split}")
#         with open(ann_file, 'r') as f:
#             data = json.load(f)
        
#         # Combine category mappings (handling potential duplicates)
#         for cat in data['categories']:
#             if cat['id'] not in cat_id_to_name:
#                 cat_id_to_name[cat['id']] = cat['name']
        
#         # Store image info per split
#         img_id_to_info[split] = {img['id']: img for img in data['images']}
        
#         # Add annotations to the master list, tagging them with their split
#         for ann in data['annotations']:
#             all_annotations_with_split.append((ann, split))

#     print(f"\nFound a total of {len(all_annotations_with_split)} annotations to process.")
    
#     # Create the main output directory for images
#     os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)

#     # Use functools.partial to pre-fill arguments for the worker function
#     worker_func = partial(process_annotation,
#                           coco_root=coco_root,
#                           output_dir=output_dir,
#                           padding=padding,
#                           method=method,
#                           cat_id_to_name=cat_id_to_name,
#                           img_id_to_info=img_id_to_info)

#     all_metadata = []
    
#     # Create and run the multiprocessing pool
#     print(f"Starting extraction with {num_workers} worker processes...")
#     with multiprocessing.Pool(processes=num_workers) as pool:
#         # Use imap_unordered for efficiency and tqdm for a progress bar
#         # It processes the iterable and returns results as they are completed
#         results_iterator = pool.imap_unordered(worker_func, all_annotations_with_split)
        
#         for result in tqdm(results_iterator, total=len(all_annotations_with_split)):
#             if result is not None:
#                 all_metadata.append(result)

#     # Save all collected metadata to a single CSV file
#     print("\nSaving metadata file...")
#     df = pd.DataFrame(all_metadata)
#     csv_path = os.path.join(output_dir, 'metadata.csv')
#     df.to_csv(csv_path, index=False)
#     print(f"Metadata saved to {csv_path}")

# def main():
#     parser = argparse.ArgumentParser(description="Extract sub-images from COCO for K-Fold training using multiprocessing.")
#     parser.add_argument('--coco-root', type=str, required=True, help="Path to the root COCO dataset directory.")
#     parser.add_argument('--output-dir', type=str, required=True, help="Path to the directory where sub-images and metadata.csv will be saved.")
#     parser.add_argument('--splits', nargs='+', default=['train', 'val', 'test'], help="Which splits to process (e.g., train val test).")
#     parser.add_argument('--padding', type=float, default=0.1, help="Percentage of padding to add to bounding boxes (e.g., 0.1 for 10%).")
#     parser.add_argument('--method', type=str, default='bbox', choices=['bbox', 'mask'], help="Extraction method.")
#     # --- NEW: Argument for number of workers ---
#     parser.add_argument('--num-workers', type=int, default=os.cpu_count(), help="Number of worker processes to use. Defaults to the number of CPU cores.")
#     args = parser.parse_args()

#     process_dataset(args.coco_root, args.output_dir, args.splits, args.padding, args.method, args.num_workers)
#     print(f"\nExtraction complete! Data is ready in: {args.output_dir}")

# if __name__ == '__main__':
#     # This is crucial for multiprocessing to work correctly on some platforms (like Windows)
#     multiprocessing.freeze_support()
#     main()
