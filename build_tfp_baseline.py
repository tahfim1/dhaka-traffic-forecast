import os
import zipfile
import xml.etree.ElementTree as ET
import random
import shutil

def convert_voc_to_yolo(xml_root, class_mapping):
    """Mathematically converts Pascal VOC (xmin, ymin, xmax, ymax) to YOLO (x_center, y_center, width, height)"""
    yolo_annotations = []
    
    # Get image dimensions
    size = xml_root.find('size')
    img_width = int(size.find('width').text)
    img_height = int(size.find('height').text)
    
    for obj in xml_root.findall('object'):
        name = obj.find('name').text.strip()
        if name not in class_mapping:
            continue # Skip if somehow it's not in our list
            
        class_id = class_mapping[name]
        
        # Get Pascal VOC coordinates
        bndbox = obj.find('bndbox')
        xmin = float(bndbox.find('xmin').text)
        xmax = float(bndbox.find('xmax').text)
        ymin = float(bndbox.find('ymin').text)
        ymax = float(bndbox.find('ymax').text)
        
        # Math: Convert to YOLO format (normalized 0 to 1)
        x_center = ((xmin + xmax) / 2) / img_width
        y_center = ((ymin + ymax) / 2) / img_height
        box_width = (xmax - xmin) / img_width
        box_height = (ymax - ymin) / img_height
        
        yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {box_width:.6f} {box_height:.6f}")
        
    return yolo_annotations

def build_yolo_dataset():
    # 1. Configuration
    source_dir = r"E:\Thesis Final\Bangladeshi Traffic Flow Dataset\Annotated Images"
    dest_dir = r"E:\Thesis Final\TFP-BD_YOLO"
    
    # The exact list you just extracted
    class_mapping = {
        'Bike': 0, 'Bus': 1, 'Car': 2, 'Cng': 3, 'Cycle': 4, 
        'Mini-Truck': 5, 'People': 6, 'Rickshaw': 7, 'Truck': 8
    }
    
    # 2. Build the YOLO folder structure
    print(f"Creating YOLO directory structure at {dest_dir}...")
    folders = ['images/train', 'images/val', 'labels/train', 'labels/val']
    for folder in folders:
        os.makedirs(os.path.join(dest_dir, folder), exist_ok=True)
        
    # 3. Find all ZIP files
    zip_paths = []
    for root, dirs, files in os.walk(source_dir):
        for file in files:
            if file.endswith('.zip'):
                zip_paths.append(os.path.join(root, file))
                
    print(f"Found {len(zip_paths)} ZIP files. Beginning extraction and conversion...")
    
    # 4. Extract and Convert
    dataset_inventory = [] # To keep track of all valid image/label pairs
    
    for zip_path in zip_paths:
        with zipfile.ZipFile(zip_path, 'r') as z:
            file_list = z.namelist()
            
            # Find all images
            jpg_files = [f for f in file_list if f.endswith('.jpg')]
            
            for jpg in jpg_files:
                xml_match = jpg.replace('.jpg', '.xml')
                
                # Only process if both the image and the XML exist
                if xml_match in file_list:
                    # Parse the XML to YOLO format
                    with z.open(xml_match) as xml_file:
                        tree = ET.parse(xml_file)
                        xml_root = tree.getroot()
                        yolo_lines = convert_voc_to_yolo(xml_root, class_mapping)
                    
                    # If we successfully found vehicles in the image
                    if yolo_lines:
                        dataset_inventory.append({
                            'zip_path': zip_path,
                            'jpg_internal': jpg,
                            'yolo_lines': yolo_lines
                        })

    print(f"Successfully processed {len(dataset_inventory)} image/label pairs.")
    print("Shuffling data for an 80/20 train/val split...")
    
    # 5. Split and Save to Disk
    random.shuffle(dataset_inventory)
    split_index = int(len(dataset_inventory) * 0.8)
    
    train_data = dataset_inventory[:split_index]
    val_data = dataset_inventory[split_index:]
    
    def write_data(data_subset, split_name):
        print(f"Writing {len(data_subset)} files to {split_name} folder...")
        for item in data_subset:
            # We need a clean filename without the internal zip folder paths
            clean_filename = os.path.basename(item['jpg_internal'])
            base_name = clean_filename.replace('.jpg', '')
            
            # Extract Image
            with zipfile.ZipFile(item['zip_path'], 'r') as z:
                with z.open(item['jpg_internal']) as source, \
                     open(os.path.join(dest_dir, f"images/{split_name}/{clean_filename}"), "wb") as target:
                    shutil.copyfileobj(source, target)
            
            # Write YOLO Label
            with open(os.path.join(dest_dir, f"labels/{split_name}/{base_name}.txt"), "w") as label_file:
                label_file.write('\n'.join(item['yolo_lines']))

    write_data(train_data, 'train')
    write_data(val_data, 'val')
    
    # 6. Generate the critical data.yaml file
    yaml_content = f"""path: {dest_dir}
train: images/train
val: images/val

names:
  0: Bike
  1: Bus
  2: Car
  3: Cng
  4: Cycle
  5: Mini-Truck
  6: People
  7: Rickshaw
  8: Truck
"""
    with open(os.path.join(dest_dir, 'data.yaml'), 'w') as f:
        f.write(yaml_content)

    print("\n--- DATASET BUILD COMPLETE ---")
    print(f"Your flat YOLO dataset is ready at: {dest_dir}")

if __name__ == '__main__':
    build_yolo_dataset()