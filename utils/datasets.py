import torch
import torchvision
import numpy as np 
import random
import torchvision.transforms.functional as TF
from torchvision import transforms, utils
from torch.utils.data import DataLoader, Dataset
import os
from PIL import Image
import random

import time

import matplotlib.pyplot as plt


def transform_imgMask(image, mask, image_size_output, training):
    
    # Transform to tensor  --> automatically transform data into [0, 1] tensors
    image = TF.to_tensor(image)
    mask = TF.to_tensor(mask)

    # Get image shape
    h_size = image.shape[0]
    w_size = image.shape[1]
    
    if training == True:
        # RandomRotation
        angle = transforms.RandomRotation.get_params([-30.0, 30.0])
        image = TF.rotate(image, angle)
        mask = TF.rotate(mask, angle)

        # Color jitter
        ##############
        _, b, c, s, h = transforms.ColorJitter.get_params(brightness=[0.8, 1.2], contrast=[0.8, 1.2], saturation=[0.8, 1.2], hue=None)
        #brightness
        image = TF.adjust_brightness(image, b)
        # contrast
        image = TF.adjust_contrast(image, c)
        #saturation
        image = TF.adjust_saturation(image, s)

        # Blur
        blur_sigma = transforms.GaussianBlur.get_params(sigma_min= 0.01, sigma_max= 0.2)
        image = TF.gaussian_blur(image, kernel_size= 5, sigma=[blur_sigma])

        # Random horizontal flipping
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        # Random horizontal flipping
        if random.random() > 0.5:
            image = TF.vflip(image)
            mask = TF.vflip(mask)

    # Normalize
    # image = TF.normalize(image, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])   # imagenet statistics
    image = TF.normalize(image, mean=[0.29866842, 0.30135223, 0.30561872], std=[0.23925215, 0.23859318, 0.2385942])  #cityspaces statistics

    return image, mask


class transform_imgMask_class():
    def __init__(self, img_size=512, training=True):
        self.img_size = img_size
        self.training=training

    def __call__(self, img, mask):
        return transform_imgMask(img, mask, self.img_size, self.training)

class is18_melanonoma(Dataset):
    def __init__(self, data_path, img_folder, gt_folder, img_extension=".jpg", gt_extension=["_segmentation.png"], transforms=None, image_size=512, center_crop=False, AL=None, AL_warmup=0, loading_data=0, visualization_mode=False):
        self.data_path = data_path
        self.img_folder = img_folder
        self.gt_folder = gt_folder
        self.transforms = transforms
        self.image_size = image_size
        self.center_crop = center_crop
        self.img_extension = img_extension
        self.gt_extension = gt_extension
        self.loading_data = loading_data
        self.visualization_mode = visualization_mode

        # list all files at class loading 
        self.list_files()

        self.loaded_images = {}
        self.loaded_masks = {}
        
        self.unlabeled_mask = np.zeros(len(self.list_all_images))  # Create a table of unlabeled items

    def __len__(self):
        return len(self.list_all_images)

    def load_data(self):
        # load all data in memory: workaround to deal with multi-workers that copy dataset 

        print("Start data loading")
        starting_time = time.time()
        for image_name in self.list_all_images:

            image_name = image_name.split(".")[0]
            
            if image_name not in self.loaded_images.keys():
                image = Image.open(self.data_path + self.img_folder + "/" + image_name + self.img_extension) 
                # mask = Image.open(self.data_path + self.gt_folder  + "/" + image_name + self.gt_extension)
                
                # resize to reduce memory footprint
                image = self.reduce_image_smallest_size(image, self.image_size, self.center_crop)  
                # mask = self.reduce_image_smallest_size(mask, self.image_size)  

                mask_gt = []
                for gt in self.gt_extension:
                    mask = Image.open(self.data_path + self.gt_folder  + "/" + image_name + gt)
                    mask = self.reduce_image_smallest_size(mask, self.image_size, self.center_crop) 
                    mask_gt.append(mask)

                # concate mask
                mask = np.stack(mask_gt, axis = 2)

                self.loaded_images[image_name] = image
                self.loaded_masks[image_name] = mask 

                if self.visualization_mode == True: 
                    print("Image name:", image_name)
                    print("Image")
                    plt.imshow(image)
                    plt.show()
                    print("Mask")
                    plt.imshow(mask)
                    plt.show()
                    print("###############")
        print("Data loading finised in:", time.time()-starting_time)     

    def list_files(self):
        # create lists of all images for training and validation
        self.list_all_images = [f for f in os.listdir(self.data_path + self.img_folder) if f.endswith(self.img_extension)]
        if self.loading_data > 1:
            self.list_all_images = self.list_all_images[0:self.loading_data]  # Reduce loading time to run quick experiments

    def reduce_image_largest_size(self, img, size):
        # Get size
        width, height = img.size
        if (width > height):
            ratio = width / size
            new_size = (size,int(height/ratio))
        else:
            ratio = height / size
            new_size = (int(width/ratio), size)
        return img.resize(new_size,resample=Image.LANCZOS)

    def reduce_image_smallest_size(self, img, size, center_crop):
        # resize the smallest side of the image to the defined size(and the other side accordly)
        # Get size
        width, height = img.size
        if (width > height):
            ratio = height / size
            new_size = (int(width/ratio), size)
        else:
            ratio = width / size
            new_size = (size, int(height/ratio))

        img = img.resize(new_size,resample=Image.LANCZOS)

        if center_crop == True:
            width, height = img.size  #reload the size due to the resize
            x = width/2 - size/2
            y = height/2 - size/2
            img = img.crop((int(x), int(y), int(x + size), int(y + size)))
                
        return img
    
    # Acces to images
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image_name = self.list_all_images[idx].split(".")[0]
        
        if image_name not in self.loaded_images.keys():
            image = Image.open(self.data_path + self.img_folder + "/" + image_name + self.img_extension) 
            # mask = Image.open(self.data_path + self.gt_folder  + "/" + image_name + self.gt_extension)
            
            # resize to reduce memory footprint
            image = self.reduce_image_smallest_size(image, self.image_size, center_crop=self.center_crop)
            # mask = self.reduce_image_smallest_size(mask, self.image_size)  

            mask_gt = []
            for gt in self.gt_extension:
                mask = Image.open(self.data_path + self.gt_folder  + "/" + image_name + gt)
                mask = self.reduce_image_smallest_size(mask, self.image_size, center_crop=self.center_crop)
                mask_gt.append(mask)

            # concate mask
            mask = np.stack(mask_gt, axis = 2)

            self.loaded_images[image_name] = image
            self.loaded_masks[image_name] = mask
        
        else:
            image = self.loaded_images[image_name]
            mask = self.loaded_masks[image_name]

        # Enventually transform the raw image
        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return {'idx': idx, 'img_name': image_name, 'raw_img': image, 'mask': mask}


class uwaterloo_skin_cancer(Dataset):
    def __init__(self, data_path, img_extension=".jpg", gt_extension=["_contour.png"], transforms=None, image_size=512, center_crop=False, loading_data=0, visualization_mode=False):
        self.data_path = data_path
        self.transforms = transforms
        self.image_size = image_size
        self.center_crop = center_crop
        self.img_extension = img_extension
        self.gt_extension = gt_extension
        self.loading_data = loading_data
        self.visualization_mode = visualization_mode

        # index all files recursively in data_path
        self.image_paths = {}
        self.mask_paths = {}

        # list all files at class loading 
        self.list_files()

        self.loaded_images = {}
        self.loaded_masks = {}
        
        self.unlabeled_mask = np.zeros(len(self.list_all_images))  # Create a table of unlabeled items

    def __len__(self):
        return len(self.list_all_images)

    def load_data(self):
        # load all data in memory: workaround to deal with multi-workers that copy dataset 

        print("Start data loading")
        starting_time = time.time()
        for image_name in self.list_all_images:
            image_key = image_name.split(".")[0]
            
            if image_key not in self.loaded_images.keys():
                image = Image.open(self.image_paths[image_key]) 
                
                # resize to reduce memory footprint
                image = self.reduce_image_smallest_size(image, self.image_size, self.center_crop)  

                mask_gt = []
                for gt in self.gt_extension:
                    mask = Image.open(self.mask_paths[image_key][gt])
                    mask = self.reduce_image_smallest_size(mask, self.image_size, self.center_crop) 
                    mask_gt.append(mask)

                # concate mask
                mask = np.stack(mask_gt, axis=2)

                self.loaded_images[image_key] = image
                self.loaded_masks[image_key] = mask 

                if self.visualization_mode == True: 
                    print("Image name:", image_key)
                    print("Image")
                    plt.imshow(image)
                    plt.show()
                    print("Mask")
                    plt.imshow(mask)
                    plt.show()
                    print("###############")
        print("Data loading finised in:", time.time()-starting_time)     

    def list_files(self):
        # create lists of all images recursively from data_path
        all_files = []
        for root, _, files in os.walk(self.data_path):
            for f in files:
                all_files.append(os.path.join(root, f))

        # index images: D28_2_orig.jpg -> key = D28_2
        for file_path in all_files:
            file_name = os.path.basename(file_path)
            if file_name.endswith(self.img_extension):
                name_without_ext = file_name[:-len(self.img_extension)]
                if name_without_ext.endswith("_orig"):
                    image_key = name_without_ext[:-len("_orig")]
                    self.image_paths[image_key] = file_path

        # index masks: D28_2_contour.png -> key = D28_2
        for file_path in all_files:
            file_name = os.path.basename(file_path)
            for gt in self.gt_extension:
                if file_name.endswith(gt):
                    image_key = file_name[:-len(gt)]
                    if image_key not in self.mask_paths:
                        self.mask_paths[image_key] = {}
                    self.mask_paths[image_key][gt] = file_path

        # keep only images for which all requested masks exist
        valid_image_keys = []
        for image_key in self.image_paths.keys():
            if image_key in self.mask_paths and all(gt in self.mask_paths[image_key] for gt in self.gt_extension):
                valid_image_keys.append(image_key + self.img_extension)

        self.list_all_images = valid_image_keys

        if self.loading_data > 1:
            self.list_all_images = self.list_all_images[0:self.loading_data]  # Reduce loading time to run quick experiments

    def reduce_image_largest_size(self, img, size):
        # Get size
        width, height = img.size
        if (width > height):
            ratio = width / size
            new_size = (size,int(height/ratio))
        else:
            ratio = height / size
            new_size = (int(width/ratio), size)
        return img.resize(new_size,resample=Image.LANCZOS)

    def reduce_image_smallest_size(self, img, size, center_crop):
        # resize the smallest side of the image to the defined size(and the other side accordly)
        # Get size
        width, height = img.size
        if (width > height):
            ratio = height / size
            new_size = (int(width/ratio), size)
        else:
            ratio = width / size
            new_size = (size, int(height/ratio))

        img = img.resize(new_size,resample=Image.LANCZOS)

        if center_crop == True:
            width, height = img.size  #reload the size due to the resize
            x = width/2 - size/2
            y = height/2 - size/2
            img = img.crop((int(x), int(y), int(x + size), int(y + size)))
                
        return img
    
    # Acces to images
    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image_name = self.list_all_images[idx]
        image_key = image_name.split(".")[0]
        
        if image_key not in self.loaded_images.keys():
            image = Image.open(self.image_paths[image_key]) 
            
            # resize to reduce memory footprint
            image = self.reduce_image_smallest_size(image, self.image_size, center_crop=self.center_crop)

            mask_gt = []
            for gt in self.gt_extension:
                mask = Image.open(self.mask_paths[image_key][gt])
                mask = self.reduce_image_smallest_size(mask, self.image_size, center_crop=self.center_crop)
                mask_gt.append(mask)

            # concate mask
            mask = np.stack(mask_gt, axis=2)

            self.loaded_images[image_key] = image
            self.loaded_masks[image_key] = mask
        
        else:
            image = self.loaded_images[image_key]
            mask = self.loaded_masks[image_key]

        # Enventually transform the raw image
        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return {'idx': idx, 'img_name': image_key, 'raw_img': image, 'mask': mask}


class slimia_spheroid_restricted(Dataset):
    def __init__(
        self,
        data_path,
        microscope_folder="Axiovert200M",
        setup_folder="Axiovert200M_Kunz-Schughart",
        seeding_density="3000cells",
        img_extension=".ome.tiff",
        gt_extension=".tiff",
        transforms=None,
        image_size=512,
        center_crop=False,
        loading_data=0,
        visualization_mode=False
    ):
        self.data_path = data_path
        self.microscope_folder = microscope_folder
        self.setup_folder = setup_folder
        self.seeding_density = seeding_density
        self.img_extension = img_extension
        self.gt_extension = gt_extension
        self.transforms = transforms
        self.image_size = image_size
        self.center_crop = center_crop
        self.loading_data = loading_data
        self.visualization_mode = visualization_mode

        self.image_paths = {}
        self.mask_paths = {}

        self.list_files()

        self.loaded_images = {}
        self.loaded_masks = {}

        self.unlabeled_mask = np.zeros(len(self.list_all_images))

    def __len__(self):
        return len(self.list_all_images)

    def list_files(self):
        base_path = os.path.join(
            self.data_path,
            self.microscope_folder,
            self.setup_folder
        )

        image_root = os.path.join(base_path, "Images")
        mask_root = os.path.join(base_path, "Manual segmentations")

        # index images recursively
        for root, _, files in os.walk(image_root):
            for f in files:
                if f.endswith(self.img_extension) and self.seeding_density in f:
                    image_key = f[:-len(self.img_extension)]
                    self.image_paths[image_key] = os.path.join(root, f)

        # index masks recursively
        for root, _, files in os.walk(mask_root):
            for f in files:
                if f.endswith(self.gt_extension) and self.seeding_density in f:
                    mask_key = f[:-len(self.gt_extension)]
                    self.mask_paths[mask_key] = os.path.join(root, f)

        # keep only image/mask pairs
        valid_image_keys = []
        for image_key in self.image_paths.keys():
            if image_key in self.mask_paths:
                valid_image_keys.append(image_key)

        self.list_all_images = valid_image_keys

        if self.loading_data > 1:
            self.list_all_images = self.list_all_images[0:self.loading_data]

        print("Number of SLiMIA image/mask pairs:", len(self.list_all_images))

    def reduce_image_smallest_size(self, img, size, center_crop):
        width, height = img.size

        if width > height:
            ratio = height / size
            new_size = (int(width / ratio), size)
        else:
            ratio = width / size
            new_size = (size, int(height / ratio))

        img = img.resize(new_size, resample=Image.LANCZOS)

        if center_crop == True:
            width, height = img.size
            x = width / 2 - size / 2
            y = height / 2 - size / 2
            img = img.crop((int(x), int(y), int(x + size), int(y + size)))

        return img

    def parse_metadata(self, image_key):
        parts = image_key.split("_")

        metadata = {
            "cell_line": parts[0] if len(parts) > 0 else "",
            "culture_medium": parts[1] if len(parts) > 1 else "",
            "formation_method": parts[2] if len(parts) > 2 else "",
            "seeding_density": parts[3] if len(parts) > 3 else "",
            "timepoint": parts[4] if len(parts) > 4 else "",
            "biological_replicate": parts[5] if len(parts) > 5 else "",
            "technical_replicate": parts[6] if len(parts) > 6 else "",
            "magnification": parts[7] if len(parts) > 7 else "",
        }

        metadata["condition_id"] = "_".join([
            metadata["cell_line"],
            metadata["culture_medium"],
            metadata["formation_method"],
            metadata["seeding_density"],
            metadata["timepoint"],
            metadata["biological_replicate"]
        ])

        return metadata

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image_key = self.list_all_images[idx]

        if image_key not in self.loaded_images.keys():
            image = Image.open(self.image_paths[image_key]).convert("RGB")
            mask = Image.open(self.mask_paths[image_key]).convert("L")

            image = self.reduce_image_smallest_size(
                image,
                self.image_size,
                center_crop=self.center_crop
            )

            mask = self.reduce_image_smallest_size(
                mask,
                self.image_size,
                center_crop=self.center_crop
            )

            mask = np.expand_dims(np.array(mask), axis=2)

            self.loaded_images[image_key] = image
            self.loaded_masks[image_key] = mask

            if self.visualization_mode == True:
                print("Image name:", image_key)
                print("Image path:", self.image_paths[image_key])
                print("Mask path:", self.mask_paths[image_key])
                plt.imshow(image)
                plt.show()
                plt.imshow(mask[:, :, 0])
                plt.show()

        else:
            image = self.loaded_images[image_key]
            mask = self.loaded_masks[image_key]

        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        metadata = self.parse_metadata(image_key)

        return {
            'idx': idx,
            'img_name': image_key,
            'raw_img': image,
            'mask': mask,
            'image_path': self.image_paths[image_key],
            'mask_path': self.mask_paths[image_key],
            'metadata': metadata
        }

class slimia_spheroid_full(Dataset):
    def __init__(
        self,
        data_path,
        img_extension=".ome.tiff",
        gt_extension=".tiff",
        transforms=None,
        image_size=512,
        center_crop=False,
        loading_data=0,
        visualization_mode=False
    ):
        self.data_path = data_path
        self.img_extension = img_extension
        self.gt_extension = gt_extension
        self.transforms = transforms
        self.image_size = image_size
        self.center_crop = center_crop
        self.loading_data = loading_data
        self.visualization_mode = visualization_mode

        self.image_paths = {}
        self.mask_paths = {}
        self.metadata = {}

        self.list_files()

        self.loaded_images = {}
        self.loaded_masks = {}

        self.unlabeled_mask = np.zeros(len(self.list_all_images))

    def __len__(self):
        return len(self.list_all_images)

    def list_files(self):
        # Index all image files recursively
        for root, _, files in os.walk(self.data_path):
            for f in files:
                file_path = os.path.join(root, f)

                # Raw images are located inside an "Images" folder
                if "Images" in file_path and f.endswith(self.img_extension):
                    image_key = f[:-len(self.img_extension)]
                    self.image_paths[image_key] = file_path
                    self.metadata[image_key] = self.parse_metadata_from_path(file_path, image_key)

                # Masks are located inside a "Manual segmentations" folder
                elif "Manual segmentations" in file_path and f.endswith(self.gt_extension):
                    mask_key = f[:-len(self.gt_extension)]
                    self.mask_paths[mask_key] = file_path

        valid_image_keys = []
        for image_key in self.image_paths.keys():
            if image_key in self.mask_paths:
                valid_image_keys.append(image_key)

        self.list_all_images = valid_image_keys

        if self.loading_data > 1:
            self.list_all_images = self.list_all_images[0:self.loading_data]

        print("Number of SLiMIA image/mask pairs:", len(self.list_all_images))

    def parse_metadata_from_path(self, image_path, image_key):
        parts = image_key.split("_")

        metadata = {
            "cell_line": parts[0] if len(parts) > 0 else "",
            "culture_medium": parts[1] if len(parts) > 1 else "",
            "formation_method": parts[2] if len(parts) > 2 else "",
            "seeding_density": parts[3] if len(parts) > 3 else "",
            "timepoint": parts[4] if len(parts) > 4 else "",
            "biological_replicate": parts[5] if len(parts) > 5 else "",
            "technical_replicate": parts[6] if len(parts) > 6 else "",
            "magnification": parts[7] if len(parts) > 7 else "",
        }

        # Extract microscope/setup from path
        # Expected example:
        # Axiovert200M/Axiovert200M_Kunz-Schughart/Images/BT474/file.ome.tiff
        rel_path = os.path.relpath(image_path, self.data_path)
        path_parts = rel_path.split(os.sep)

        metadata["microscope"] = path_parts[0] if len(path_parts) > 0 else ""
        metadata["setup"] = path_parts[1] if len(path_parts) > 1 else ""

        # Biological condition: excludes technical replicate
        metadata["condition_id"] = "_".join([
            metadata["microscope"],
            metadata["setup"],
            metadata["cell_line"],
            metadata["culture_medium"],
            metadata["formation_method"],
            metadata["seeding_density"],
            metadata["timepoint"],
            metadata["biological_replicate"]
        ])

        return metadata

    def reduce_image_smallest_size(self, img, size, center_crop):
        width, height = img.size

        if width > height:
            ratio = height / size
            new_size = (int(width / ratio), size)
        else:
            ratio = width / size
            new_size = (size, int(height / ratio))

        img = img.resize(new_size, resample=Image.LANCZOS)

        if center_crop == True:
            width, height = img.size
            x = width / 2 - size / 2
            y = height / 2 - size / 2
            img = img.crop((int(x), int(y), int(x + size), int(y + size)))

        return img

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        image_key = self.list_all_images[idx]

        if image_key not in self.loaded_images.keys():
            image = Image.open(self.image_paths[image_key]).convert("RGB")
            mask = Image.open(self.mask_paths[image_key]).convert("L")

            image = self.reduce_image_smallest_size(
                image,
                self.image_size,
                center_crop=self.center_crop
            )

            mask = self.reduce_image_smallest_size(
                mask,
                self.image_size,
                center_crop=self.center_crop
            )

            mask = np.expand_dims(np.array(mask), axis=2)

            self.loaded_images[image_key] = image
            self.loaded_masks[image_key] = mask

            if self.visualization_mode == True:
                print("Image name:", image_key)
                print("Image path:", self.image_paths[image_key])
                print("Mask path:", self.mask_paths[image_key])
                print("Metadata:", self.metadata[image_key])

                plt.imshow(image)
                plt.show()

                plt.imshow(mask[:, :, 0])
                plt.show()

        else:
            image = self.loaded_images[image_key]
            mask = self.loaded_masks[image_key]

        if self.transforms is not None:
            image, mask = self.transforms(image, mask)

        return {
            'idx': idx,
            'img_name': image_key,
            'raw_img': image,
            'mask': mask,
            'image_path': self.image_paths[image_key],
            'mask_path': self.mask_paths[image_key],
            'metadata': self.metadata[image_key]
        }
