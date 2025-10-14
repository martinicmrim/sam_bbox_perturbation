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
        self.AL = AL
        self.AL_warmup = AL_warmup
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
