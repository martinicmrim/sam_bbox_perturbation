# python SAM_experiments.py | tee "outputs/SAM_fullAnnotation_largestArea.txt"
# pip install git+https://github.com/facebookresearch/segment-anything.git

# Docs : medSAM - https://github.com/bowang-lab/MedSAM
# Docs - Click prompting method: https://github.com/facebookresearch/segment-anything/blob/main/notebooks/predictor_example.ipynb

from utils.datasets import *
from utils.metrics import *
import cv2
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry, SamPredictor
from scipy import stats
import datetime
import torch
from torchvision.ops import masks_to_boxes
from torchvision import transforms
import random
random.seed(2408)

print(datetime.datetime.now())

# Parameters melanoma
image_size_output = 512
img_center_crop = False
batch_size = 32
nb_epoch = 10
patience = 10
nb_repetitions = 1
nb_queries = 20
query_size = batch_size
evaluated_method_query = "None"
mode_query = "std"
partial_annotation = True
certainty_threshold = 0.125
binarization_threshold = 0.5
nb_load_data = 0  ## If 0 --> Load all the data
AL_warmup = 128
feature_extracting = False
validation_dataset = True  ## Validation dataset is currently incompatible with query sampling  --> The validation_dataset paramater is used to val for training without AL & overwrite in AL on train_model
retrain_at_each_query = False
model_architecture = "unet"
save_model = False

list_name_masks = ["_segmentation.png"]
path_melanoma_dataset = '/home/jovyan/data2/isic_melanoma_2018/'
visualization_mode = False
verbose_model = True
results_visualization = False
transform_test = transform_imgMask_class(training=False)
mask_selection = "union"  # possibilites: "biggest", "union", "several_masks"
type_of_SAM_segmentation = "bounding_box"  # possibilites: "full", "point_based", "naive_0", "naive_1", "bounding_box", "statistics"
if type_of_SAM_segmentation == "bounding_box":
    bounding_box_experiment = "random_translation"  # possibilities: "None", "random_translation", "random_resize_decrease", "random_resize_increase", "mean_bbox", "agnostic"
    percent_random_transformation = 0.20
    if bounding_box_experiment != "None":
        print("bounding_box_experiment:", bounding_box_experiment)
        print("percent_random_transformation:", percent_random_transformation)


print("Type of SAM segmentation:", type_of_SAM_segmentation)
if type_of_SAM_segmentation == "full":
    print("Type of mask selection:", mask_selection)

test_dataset = is18_melanonoma(path_melanoma_dataset, 'ISIC2018_Task1-2_Test_Input', 'ISIC2018_Task1_Test_GroundTruth', gt_extension=list_name_masks, transforms=None, image_size=image_size_output, center_crop=img_center_crop)
# img_test = test_dataset.__getitem__(0)
# img_test_path = path_melanoma_dataset + 'ISIC2018_Task1-2_Test_Input/' + 'ISIC_0017451.jpg'
# img_test = cv2.imread(img_test_path)
# img_test = cv2.cvtColor(img_test, cv2.COLOR_BGR2RGB)
# print("img_test", img_test)


def compute_mask_for_evaluation(anns, mask_selection, number_of_masks_considered=1):
    if len(anns) == 0:
        return np.ones((512, 512, number_of_masks_considered))
        
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)

    if mask_selection == "union": 
        output_mask = np.full((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1]), False)  # create an array of false value to store the union of segmentation masks
        for i in range(len(anns)):
            output_mask = np.logical_or(output_mask, sorted_anns[i]['segmentation'])
        return output_mask

    elif mask_selection == "biggest":
        return sorted_anns[0]["segmentation"] * 255

    elif mask_selection == "several_masks":

        output_mask = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], number_of_masks_considered))
        for i in range(number_of_masks_considered):
            m = ann['segmentation']
            output_mask[m] = [255]  #convert to int value
        return output_mask
    else:
        raise Exception("Mask selection method not implemented!")


# Load SAM model 

# Default SAM model (default or vit_h: ViT-H SAM model)
#######################################################
# path_weights = "/home/jovyan/data2/weights/SAM/sam_vit_h_4b8939.pth"
# sam = sam_model_registry["default"](checkpoint=path_weights)

# path_weights = "/home/jovyan/data2/weights/SAM/sam_vit_b_01ec64.pth"
# sam = sam_model_registry["vit_b"](checkpoint=path_weights)

# MedSAM
path_weights = "/home/jovyan/data2/weights/SAM/medsam_vit_b.pth"
sam = sam_model_registry["vit_b"](checkpoint=path_weights)


print("Used model", path_weights)


sam.to(device='cuda')

# Create model predictor according the expected output
if type_of_SAM_segmentation == "full":
    mask_generator = SamAutomaticMaskGenerator(sam)

elif type_of_SAM_segmentation == "point_based" or type_of_SAM_segmentation == "bounding_box":
    # embed the image 
    sam_predictor = SamPredictor(sam)


# mask_generator = SamAutomaticMaskGenerator(sam)
# masks = mask_generator.generate(img_test)
# print("masks", masks)

dice_over_all_examples = np.zeros(len(test_dataset))  #create a numpy empty list to fill with results

if type_of_SAM_segmentation == "statistics":
    mean_x1 = []
    mean_x2 = []
    mean_y1 = []
    mean_y2 = []

# for next_item in test_dataset:
for i, next_item in enumerate(test_dataset, 0):
    # if i>= 5: break

    print("-------- Next Image --------")
    print("Image name:", next_item['img_name'])

    image = np.array(next_item["raw_img"])


    if type_of_SAM_segmentation == "full":
        masks = mask_generator.generate(image)
        sam_prediction = np.expand_dims(compute_mask_for_evaluation(masks, mask_selection), axis=2)  # np expnad --> temporary workaround for problem of dimension

    elif type_of_SAM_segmentation == "statistics":

        # bounding box around mask
        ##############################
        input_box = masks_to_boxes(transforms.functional.to_tensor(next_item["mask"]))[0,:].numpy()
        
        # translation: calculate height and width + applied 10% of random (+ and -) --> applied the same translation to 
        # (x1 = xmin, y1=ymin, x2=xmax, y2=ymax)
        x1 = input_box[0] 
        y1 = input_box[1]
        x2 = input_box[2]
        y2 = input_box[3]

        mean_x1.append(x1)
        mean_x2.append(x2)
        mean_y1.append(y1)
        mean_y2.append(y2)

        break



    elif type_of_SAM_segmentation == "point_based" or type_of_SAM_segmentation == "bounding_box":
        # embed the image 
        sam_predictor.set_image(image)

        if type_of_SAM_segmentation == "point_based":
            # Generate the point that simulate the click on the image (click prompting)
            input_point = np.array([[image.shape[0] // 2, image.shape[1] // 2]])  # Width x Height
            input_label = np.array([1])  # labels 1 (foreground point) or 0 (background point)

            # Get model prediction
            masks, scores, logits = sam_predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False,
            )
        
        elif type_of_SAM_segmentation == "bounding_box":
            # Generate the box (bounding box prompt)
            # input_box = np.array([0, 0, image.shape[0], image.shape[1]])  # take all image
            
            if bounding_box_experiment == "mean_bbox":
                x1 = 168
                y1 = 24
                x2 = 487
                y2 = 333

                bbox_width = x2 - x1 
                bbox_height = y2 - y1       
            
            else:
            
                # Generate bounding box from annotation mask 
                # source: https://pytorch.org/vision/0.11/auto_examples/plot_repurposing_annotations.html
                
                # bounding box around mask
                ##############################
                input_box = masks_to_boxes(transforms.functional.to_tensor(next_item["mask"]))[0,:].numpy()
                print(next_item["mask"].shape)
                img_height = next_item["mask"].shape[0]
                img_width = next_item["mask"].shape[1]

                # print("input box x,y before modification", input_box)

                # translation: calculate height and width + applied 10% of random (+ and -) --> applied the same translation to 
                # (x1 = xmin, y1=ymin, x2=xmax, y2=ymax)
                x1 = input_box[0] 
                y1 = input_box[1]
                x2 = input_box[2]
                y2 = input_box[3]

                bbox_width = x2 - x1 
                bbox_height = y2 - y1

            if bounding_box_experiment == "agnostic":
                # print("x1 before", x1)
                # print("x2 before", x2)
                # print("y1 before", y1) 
                # print("y2 before", y2)                    

                x1 = round(img_width * 0.25)
                y1 = round(img_height * 0.25)
                x2 = round(img_width * 0.75)
                y2 = round(img_height * 0.75)      
                # print("x1 after", x1) 
                # print("x2 after", x2)  
                # print("y1 after", y1) 
                # print("y2 after", y2)      


            elif bounding_box_experiment == "random_translation":
            # bounding box - random modification
            ####################################
                
                # calculate random shift + resize modification
                random_shift_height = random.randint(-round(percent_random_transformation * bbox_height), round(percent_random_transformation * bbox_height))
                random_shift_width = random.randint(-round(percent_random_transformation * bbox_width), round(percent_random_transformation * bbox_width))

                # print("random_shift_height", random_shift_height)
                # print("random_shift_width", random_shift_width)
                # print("random_resize_height", random_resize_height)
                # print("random_resize_width", random_resize_width)

                # Applied shift modification
                # x1 = max(0, x1 + random_shift_width)
                # x2 = min(x2 + random_shift_width, x2)

                # y1 = max(0, y1 + random_shift_height)
                # y2 = min(y2 + random_shift_height, y2)

                # Applied shift modification
                x1 = max(0, x1 + random_shift_width)
                x2 = min(x2 + random_shift_width, x2)

                y1 = max(0, y1 + random_shift_height)
                y2 = min(y2 + random_shift_height, y2)


            elif bounding_box_experiment == "random_resize_increase":
                random_resize_height = random.randint(0, round(percent_random_transformation * bbox_height))
                random_resize_width = random.randint(0, round(percent_random_transformation * bbox_width))

                # print("random_resize_height", random_resize_height)
                # print("random_resize_widht", random_resize_width)

                # Applied resize modification
                x1 = max(0, x1 - random_resize_width)
                x2 = min(x2 + random_resize_width, img_width)

                y1 = max(0, y1 - random_resize_height)
                y2 = min(y2 + random_resize_height, img_height)


            elif bounding_box_experiment == "random_resize_decrease":
                random_resize_height = random.randint(0, round(percent_random_transformation * bbox_height))
                random_resize_width = random.randint(0, round(percent_random_transformation * bbox_width))

                # print("random_resize_height", random_resize_height)
                # print("random_resize_widht", random_resize_width)

                # Applied resize modification
                x1 = max(0, x1 + random_resize_width)
                x2 = min(x2 - random_resize_width, img_width)

                y1 = max(0, y1 + random_resize_height)
                y2 = min(y2 - random_resize_height, img_height)

            input_box = np.array([x1, y1, x2, y2])

            # print("input box x,y after modification", input_box)

            input_label = np.array([1])

            masks, scores, logits = sam_predictor.predict(
                point_labels=input_label,
                box=input_box,
                multimask_output=False,
            )

        else:
            raise Exception("This type of input is not supported")

        sam_prediction = np.expand_dims(masks[0, :], axis=2)

        # calculate box dimension from SAM
        if np.any(sam_prediction):
            predicted_box = masks_to_boxes(transforms.functional.to_tensor(sam_prediction))[0,:].numpy()

            sam_box_width = predicted_box[2] - predicted_box[0]
            sam_box_heigth = predicted_box[3] - predicted_box[1]

            if sam_box_width > bbox_width:
                print("larger width")

            if sam_box_heigth > bbox_height:
                print("bigger height")             


    elif type_of_SAM_segmentation == "naive_0":
        sam_prediction = np.zeros((image.shape[0], image.shape[1], 1)) 

    elif type_of_SAM_segmentation == "naive_1":
        sam_prediction = np.ones((image.shape[0], image.shape[1], 1)) 
    
    #  print("number of segmented elements:", len(masks))
    # print(masks[0].keys())
    
    # plt.figure(figsize=(20,20))
    # plt.imshow(np.array(next_item["raw_img"]))
    # show_anns(masks)
    # plt.axis('off')
    # plt.show() 

    # print(dice_metric_numpy_no_batch(sam_prediction, next_item["mask"]))
    dice_current_example = dice_metric_numpy_no_batch(sam_prediction, next_item["mask"])
    dice_over_all_examples[i] = dice_current_example
    print(dice_current_example)

if type_of_SAM_segmentation == "statistics":
    print("mean x1", sum(mean_x1) / len(mean_x1))  # 168
    print("mean x2", sum(mean_x2) / len(mean_x2))  # 487
    print("mean y1", sum(mean_y1) / len(mean_y1))  # 24
    print("mean y2", sum(mean_y2) / len(mean_y2))  # 333  

print(dice_over_all_examples)

# statisical calculation
n = len(dice_over_all_examples)
confidence_level = 0.95

mean_dice = np.mean(dice_over_all_examples)
std_dev_dice = np.std(dice_over_all_examples)

# Calculate the standard error of the mean
std_err_mean = std_dev_dice / np.sqrt(n)

# Calculate the margin of error for the confidence interval (using t-distribution)
# Assuming a sample size less than 30, t-distribution is often more appropriate
if n > 1:
    h = std_err_mean * stats.t.ppf((1 + confidence_level) / 2, n - 1)
else:
    h = 0 # Cannot calculate CI with a single sample

# Calculate the confidence interval
confidence_interval = (mean_dice - h, mean_dice + h)

print(f"Mean Dice Score: {mean_dice:.3f}")
print(f"Standard Deviation: {std_dev_dice:.3f}")
print(f"{confidence_level*100:.0f}% Confidence Interval: [{confidence_interval[0]:.3f}, {confidence_interval[1]:.3f}]")
print(f"Number of Samples (N): {n}")

print(datetime.datetime.now())
