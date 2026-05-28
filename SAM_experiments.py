# python SAM_experiments.py | tee "outputs/SAM_fullAnnotation_largestArea.txt"
# pip install git+https://github.com/facebookresearch/segment-anything.git@dca509fe793f601edb92606367a655c15ac00fdf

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
import numpy as np
import pandas as pd
import os 

print(datetime.datetime.now())

# Parameters melanoma
image_size_output = 512
img_center_crop = False
nb_load_data = 0  ## If 0 --> Load all the data
model_architecture = "unet"

selected_dataset = "waterloo"  # possibles values: slimia, slimia_full, ISIC, waterloo
print("Experiments perform on:", selected_dataset)

if selected_dataset == "ISIC":
    gt_extension = ["_segmentation.png"]
    path_melanoma_dataset = '/home/jovyan/data2/isic_melanoma_2018/'
    test_dataset = is18_melanonoma(
        path_melanoma_dataset,
        'ISIC2018_Task1-2_Test_Input',
        'ISIC2018_Task1_Test_GroundTruth',
        gt_extension=gt_extension,
        transforms=None,
        image_size=image_size_output,
        center_crop=img_center_crop
    )

elif selected_dataset == "waterloo":
    gt_extension = ["_contour.png"]
    path_melanoma_dataset = '/home/jovyan/data2/uwaterloo_skin_cancer/'
    test_dataset = uwaterloo_skin_cancer(
        path_melanoma_dataset,
        gt_extension=gt_extension,
        transforms=None,
        image_size=image_size_output,
        center_crop=img_center_crop
    )

elif selected_dataset == "slimia":
    path_slimia_dataset = "/home/jovyan/data2/SLiMIA/"

    test_dataset = slimia_spheroid_restricted(
        path_slimia_dataset,
        microscope_folder="Axiovert200M",
        setup_folder="Axiovert200M_Kunz-Schughart",
        seeding_density="3000cells",
        img_extension=".ome.tiff",
        gt_extension=".tiff",
        transforms=None,
        image_size=image_size_output,
        center_crop=img_center_crop
    )

elif selected_dataset == "slimia_full":
    path_slimia_dataset = "/home/jovyan/data2/SLiMIA/"

    test_dataset = slimia_spheroid_full(
        path_slimia_dataset,
        img_extension=".ome.tiff",
        gt_extension=".tiff",
        transforms=None,
        image_size=image_size_output,
        center_crop=img_center_crop,
        loading_data=nb_load_data
    )

else:
    print("dataset not available")

print("Dataset size:", len(test_dataset))

visualization_mode = False
verbose_model = True
results_visualization = False
transform_test = transform_imgMask_class(training=False)
mask_selection = "union"  # possibilites: "biggest", "union", "several_masks"
type_of_SAM_segmentation = "naive_1"  # possibilites: "full", "point_based", "naive_0", "naive_1", "bounding_box", "statistics"

# Bounding-box experiment parameters
bounding_box_experiment = "None"  # possibilities: "None", "random_translation", "random_resize_decrease", "random_resize_increase", "mean_bbox", "agnostic"
percent_random_transformation = 0.15
translation_min_percent = 0.05

# Ideal reference options
save_ideal_reference = False
load_ideal_reference = True

# Multi-run option
list_seeds = [2408, 2409, 2410, 2411, 2412]
# list_seeds = [2408]

if type_of_SAM_segmentation == "bounding_box":
    if bounding_box_experiment != "None":
        print("bounding_box_experiment:", bounding_box_experiment)
        print("percent_random_transformation:", percent_random_transformation)
        print("Interval random transformation:", percent_random_transformation - translation_min_percent, percent_random_transformation)

print("Type of SAM segmentation:", type_of_SAM_segmentation)
if type_of_SAM_segmentation == "full":
    print("Type of mask selection:", mask_selection)


def compute_mask_for_evaluation(anns, mask_selection, number_of_masks_considered=1):
    if len(anns) == 0:
        return np.ones((512, 512, number_of_masks_considered))

    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)

    if mask_selection == "union":
        output_mask = np.full(
            (sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1]),
            False
        )
        for i in range(len(anns)):
            output_mask = np.logical_or(output_mask, sorted_anns[i]['segmentation'])
        return output_mask

    elif mask_selection == "biggest":
        return sorted_anns[0]["segmentation"] * 255

    elif mask_selection == "several_masks":
        output_mask = np.ones((
            sorted_anns[0]['segmentation'].shape[0],
            sorted_anns[0]['segmentation'].shape[1],
            number_of_masks_considered
        ))
        for i in range(number_of_masks_considered):
            m = ann['segmentation']
            output_mask[m] = [255]
        return output_mask
    else:
        raise Exception("Mask selection method not implemented!")


def compute_binary_segmentation_metrics(pred_mask, gt_mask):
    pred_mask = np.asarray(pred_mask).astype(bool)
    gt_mask = np.asarray(gt_mask).astype(bool)

    fp = np.logical_and(pred_mask, np.logical_not(gt_mask)).sum()
    fn = np.logical_and(np.logical_not(pred_mask), gt_mask).sum()
    union = np.logical_or(pred_mask, gt_mask).sum()
    intersection = np.logical_and(pred_mask, gt_mask).sum()

    if union == 0:
        iou = 1.0
        nce = 0.0
    else:
        iou = intersection / union
        nce = (fp + fn) / union

    return fp, fn, union, iou, nce


def compute_bbox_metrics(ideal_box, prompt_box):
    x1_i, y1_i, x2_i, y2_i = ideal_box
    x1_p, y1_p, x2_p, y2_p = prompt_box

    ideal_width = x2_i - x1_i
    ideal_height = y2_i - y1_i
    prompt_width = x2_p - x1_p
    prompt_height = y2_p - y1_p

    ideal_area = max(0, ideal_width) * max(0, ideal_height)
    prompt_area = max(0, prompt_width) * max(0, prompt_height)

    inter_x1 = max(x1_i, x1_p)
    inter_y1 = max(y1_i, y1_p)
    inter_x2 = min(x2_i, x2_p)
    inter_y2 = min(y2_i, y2_p)

    inter_width = max(0, inter_x2 - inter_x1)
    inter_height = max(0, inter_y2 - inter_y1)
    inter_area = inter_width * inter_height

    union_area = ideal_area + prompt_area - inter_area
    if union_area == 0:
        bbox_iou = 1.0
    else:
        bbox_iou = inter_area / union_area

    if ideal_area == 0:
        bbox_area_ratio = np.nan
    else:
        bbox_area_ratio = prompt_area / ideal_area

    ideal_center_x = (x1_i + x2_i) / 2
    ideal_center_y = (y1_i + y2_i) / 2
    prompt_center_x = (x1_p + x2_p) / 2
    prompt_center_y = (y1_p + y2_p) / 2

    shift_x = prompt_center_x - ideal_center_x
    shift_y = prompt_center_y - ideal_center_y
    shift_euclidean = np.sqrt(shift_x ** 2 + shift_y ** 2)

    return bbox_iou, bbox_area_ratio, shift_x, shift_y, shift_euclidean


def load_ideal_reference_dict(csv_path):
    if not os.path.exists(csv_path):
        print("Ideal reference file not found:", csv_path)
        return {}

    df_ideal = pd.read_csv(csv_path)

    # force conversion colonne entière
    df_ideal["dice_ideal"] = pd.to_numeric(df_ideal["dice_ideal"], errors="coerce")

    ideal_reference_dict = {}

    for _, row in df_ideal.iterrows():
        key = (
            row["image_id"],
            row["dataset"],
            row["model"],
            # row["seed"],  # selon ton design
        )

        ideal_reference_dict[key] = row["dice_ideal"]

    print("Loaded ideal reference from:", csv_path)
    print("Number of reference entries:", len(ideal_reference_dict))

    return ideal_reference_dict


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

model_name_for_storage = os.path.basename(path_weights)
model_name_clean = os.path.basename(path_weights).replace(".pth", "")
dataset_name = selected_dataset

if type_of_SAM_segmentation == "bounding_box":
    if bounding_box_experiment == "None":
        experiment_name = "bbox_ideal"
    elif bounding_box_experiment in [
        "random_translation",
        "random_resize_decrease",
        "random_resize_increase"
    ]:
        level_min_name = max(0, percent_random_transformation - translation_min_percent)
        level_max_name = percent_random_transformation
        experiment_name = f"bbox_{bounding_box_experiment}_{level_min_name:.2f}-{level_max_name:.2f}"
    else:
        experiment_name = f"bbox_{bounding_box_experiment}"
else:
    experiment_name = type_of_SAM_segmentation

ideal_reference_csv_path = f"outputs/SAM_{dataset_name}_{model_name_clean}_bbox_ideal_allSeeds.csv"
all_results_csv_path = f"outputs/SAM_{dataset_name}_{model_name_clean}_{experiment_name}_allSeeds_results.csv"

sam.to(device='cuda')

# Create model predictor according the expected output
if type_of_SAM_segmentation == "full":
    mask_generator = SamAutomaticMaskGenerator(sam)

elif type_of_SAM_segmentation == "point_based" or type_of_SAM_segmentation == "bounding_box":
    sam_predictor = SamPredictor(sam)

all_results = []

if type_of_SAM_segmentation == "statistics":
    mean_x1 = []
    mean_x2 = []
    mean_y1 = []
    mean_y2 = []

for seed in list_seeds:
    print("====================================")
    print("Starting run with seed:", seed)
    print("====================================")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    detailed_results_csv_path = f"outputs/SAM_{dataset_name}_{model_name_clean}_{experiment_name}_seed{seed}_results.csv"

    ideal_reference_dict = {}
    if load_ideal_reference:
        ideal_reference_dict = load_ideal_reference_dict(ideal_reference_csv_path)

    dice_over_all_examples = []
    results = []

    for i, next_item in enumerate(test_dataset, 0):
        print("-------- Next Image --------")
        print("Image name:", next_item['img_name'])

        image = np.array(next_item["raw_img"])

        ideal_box = np.array([np.nan, np.nan, np.nan, np.nan])
        prompt_box = np.array([np.nan, np.nan, np.nan, np.nan])

        if type_of_SAM_segmentation == "full":
            masks = mask_generator.generate(image)
            sam_prediction = np.expand_dims(compute_mask_for_evaluation(masks, mask_selection), axis=2)

        elif type_of_SAM_segmentation == "statistics":
            input_box = masks_to_boxes(transforms.functional.to_tensor(next_item["mask"]))[0, :].numpy()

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
            sam_predictor.set_image(image)

            if type_of_SAM_segmentation == "point_based":
                input_point = np.array([[image.shape[0] // 2, image.shape[1] // 2]])
                input_label = np.array([1])

                masks, scores, logits = sam_predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=False,
                )

            elif type_of_SAM_segmentation == "bounding_box":
                if bounding_box_experiment == "mean_bbox":

                    if selected_dataset == "ISIC":
                        x1 = 168
                        y1 = 24
                        x2 = 487
                        y2 = 333

                    elif selected_dataset == "waterloo":
                        x1 = 369
                        y1 = 179
                        x2 = 468
                        y2 = 302

                    elif selected_dataset == "slimia":
                        x1 = 291
                        y1 = 197
                        x2 = 388
                        y2 = 295

                    ideal_box = np.array([x1, y1, x2, y2]).copy()

                    bbox_width = x2 - x1
                    bbox_height = y2 - y1

                    img_height = image.shape[0]
                    img_width = image.shape[1]

                else:
                    mask_for_box = next_item["mask"]

                    # remove channel dimension if needed
                    if len(mask_for_box.shape) == 3:
                        mask_for_box = mask_for_box[:, :, 0]

                    # binarize mask
                    mask_for_box = mask_for_box > 0

                    # skip empty masks
                    if not np.any(mask_for_box):
                        print("Empty mask, skipping image:", next_item["img_name"])
                        print("Mask path:", next_item["mask_path"])
                        print("Unique mask values:", np.unique(next_item["mask"]))
                        continue

                    input_box = masks_to_boxes(
                        torch.tensor(mask_for_box, dtype=torch.uint8).unsqueeze(0)
                    )[0, :].numpy()

                    print(next_item["mask"].shape)

                    img_height = next_item["mask"].shape[0]
                    img_width = next_item["mask"].shape[1]

                    ideal_box = input_box.copy()

                    x1 = input_box[0]
                    y1 = input_box[1]
                    x2 = input_box[2]
                    y2 = input_box[3]

                    bbox_width = x2 - x1
                    bbox_height = y2 - y1

                if bounding_box_experiment == "agnostic":
                    x1 = round(img_width * 0.25)
                    y1 = round(img_height * 0.25)
                    x2 = round(img_width * 0.75)
                    y2 = round(img_height * 0.75)

                elif bounding_box_experiment == "random_translation":
                    max_translation = percent_random_transformation
                    min_translation = max(0, percent_random_transformation - translation_min_percent)

                    min_shift_height = round(min_translation * bbox_height)
                    max_shift_height = round(max_translation * bbox_height)

                    min_shift_width = round(min_translation * bbox_width)
                    max_shift_width = round(max_translation * bbox_width)

                    if random.random() < 0.5:
                        random_shift_height = random.randint(min_shift_height, max_shift_height)
                    else:
                        random_shift_height = -random.randint(min_shift_height, max_shift_height)

                    if random.random() < 0.5:
                        random_shift_width = random.randint(min_shift_width, max_shift_width)
                    else:
                        random_shift_width = -random.randint(min_shift_width, max_shift_width)

                    x1 = max(0, x1 + random_shift_width)
                    x2 = min(x2 + random_shift_width, img_width)

                    y1 = max(0, y1 + random_shift_height)
                    y2 = min(y2 + random_shift_height, img_height)

                elif bounding_box_experiment == "random_resize_decrease":
                    min_resize = max(0, percent_random_transformation - translation_min_percent)
                    max_resize = percent_random_transformation

                    random_resize_height = random.randint(
                        round(min_resize * bbox_height),
                        round(max_resize * bbox_height)
                    )
                    random_resize_width = random.randint(
                        round(min_resize * bbox_width),
                        round(max_resize * bbox_width)
                    )

                    x1 = max(0, x1 + random_resize_width)
                    x2 = min(x2 - random_resize_width, img_width)

                    y1 = max(0, y1 + random_resize_height)
                    y2 = min(y2 - random_resize_height, img_height)

                elif bounding_box_experiment == "random_resize_increase":
                    min_resize = max(0, percent_random_transformation - translation_min_percent)
                    max_resize = percent_random_transformation

                    random_resize_height = random.randint(
                        round(min_resize * bbox_height),
                        round(max_resize * bbox_height)
                    )
                    random_resize_width = random.randint(
                        round(min_resize * bbox_width),
                        round(max_resize * bbox_width)
                    )

                    x1 = max(0, x1 - random_resize_width)
                    x2 = min(x2 + random_resize_width, img_width)

                    y1 = max(0, y1 - random_resize_height)
                    y2 = min(y2 + random_resize_height, img_height)

                elif bounding_box_experiment == "None":
                    pass

                input_box = np.array([x1, y1, x2, y2])
                prompt_box = input_box.copy()

                masks, scores, logits = sam_predictor.predict(
                    point_labels=np.array([1]),
                    box=input_box,
                    multimask_output=False,
                )

            else:
                raise Exception("This type of input is not supported")

            sam_prediction = np.expand_dims(masks[0, :], axis=2)

            if type_of_SAM_segmentation == "bounding_box" and np.any(sam_prediction):
                predicted_box = masks_to_boxes(transforms.functional.to_tensor(sam_prediction))[0, :].numpy()

                sam_box_width = predicted_box[2] - predicted_box[0]
                sam_box_heigth = predicted_box[3] - predicted_box[1]

                # if sam_box_width > bbox_width:
                #     print("larger width")

                # if sam_box_heigth > bbox_height:
                #     print("bigger height")

        elif type_of_SAM_segmentation == "naive_0":
            sam_prediction = np.zeros((image.shape[0], image.shape[1], 1))

        elif type_of_SAM_segmentation == "naive_1":
            sam_prediction = np.ones((image.shape[0], image.shape[1], 1))

        dice_current_example = dice_metric_numpy_no_batch(sam_prediction, next_item["mask"])
        dice_over_all_examples.append(dice_current_example)
        print("Dice:", dice_current_example)

        pred_mask_eval = sam_prediction[:, :, 0]
        gt_mask_eval = next_item["mask"]
        if len(gt_mask_eval.shape) == 3:
            gt_mask_eval = gt_mask_eval[:, :, 0]

        fp, fn, union, iou, nce = compute_binary_segmentation_metrics(pred_mask_eval, gt_mask_eval)

        print("IoU:", iou)
        print("FP:", fp, "FN:", fn, "Union:", union, "NCE:", nce)

        bbox_iou = np.nan
        bbox_area_ratio = np.nan
        bbox_shift_x = np.nan
        bbox_shift_y = np.nan
        bbox_shift_euclidean = np.nan

        if type_of_SAM_segmentation == "bounding_box":
            bbox_iou, bbox_area_ratio, bbox_shift_x, bbox_shift_y, bbox_shift_euclidean = compute_bbox_metrics(ideal_box, prompt_box)

        dice_ideal = np.nan
        rpd = np.nan

        if type_of_SAM_segmentation == "bounding_box":
            if bounding_box_experiment == "None":
                dice_ideal = dice_current_example
                rpd = 0.0

            elif load_ideal_reference:
                key = (
                    next_item["img_name"],
                    selected_dataset,
                    model_name_for_storage,
                    seed,
                )

                if key in ideal_reference_dict:
                    dice_ideal = ideal_reference_dict[key]
                    if dice_ideal > 0:
                        rpd = (dice_ideal - dice_current_example) / dice_ideal
                    else:
                        rpd = np.nan

        level_min = np.nan
        level_max = np.nan
        if type_of_SAM_segmentation == "bounding_box" and bounding_box_experiment in [
            "random_translation",
            "random_resize_decrease",
            "random_resize_increase"
        ]:
            level_min = max(0, percent_random_transformation - translation_min_percent)
            level_max = percent_random_transformation

        if dataset_name != 'slimia_full':
            result_row = {
                "image_id": next_item["img_name"],
                "dataset": selected_dataset,
                "model": model_name_for_storage,
                "seed": seed,

                "prompt_type": type_of_SAM_segmentation,
                "perturbation_type": bounding_box_experiment if type_of_SAM_segmentation == "bounding_box" else "None",
                "level": percent_random_transformation if type_of_SAM_segmentation == "bounding_box" else np.nan,
                "level_min": level_min,
                "level_max": level_max,

                "ideal_bbox_x1": ideal_box[0],
                "ideal_bbox_y1": ideal_box[1],
                "ideal_bbox_x2": ideal_box[2],
                "ideal_bbox_y2": ideal_box[3],

                "prompt_bbox_x1": prompt_box[0],
                "prompt_bbox_y1": prompt_box[1],
                "prompt_bbox_x2": prompt_box[2],
                "prompt_bbox_y2": prompt_box[3],

                "bbox_iou": bbox_iou,
                "bbox_area_ratio": bbox_area_ratio,
                "bbox_shift_x": bbox_shift_x,
                "bbox_shift_y": bbox_shift_y,
                "bbox_shift_euclidean": bbox_shift_euclidean,

                "dice": dice_current_example,
                "iou": iou,
                "fp": fp,
                "fn": fn,
                "union": union,
                "nce": nce,
                "nce_percent": 100 * nce,

                "dice_ideal": dice_ideal,
                "rpd": rpd,

                "mask_pred_path": ""
            }

        else:
            metadata = next_item["metadata"]
            result_row = {
                "image_id": next_item["img_name"],
                "dataset": selected_dataset,
                "model": model_name_for_storage,
                "seed": seed,

                "microscope": metadata["microscope"],
                "setup": metadata["setup"],
                "cell_line": metadata["cell_line"],
                "culture_medium": metadata["culture_medium"],
                "formation_method": metadata["formation_method"],
                "seeding_density": metadata["seeding_density"],
                "timepoint": metadata["timepoint"],
                "biological_replicate": metadata["biological_replicate"],
                "technical_replicate": metadata["technical_replicate"],
                "magnification": metadata["magnification"],
                "condition_id": metadata["condition_id"],

                "prompt_type": type_of_SAM_segmentation,
                "perturbation_type": bounding_box_experiment if type_of_SAM_segmentation == "bounding_box" else "None",
                "level": percent_random_transformation if type_of_SAM_segmentation == "bounding_box" else np.nan,
                "level_min": level_min,
                "level_max": level_max,

                "ideal_bbox_x1": ideal_box[0],
                "ideal_bbox_y1": ideal_box[1],
                "ideal_bbox_x2": ideal_box[2],
                "ideal_bbox_y2": ideal_box[3],

                "prompt_bbox_x1": prompt_box[0],
                "prompt_bbox_y1": prompt_box[1],
                "prompt_bbox_x2": prompt_box[2],
                "prompt_bbox_y2": prompt_box[3],

                "bbox_iou": bbox_iou,
                "bbox_area_ratio": bbox_area_ratio,
                "bbox_shift_x": bbox_shift_x,
                "bbox_shift_y": bbox_shift_y,
                "bbox_shift_euclidean": bbox_shift_euclidean,

                "dice": dice_current_example,
                "iou": iou,
                "fp": fp,
                "fn": fn,
                "union": union,
                "nce": nce,
                "nce_percent": 100 * nce,

                "dice_ideal": dice_ideal,
                "rpd": rpd,

                "image_path": next_item["image_path"],
                "mask_path": next_item["mask_path"],
                "mask_pred_path": ""
            }

        results.append(result_row)
        all_results.append(result_row)

    if type_of_SAM_segmentation == "statistics":
        print("mean x1", sum(mean_x1) / len(mean_x1))
        print("mean x2", sum(mean_x2) / len(mean_x2))
        print("mean y1", sum(mean_y1) / len(mean_y1))
        print("mean y2", sum(mean_y2) / len(mean_y2))

    print(dice_over_all_examples)

    if len(results) > 0:
        df_results = pd.DataFrame(results)
        df_results.to_csv(detailed_results_csv_path, index=False)
        print("Detailed results saved at:", detailed_results_csv_path)

    dice_over_all_examples = np.array(dice_over_all_examples)
    n = len(dice_over_all_examples)
    confidence_level = 0.95

    mean_dice = np.mean(dice_over_all_examples)
    std_dev_dice = np.std(dice_over_all_examples)
    std_err_mean = std_dev_dice / np.sqrt(n)

    if n > 1:
        h = std_err_mean * stats.t.ppf((1 + confidence_level) / 2, n - 1)
    else:
        h = 0

    confidence_interval = (mean_dice - h, mean_dice + h)

    print(f"Seed: {seed}")
    print(f"Mean Dice Score: {mean_dice:.3f}")
    print(f"Standard Deviation: {std_dev_dice:.3f}")
    print(f"{confidence_level*100:.0f}% Confidence Interval: [{confidence_interval[0]:.3f}, {confidence_interval[1]:.3f}]")
    print(f"Number of Samples (N): {n}")

# save all seeds together
if len(all_results) > 0:
    df_all_results = pd.DataFrame(all_results)
    df_all_results.to_csv(all_results_csv_path, index=False)
    print("All-seeds detailed results saved at:", all_results_csv_path)

# save ideal reference for all seeds
if save_ideal_reference and len(all_results) > 0:
    df_ideal = pd.DataFrame(all_results)

    df_ideal = df_ideal[[
        "image_id",
        "dataset",
        "model",
        "seed",
        "dice_ideal",
        "ideal_bbox_x1",
        "ideal_bbox_y1",
        "ideal_bbox_x2",
        "ideal_bbox_y2"
    ]].copy()

    df_ideal.to_csv(ideal_reference_csv_path, index=False)
    print("Ideal reference saved at:", ideal_reference_csv_path)

print(datetime.datetime.now())
