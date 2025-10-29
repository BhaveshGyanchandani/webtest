# utils.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from monai.transforms import Compose, LoadImaged, EnsureChannelFirstd, ResizeWithPadOrCropd, ToTensord
import tempfile
import nibabel as nib

model = torch.load("tumor_model.pth", map_location=torch.device("cpu"))
model.eval()

# MONAI preprocessing
transforms = Compose([
    LoadImaged(keys=["image", "mask"]),
    EnsureChannelFirstd(keys=["image", "mask"]),
    ResizeWithPadOrCropd(keys=["image", "mask"], spatial_size=(128, 128, 128)),
    ToTensord(keys=["image", "mask"])
])

def dice_coefficient(pred, target, smooth=1e-6):
    pred = torch.softmax(pred, dim=1)
    intersection = (pred * target).sum(dim=(2, 3, 4))
    union = pred.sum(dim=(2, 3, 4)) + target.sum(dim=(2, 3, 4))
    dice = (2. * intersection + smooth) / (union + smooth)
    return dice.mean()

def predict_and_visualize(image_file, mask_file):
    # Save both uploaded files temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".nii.gz") as i_tmp, \
         tempfile.NamedTemporaryFile(delete=False, suffix=".nii.gz") as m_tmp:
        i_tmp.write(image_file.read())
        m_tmp.write(mask_file.read())
        image_path = i_tmp.name
        mask_path = m_tmp.name

    # Apply preprocessing
    data = transforms({"image": image_path, "mask": mask_path})
    image, mask = data["image"].unsqueeze(0), data["mask"].unsqueeze(0)

    # Inference
    with torch.no_grad():
        output = model(image)
        dice = dice_coefficient(output, mask)

    # Prediction mask
    predicted_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()  # [128, 128, 128]
    image_slice = image[0, 0, :, :, 64].cpu().numpy()
    mask_slice = mask[0, 0, :, :, 64].cpu().numpy()

    pred_slice = predicted_mask[:, :, 64]

    return image_slice, mask_slice, pred_slice, float(dice)
