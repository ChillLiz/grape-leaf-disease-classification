# Grape leaf disease classification

A computer vision project developed as a team at the Pontificia Universidad Católica del Perú (PUCP). We fine-tuned **ConvNeXt V2 Nano** in PyTorch to classify grape leaf photos as healthy, bacterial leaf spot, downy mildew, or powdery mildew.

[View the training and evaluation notebook](ConvNeXt.ipynb)

## What we built

- A four-class image classification pipeline using transfer learning, image augmentation, and early stopping.
- A stratified 70/15/15 split of the 2,726-image Niphad dataset, with metrics per class, a confusion matrix, and ROC curves.
- A review of exact duplicates to assess how the original split affected evaluation.

## Results and evaluation limits

The original run recorded **99.02% accuracy** (405 of 409 images) and **0.9693 macro F1** on its test split. When we reconstructed the split from the project archive with seed 42, **78 of the 409 test images matched a training file byte for byte**. The notebook preserves the original experiment. A fresh evaluation should remove duplicates before splitting or keep copies of each image in the same split.

## Run the notebook

1. Download [Niphad Grape Leaf Disease Dataset v5](https://data.mendeley.com/datasets/8nnd2ypcv3/5) and extract it.
2. In the notebook, set DATA_ROOT to the folder that contains the four class directories. The default is data/grape-leaf. You can also set GRAPE_DATA_DIR before opening Jupyter.
3. Run the cells to install the listed dependencies, train the model, and save your checkpoint under artifacts/. A GPU can speed up training.

## Credits and sources

**Project team** — Daysi Lizet Campos Fernández, Richard Hernán Durán Tinoco, and Andrés Flores Espinoza.

**Dataset** — Dharrao et al., Niphad Grape Leaf Disease Dataset, v5, [DOI 10.17632/8nnd2ypcv3.5](https://doi.org/10.17632/8nnd2ypcv3.5), CC BY 4.0.

**Pretrained model** — [ConvNeXt V2 Nano from timm](https://huggingface.co/timm/convnextv2_nano.fcmae_ft_in1k), CC BY-NC 4.0.
