# Fabric Defect Detection using Transfer Learning

Classify fabric images into defect classes (`good`, `hole`, `patched`, `stain`) with a
pretrained ResNet that is fine-tuned on a textile defect dataset. Every prediction can be
explained with a Grad-CAM heatmap, and a small Streamlit app turns the model into an
inspection demo: upload an image, get the predicted class, the confidence for each class,
and the region of the image that drove the decision.

## Why this exists

Textile mills inspect kilometres of fabric by hand. Human inspectors are slow, they tire
after a few hours, and two inspectors often disagree on the same roll. Automatic defect
detection lets a mill flag defective fabric right on the machine, so faulty material is
caught before it becomes a finished garment and the inspection record is consistent.
The same idea applies to any surface inspection task: the model only needs a folder of
labelled images per class.

## Approach

1. **Pretrained backbone.** A torchvision ResNet (`resnet18` by default, `resnet50` also
   supported) trained on ImageNet already knows edges, textures and shapes, which is most
   of what a fabric image contains.
2. **Freeze the early layers.** The convolutional backbone is frozen first, so training
   only touches the new classifier. This works with a few hundred images per class and
   trains in minutes.
3. **Replace the classifier head.** The original 1000-class ImageNet layer is swapped for
   dropout plus a linear layer with one output per fabric class.
4. **Fine-tune the last block.** After the head has settled, the last residual block
   (`layer4`) is unfrozen and trained at a lower learning rate, so the deepest features
   adapt to fabric textures.
5. **Explain with Grad-CAM.** The gradients flowing into the last convolutional block are
   turned into a heatmap, which shows the region the model looked at. Inspectors can
   reject a wrong prediction quickly instead of trusting a black box.
6. **Serve with Streamlit.** The app loads the saved checkpoint, shows the prediction with
   per-class probabilities, and puts the Grad-CAM overlay next to the original image.

## Repository structure

```
fabric-defect-detection/
├── README.md            this file
├── LICENSE              MIT
├── requirements.txt     Python dependencies
├── config.yaml          all settings: paths, image size, epochs, backbone, classes
├── dataset.py           folder-per-class dataset, transforms, train/val split helper
├── model.py             ResNet with a new head, freeze/unfreeze, checkpoint save/load
├── train.py             two-stage training loop, curves, best-checkpoint saving
├── evaluate.py          accuracy, per-class report, confusion matrix image
├── gradcam.py           Grad-CAM heatmap and overlay (also usable from the command line)
└── app.py               Streamlit inspection demo
```

## Installation

Python 3.9 or newer is required.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

A CUDA-capable GPU is optional. Training runs on CPU, but it is slow: expect a few
minutes per epoch on a small dataset instead of seconds.

## Dataset layout

The scripts expect one folder per class, split into `train/` and `val/`:

```
data/fabric/
├── train/
│   ├── good/       img_0001.jpg ...
│   ├── hole/
│   ├── patched/
│   └── stain/
└── val/
    ├── good/
    ├── hole/
    ├── patched/
    └── stain/
```

Any number of images per class works. The class names must match `model.class_names` in
`config.yaml`, because the position in that list defines the label id used everywhere.

If you only have one folder of class sub-folders, let the helper build the split:

```bash
python dataset.py --source data/raw --destination data/fabric --val-fraction 0.2
```

It copies (never moves) the images into `data/fabric/train` and `data/fabric/val`. If the
`val/` folder is missing at training time, `train.py` holds out `dataset.val_fraction` of
`train/` instead, so a single folder still runs.

The dataset itself is not part of this repository. Use any fabric or surface defect
dataset that is organised as one folder per class, or your own labelled images.

## Train

```bash
python train.py
```

Useful options:

```bash
python train.py --epochs 20 --fine-tune-epochs 10 --batch-size 16
python train.py --device cpu
```

Training runs in two stages as described above. After every epoch it prints the training
and validation loss and accuracy, and it saves the checkpoint whenever validation accuracy
improves. At the end it writes:

- `checkpoints/best_model.pt` the best weights plus the settings needed to rebuild the model
- `outputs/training_curves.png` loss and accuracy curves for the whole run

## Evaluate

```bash
python evaluate.py                # validation split
python evaluate.py --split test   # any other split folder that exists
```

This prints the overall accuracy and a per-class classification report (precision, recall,
F1), and saves `outputs/confusion_matrix_val.png` so you can see which classes get
confused with each other.

## Grad-CAM from the command line

```bash
python gradcam.py --image path/to/fabric.jpg
```

The overlay is written to `outputs/gradcam_<image name>.jpg`, and the predicted class with
the probability of every class is printed. `gradcam.py` explains in comments why the last
convolutional block is used as the target layer.

## Run the app

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501). The app reads the
checkpoint path from `config.yaml`; if no checkpoint exists yet it shows a clear message
telling you to run `python train.py` first, instead of failing.

## Configuration

Everything lives in `config.yaml`, and every script reads its settings from there.

| Key | Meaning |
| --- | --- |
| `dataset.root` | folder that holds `train/` and `val/` |
| `dataset.image_size` | square input size (224 matches the ImageNet pretraining) |
| `dataset.num_workers` | DataLoader workers, use 0 on Windows if it complains |
| `dataset.val_fraction` | held-out share when no `val/` folder exists |
| `training.batch_size` | images per step |
| `training.epochs` | stage 1 epochs (head only, backbone frozen) |
| `training.learning_rate` | stage 1 learning rate |
| `training.fine_tune_epochs` | stage 2 epochs (last block unfrozen) |
| `training.fine_tune_learning_rate` | stage 2 learning rate |
| `training.scheduler_step`, `scheduler_gamma` | StepLR schedule |
| `model.backbone` | `resnet18`, `resnet34` or `resnet50` |
| `model.class_names` | class list, in the order that defines label ids |
| `model.dropout` | dropout before the final linear layer |
| `output.checkpoint` | where the best checkpoint is written |
| `output.output_dir` | where curves, matrices and heatmaps are written |

Changing the classes means editing `model.class_names` and `model.num_classes` and
retraining, because the classifier head is tied to those classes.

## Results

The original project this repository is based on reported over 90% accuracy on a fabric
defect classification task.

This repository is an independent implementation of that approach, written from scratch.
The original author's code was not available, so nothing here is copied from it, and the
figure above is not reproduced here. No dataset and no trained checkpoint are included, so
this repository does not claim a measured accuracy of its own: the number depends entirely
on the images you train on, the number of classes, and how balanced they are. Run
`python evaluate.py` after training to get the accuracy for your data, and use the
confusion matrix to see where it fails.

Practical notes from building it:

- Freezing the backbone for the first stage is what makes a few hundred images per class
  workable. Training the whole network from the start tends to overfit quickly.
- Class imbalance is the usual cause of a high overall accuracy with a bad minority class.
  The per-class report in `evaluate.py` shows this immediately.
- Grad-CAM on a correctly classified image should highlight the defect, not the
  background. If it highlights the fabric weave everywhere, the model is probably relying
  on texture statistics rather than the defect, which usually means too little data or too
  many epochs.

## License

MIT, see [LICENSE](LICENSE). Copyright (c) 2026 Geetansh Jain.
