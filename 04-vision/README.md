# Lab 4 — Teach a Machine to See

I trained a convolutional neural network (CNN) to classify 32 × 32 color images from CIFAR-10. By epoch 20, the network classified 97.11% of the training images correctly, but its validation accuracy had fallen to 72.98%. I tried training twice as long and, in a separate run, changing how the training images were presented to the network.

**Data augmentation gave the best validation accuracy.** With random crops and horizontal flips, validation accuracy reached **79.24%** at epoch 20. That’s 313 more correct classifications on the same 5,000 validation images. Extending the original training run to 40 epochs never improved on its epoch 11 accuracy.

I also tried the classifier on photos from my own collection. In one photograph, I could change the model’s first choice from airplane to automobile just by [cropping the image around a pickup](#predictions-on-my-own-photos).

[Experiments](#training-experiments) · [Implementation checks](#implementation-checks) · [Feature maps](#reading-the-feature-maps) · [Personal photos](#predictions-on-my-own-photos) · [Throughput](#gpu-throughput) · [Reproduction](#reproducing-the-runs)

## Training experiments

I reserved 5,000 of the 50,000 CIFAR-10 training images for validation and trained on the other 45,000. The official test set was separate. I used Adam with a learning rate of 0.001 and a batch size of 128 for the baseline and augmented runs. For augmentation, I padded each training image by four pixels on each side, took a random 32 × 32 crop, and applied a random horizontal flip. Validation images received no random transformations.

The table reports the **last epoch** of each run. The linked histories contain the individual epoch measurements. Times are the arithmetic means of the recorded training times.

| Run | Epochs | Training accuracy | Validation accuracy | Validation loss | Seconds/epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Baseline CNN](histories/baseline_history.json) | 20 | 97.11% | 72.98% | 1.5164 | 4.23 |
| [Augmented CNN](histories/augmented_history.json) | 20 | 80.39% | **79.24%** | **0.5920** | 5.80 |
| [Dense classifier](histories/dense_history.json) | 20 | 71.40% | 51.32% | 1.6295 | 3.41 |
| [Extended baseline](histories/baseline_long_history.json) | 40 | 98.40% | 73.78% | 2.2470 | 3.83 |
| [Average pooling](histories/average_pool_history.json) | 20 | 92.40% | 73.06% | 0.9972 | 5.25 |

| Baseline | With augmentation |
| --- | --- |
| ![Baseline training and validation loss and accuracy](images/baseline_learning_curves.png) | ![Augmented training and validation loss and accuracy](images/augmented_learning_curves.png) |

The baseline reached its lowest validation loss at epoch 7 (0.7312) and its highest validation accuracy at epoch 11 (75.18%). The distinction matters when choosing which weights to save. Accuracy counts how often the correct class ranks first. Cross-entropy also accounts for the probability assigned to that class. A confident mistake can have a large effect on loss while still counting as one mistake.

I selected checkpoints by minimum validation loss. The baseline checkpoint at epoch 7 classified 74.50% of the validation images correctly. The augmented checkpoint at epoch 20 scored 79.24%. That gives a **4.74 percentage point improvement** under the checkpoint rule, compared with **6.26 points** at equal epoch counts.

The augmented network saw randomly transformed training images on successive passes, so its training accuracy reflects a harder task. The most useful comparison is how both models performed on the same unmodified validation examples.

<details>
<summary>Longer training, average pooling, and the dense classifier</summary>

<a href="images/baseline_long_learning_curves.png"><img src="images/baseline_long_learning_curves.png" width="780" alt="Training and validation curves for 40 epochs without augmentation"></a>

The first 20 epochs of the longer run reproduced the baseline metrics exactly. From epoch 20 to 40, validation accuracy rose 0.80 points while loss rose from 1.5164 to 2.2470. The second half of this run is useful for studying overfitting. The first half supplies no independent replication of the baseline.

| Average pooling | Dense classifier |
| --- | --- |
| ![Learning curves with average pooling](images/average_pool_learning_curves.png) | ![Learning curves for the dense classifier](images/dense_learning_curves.png) |

Replacing max pooling with average pooling changed final validation accuracy by just 0.08 points, or four images, while reducing loss by 0.5192. The dense classifier trailed the baseline by 21.66 points. Convolution gives the network a way to reuse a local pattern detector across the image. These runs compare specific architectures and do not isolate the effect of weight sharing alone.

</details>

## Implementation checks

### From pixels to feature maps

I followed one truck image at index 1000 through [explore_dataset.py](explore_dataset.py). NumPy represented its RGB pixels as a `(32, 32, 3)` array of unsigned bytes. PyTorch put the channels first, producing a `(3, 32, 32)` tensor. For the manual convolution exercise I converted the image to grayscale and removed the singleton channel dimension with `squeeze(0)`.

<a href="images/show_filters.png"><img src="images/show_filters.png" width="840" alt="Grayscale CIFAR-10 image with vertical and horizontal edge responses, sharpening, and averaging"></a>

*The two edge filters use the same symmetric color scale. The sign of the response distinguishes opposite directions of intensity change.*

In [convolution_examples.py](convolution_examples.py), the manual convolution agreed with PyTorch on both a fixed input and a randomly generated binary matrix. I then checked how a shared kernel weight receives a gradient.

For a 2 × 2 kernel of ones sliding over a 3 × 3 grid containing 1 through 9 in row order, I defined the loss as the sum of the four outputs. The upper-left weight multiplies a different input in each window. Its gradient is therefore $1 + 2 + 4 + 5 = 12$. This is the same summation I encountered with the shared bias in [Lab 2](../02-neural-network/README.md), this time across spatial positions.

### Checking the classification loss

In [classification_examples.py](classification_examples.py), I subtracted the largest logit in each row before exponentiating. This let me verify that `[0, 1, 2]` and `[1000, 1001, 1002]` produce the same probabilities without overflowing.

For a batch of $N$ examples with softmax probabilities $P$ and one-hot labels $Y$, the gradient of mean cross-entropy with respect to the logits is $(P-Y)/N$. My NumPy calculation and PyTorch both returned a loss of `0.4076059644443804`. The maximum absolute difference between their gradients was `1.39e-17`.

Before training on the full dataset, I repeatedly trained on one batch. Accuracy went from 9.38% at step 0 to 100% at step 25. This checked that the training loop could fit a small set of examples. Generalization required a separate measurement.

## Reading the feature maps

I expected the trained first-layer kernels to resemble some of the edge detectors I had applied by hand. When I compared the two sets, the most obvious differences to me were changes in color intensity. Several patterns I thought I recognized in the trained kernels were already visible at initialization.

| First-layer kernels at initialization | First-layer kernels after training |
| --- | --- |
| ![Untrained first-layer RGB kernels](images/untrained_kernels.png) | ![Trained first-layer RGB kernels](images/trained_kernels.png) |

Each of these small color squares represents 27 weights, nine for each RGB channel. A kernel describes the operation the model applies at each location. To see what that operation does to an image, I plotted the activations it produced.

### Following an image through the network

The CNN has **356,810 trainable parameters**. Each block applies a 3 × 3 convolution, ReLU, and 2 × 2 pooling. The plots below show activations after ReLU and before pooling. Stages 1, 4, and 7 are the corresponding layer indices.

I initially tried to follow a background response in channel 13 of the first block into the second. When I couldn’t find it, I realized my plotting routine showed a fixed 4 × 4 grid regardless of the number of channels. By the third block, I was looking at only 12.5% of the available maps.

**Stage 1 · 32 channels, each 32 × 32 pixels.** The first convolution takes three input channels and produces 32. Each interior activation depends on a 3 × 3 patch of the input image. Even randomly initialized filters can produce a recognizable outline because neighboring windows share many of the same pixels.

| Before training | After training |
| --- | --- |
| <a href="images/untrained_stage_1.png"><img src="images/untrained_stage_1.png" width="720" alt="Untrained stage 1 feature maps"></a> | <a href="images/trained_stage_1.png"><img src="images/trained_stage_1.png" width="720" alt="Trained stage 1 feature maps"></a> |

**Stage 4 · 64 channels, each 16 × 16 pixels.** Pooling halves each spatial dimension. Each of the next 64 filters has shape `(32, 3, 3)`, so it combines information from all 32 preceding channels. A response in channel 13 can contribute to every output channel. Following channel 13 by number alone tells me very little.

| Before training | After training |
| --- | --- |
| <a href="images/untrained_stage_4.png"><img src="images/untrained_stage_4.png" width="720" alt="Untrained stage 4 feature maps"></a> | <a href="images/trained_stage_4.png"><img src="images/trained_stage_4.png" width="720" alt="Trained stage 4 feature maps"></a> |

**Stage 7 · 128 channels, each 8 × 8 pixels.** A single interior activation now covers an 18 × 18 region of the original image. The model has more channels available to describe each location and fewer locations to describe. In fact, the number of activation values falls from 32,768 in the first grid to 8,192 here.

| Before training | After training |
| --- | --- |
| <a href="images/untrained_stage_7.png"><img src="images/untrained_stage_7.png" width="720" alt="Untrained stage 7 feature maps"></a> | <a href="images/trained_stage_7.png"><img src="images/trained_stage_7.png" width="720" alt="Trained stage 7 feature maps"></a> |

The architecture determines the dimensions at each stage. Training changes which inputs activate the filters. To compare the two columns, I look for changes in the distribution of responses across the image. Brightness alone is difficult to compare if each plot uses its own color scale.

<details>
<summary>How the original 16-channel limit affected the comparison</summary>

| Layer | Full output before pooling | Receptive field | Original grid |
| --- | --- | --- | --- |
| 1 | 32 × 32 × 32 | 3 × 3 | 16 of 32 (50%) |
| 4 | 64 × 16 × 16 | 8 × 8 | 16 of 64 (25%) |
| 7 | 128 × 8 × 8 | 18 × 18 | 16 of 128 (12.5%) |

All nine plots below show just 16 channels apiece. The full untrained and trained grids above show how the channel count increases with depth.

| Source | Stage 1 | Stage 4 | Stage 7 |
| --- | --- | --- | --- |
| Baseline checkpoint | <a href="images/baseline_best_stage_1.png"><img src="images/baseline_best_stage_1.png" width="480" alt="Baseline, 16 of 32 channels"></a> | <a href="images/baseline_best_stage_4.png"><img src="images/baseline_best_stage_4.png" width="480" alt="Baseline, 16 of 64 channels"></a> | <a href="images/baseline_best_stage_7.png"><img src="images/baseline_best_stage_7.png" width="480" alt="Baseline, 16 of 128 channels"></a> |
| Validation image 0, class 7 (horse) | <a href="images/validation_set_00000_7_stage_1.png"><img src="images/validation_set_00000_7_stage_1.png" width="480" alt="Horse, 16 of 32 channels"></a> | <a href="images/validation_set_00000_7_stage_4.png"><img src="images/validation_set_00000_7_stage_4.png" width="480" alt="Horse, 16 of 64 channels"></a> | <a href="images/validation_set_00000_7_stage_7.png"><img src="images/validation_set_00000_7_stage_7.png" width="480" alt="Horse, 16 of 128 channels"></a> |
| Validation plots (16 channels) | <a href="images/Validation_stage_1.png"><img src="images/Validation_stage_1.png" width="480" alt="Validation stage 1, 16 of 32 channels"></a> | <a href="images/Validation_stage_4.png"><img src="images/Validation_stage_4.png" width="480" alt="Validation stage 4, 16 of 64 channels"></a> | <a href="images/Validation_stage_7.png"><img src="images/Validation_stage_7.png" width="480" alt="Validation stage 7, 16 of 128 channels"></a> |

</details>

### Which images produced the strongest responses?

I examined the nine images that elicited the strongest responses from each of several first-layer filters. The red boxes identify the locations within each image where the corresponding filter responded most strongly.

Filter 8 was particularly interesting to me.

<a href="images/filter_8_responses.png"><img src="images/filter_8_responses.png" width="480" alt="Strongest responses for filter 8"></a>

I made three observations about these results.

- Eight of the nine responses occurred along the outer edge of the image.
- Six of the nine responses occurred where one row of the kernel appears to extend beyond the upper boundary of the image.
- The only response occurring entirely within the image was on the yellow truck, at a transition between the brightly colored body and a considerably darker region underneath it.

I suspect this filter responds to abrupt changes in color or brightness. What interests me about this hypothesis is that such a transition could originate either within the photograph itself or artificially through the introduction of padding.

The distinction becomes particularly interesting when considering how the images were normalized. Pixel values originally ranging from [0, 1] were normalized to [−1, 1]. Consequently, a black pixel has a normalized value of −1, whereas a zero introduced through padding corresponds to midgray in the original color space. A seemingly uniform black background can therefore present a considerable contrast to the kernel at the image boundary.

This might also explain why several of the strongest responses occurred in regions containing virtually none of the subject being classified.

One way to investigate this hypothesis would be to repeat the experiment with the same learned parameters and input images, replacing zero padding with replication padding. Comparing activation values at the original coordinates would help establish how much of the response was attributable to the artificial boundary.

I am also curious why all six responses involving apparent padding occurred along the upper boundary. If this tendency persisted across a larger sample, I would investigate whether the spatial arrangement of the kernel's learned weights makes it particularly sensitive to transitions in one direction.

<details>
<summary>Strongest responses for seven additional filters</summary>

| Filter 0 | Filter 1 |
| --- | --- |
| <a href="images/filter_0_responses.png"><img src="images/filter_0_responses.png" width="480" alt="Filter 0 responses"></a> | <a href="images/filter_1_responses.png"><img src="images/filter_1_responses.png" width="480" alt="Filter 1 responses"></a> |

| Filter 2 | Filter 3 |
| --- | --- |
| <a href="images/filter_2_responses.png"><img src="images/filter_2_responses.png" width="480" alt="Filter 2 responses"></a> | <a href="images/filter_3_responses.png"><img src="images/filter_3_responses.png" width="480" alt="Filter 3 responses"></a> |

| Filter 4 | Filter 20 |
| --- | --- |
| <a href="images/filter_4_responses.png"><img src="images/filter_4_responses.png" width="480" alt="Filter 4 responses"></a> | <a href="images/filter_20_responses.png"><img src="images/filter_20_responses.png" width="480" alt="Filter 20 responses"></a> |

| Filter 31 |
| --- |
| <a href="images/filter_31_responses.png"><img src="images/filter_31_responses.png" width="480" alt="Filter 31 responses"></a> |

</details>

<details>
<summary>First-layer kernels across the four CNN training runs</summary>

| Baseline | Extended training |
| --- | --- |
| <a href="images/baseline_kernels.png"><img src="images/baseline_kernels.png" width="720" alt="Baseline kernels"></a> | <a href="images/baseline_long_kernels.png"><img src="images/baseline_long_kernels.png" width="720" alt="Extended baseline kernels"></a> |

| Data augmentation | Average pooling |
| --- | --- |
| <a href="images/augmented_kernels.png"><img src="images/augmented_kernels.png" width="720" alt="Augmented kernels"></a> | <a href="images/average_pool_kernels.png"><img src="images/average_pool_kernels.png" width="720" alt="Average pooling kernels"></a> |

The baseline and extended runs reached their minimum validation loss at the same epoch and had identical metrics through epoch 20. If both plots use the best checkpoint, they show the same point in training. Comparing the effects of another 20 epochs would require the last checkpoint from each run.

</details>

## Classification errors

I used the confusion matrix to examine which pairs of classes the model confused and individual errors to inspect what the classifier actually saw at 32 × 32 pixels.

| Baseline validation set | Final test set |
| --- | --- |
| ![Baseline validation confusion matrix](images/baseline_validation_confusion_matrix.png) | ![Final CIFAR-10 test confusion matrix](images/final_test_confusion_matrix.png) |

*The two matrices summarize different splits. All percentages in the training comparison above refer to validation data.*

<a href="images/misclassified_images.png"><img src="images/misclassified_images.png" width="720" alt="Examples of misclassified CIFAR-10 images"></a>

For a pair like cats and dogs, I’m interested in both directions of the error. A cat classified as a dog lowers recall for cats and precision for dogs. To calculate cat recall, I would divide correct cat predictions by the number of actual cats. For dog precision, the denominator is every image predicted to be a dog.

## Predictions on my own photos

I suspected that CIFAR-10 images might share characteristics that made them easier for the model to recognize than pictures from my own collection. I tried eight photos and video frames, then classified a second crop of one photo. The most informative comparison came from the same pickup truck.

| Original frame | Cropped frame |
| --- | --- |
| <a href="images/IMG_2047.JPG"><img src="images/IMG_2047.JPG" width="360" alt="Pickup occupying about one twentieth of the frame, off center"></a> | <a href="images/IMG_2047%20%28cropped%29.JPG"><img src="images/IMG_2047%20%28cropped%29.JPG" width="360" alt="The same pickup filling most of the cropped frame"></a> |
| Airplane 92.31% · Truck 6.91% · Ship 0.49% | Automobile 43.61% · Airplane 27.78% · Truck 24.21% |

The pickup was off center and occupied about one twentieth of the frame. If I reduce the entire image to 32 × 32 pixels, that leaves roughly 51 pixels of area for the pickup. Even in that view, the model ranked truck second. After cropping, the two labels I considered reasonable for a pickup, automobile and truck, accounted for 67.82% of the probability.

The crop increased the truck score by 17.30 percentage points and reduced the airplane score by 64.53 points. It also changed the pickup’s position and removed much of the background. I’d have to vary those independently to determine which change mattered most.

### Vehicle outlines

| Airplane | Ship |
| --- | --- |
| <a href="images/IMG_2684.JPG"><img src="images/IMG_2684.JPG" width="360" alt="Airplane from my photo collection"></a> | <a href="images/IMG_6749.JPG"><img src="images/IMG_6749.JPG" width="360" alt="Ship from my photo collection"></a> |
| Airplane 91.35% · Ship 5.10% · Automobile 3.00% | Ship 99.88% · Airplane 0.07% · Truck 0.04% |

I wondered whether the long edges and relatively rigid outlines of vehicles survive downsampling better than the contours of animals in different poses. All four vehicle inputs received a vehicle label, even when the model called the pickup an airplane. The two views of the pickup also suggest a competing explanation. Subject size and framing may account for a substantial part of the apparent difference.

### Birds and background contrast

| Bird (California scrub jay) | Bird |
| --- | --- |
| <a href="images/IMG_3068.jpg"><img src="images/IMG_3068.jpg" width="360" alt="California scrub jay against gray cement"></a> | <a href="images/IMG_0991.JPG"><img src="images/IMG_0991.JPG" width="360" alt="Second bird photograph"></a> |
| Deer 66.24% · Airplane 26.87% · Bird 6.16% | Bird 51.29% · Frog 14.34% · Deer 14.20% |

The gray cement behind the scrub jay blended with its underside. Several birds I saw among the strongest filter responses stood out more distinctly from their backgrounds. I wondered how much of the jay’s outline remained after resizing. Those examples were selected for their strong responses, so they can’t tell me how typical that contrast is across CIFAR-10.

### Cats, dogs, and similar body shapes

| Cat | Dog | Cat |
| --- | --- | --- |
| <a href="images/IMG_2453%20%28still%20frame%29.png"><img src="images/IMG_2453%20%28still%20frame%29.png" width="230" alt="First cat video frame"></a> | <a href="images/IMG_3093%20%28still%20frame%29.jpg"><img src="images/IMG_3093%20%28still%20frame%29.jpg" width="230" alt="Dog video frame"></a> | <a href="images/IMG_3094%20%28still%20frame%29.jpg"><img src="images/IMG_3094%20%28still%20frame%29.jpg" width="230" alt="Second cat video frame"></a> |
| Dog 53.26% · Cat 20.59% · Bird 13.73% | Dog 41.67% · Bird 34.76% · Frog 13.83% | Cat 44.14% · Dog 42.98% · Deer 4.21% |

I suspected that the similar body plans of cats and dogs made them easier to confuse. At this resolution, the outline of a four-legged animal may remain visible while details of its muzzle, ears, and coat become difficult to distinguish. The second cat was classified correctly by only **1.16 percentage points** over dog. On the other hand, the runner-up for the dog was bird. Morphology alone seems unlikely to explain all three rankings.

### What I could conclude from nine predictions

Counting either automobile or truck as acceptable for the pickup, the top prediction matched **3 of 4 vehicle inputs** and **3 of 5 animal inputs**. Requiring the label *truck* reduces the vehicle count to **2 of 4**. Two inputs came from the same photograph, and I selected the examples myself. The apparent advantage for vehicles depends on the scoring rule and is too fragile to support a claim about class precision or recall.

I’d start a follow-up experiment with the original and cropped pickup, shown at the actual 32 × 32 input resolution. I’d then compare several vehicles and animals at matched subject sizes, varying position and background contrast separately. For cats and dogs, I’d check how often each is mistaken for the other across the full test set and inspect the mistakes by pose. That would help distinguish a recurring class confusion from an unusual frame.

## GPU throughput

I ran [benchmark.py](benchmark.py) twice on a MacBook Pro with an M1 Max and 64 GB of unified memory using PyTorch’s MPS backend. The plot shows the second run, with no external monitors connected.

<a href="images/cnn_throughput_m1_max.webp"><img src="images/CNN Training Throughput - M1 Max.png" width="640" alt="M1 Max CNN training throughput rises from 7,682 to 15,938 images per second as batch size increases from 32 to 512."></a>

**Batch size 512 was the fastest I tested in both runs.** In the second run, doubling the batch size from 32 to 64 increased throughput by 36.5%. Doubling it from 256 to 512 added only 7.0%.

| Batch size | First run (images/s) | Second run (images/s) | Change | Second run (s) | Second run driver memory (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 5,306 | 7,682 | +44.8% | 5.86 | 60.78 |
| 64 | 8,201 | 10,487 | +27.9% | 4.29 | 92.78 |
| 128 | 11,043 | 13,059 | +18.3% | 3.45 | 1,084.78 |
| 256 | 12,190 | 14,900 | +22.2% | 3.02 | 1,084.78 |
| 512 | 13,073 | 15,938 | +21.9% | 2.82 | 1,084.78 |

Throughput improved at every batch size. At 512, it rose from 13,073 to 15,938 images per second. I suspect disconnecting the external monitors may have contributed. I’d need to repeat the benchmark with the displays connected and disconnected, alternating the order and keeping power settings and background activity consistent, to estimate the effect.

The driver memory readings are snapshots. Peak usage may have been higher.

In a separate 20-epoch training comparison, batch size 32 took roughly twice as long per epoch as 128 and yielded similar validation accuracy (73.24% versus 72.98%). I didn’t measure validation accuracy at 512, so the throughput benchmark alone doesn’t tell me which batch size produced the best classifier.

## Reproducing the runs

From `04-vision/`, use a Python environment with PyTorch, torchvision, NumPy, Pillow, and Matplotlib. Run [dataset.py](dataset.py) first to download CIFAR-10. The exploration and filter scripts expect a local copy.

```bash
python3 dataset.py
python3 explore_dataset.py
python3 convolution_examples.py filters
python3 convolution_examples.py verify
python3 convolution_examples.py verify --randomx
python3 convolution_examples.py shapes
python3 convolution_examples.py gradients
python3 classification_examples.py softmax
python3 classification_examples.py compare
```

For the CNN runs, use the baseline architecture in [train.py](train.py) and enable augmentation only for the second 20-epoch run.

```bash
python3 train.py --sanity-check
python3 train.py --epochs 20 --batch-size 128 --name baseline
python3 train.py --epochs 20 --batch-size 128 --augment --name augmented
python3 train.py --epochs 40 --name baseline_long
python3 train.py --epochs 20 --batch-size 32 --name batch_32_test
python3 benchmark.py
```

The dense and average-pooling experiments require changing the architecture. The `--name` argument labels the run. For the dense experiment, use a fully connected classifier on flattened images. For average pooling, replace the baseline’s max-pooling layers with average pooling of the same size and stride.

With the trained checkpoint available to [predict.py](predict.py), run the crop comparison from the same directory.

```bash
python3 predict.py images/IMG_2047.JPG
python3 predict.py "images/IMG_2047 (cropped).JPG"
```

## Authorship and AI assistance

I worked through the convolution and classification exercises, trained and compared the models, identified the feature-map display limit, and tested the classifier. ChatGPT supplied instructional code, helped debug the visualizations, and drafted this README.

[Previous lab — PyTorch and GPU acceleration](../03-pytorch/README.md) · [Curriculum](../README.md)
