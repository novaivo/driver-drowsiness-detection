# Results and Discussion (for the project report)

## Experimental setup

Two eye-state classifiers were trained on the MRL Eye Dataset (84,898 infrared eye images from 37 subjects). The data was split **by subject** into training (≈70 %), validation (≈15 %) and test (≈15 %) sets, so no person appears in more than one split. This avoids optimistic results caused by the model recognising individuals instead of eye states. The test set contains **10,076 images** (4,936 closed, 5,140 open).

All images were converted to grayscale, resized to 64 × 64 pixels and normalised to [0, 1]. During training, random flips, small rotations, zoom, and brightness and contrast changes were applied. Both models were trained with the Adam optimiser, sparse categorical cross-entropy loss, class weights, early stopping (patience 4) and learning-rate reduction on plateau. Training ran on Google Colab with a T4 GPU and TensorFlow 2.21, with a fixed random seed (42).

- **Custom CNN:** three convolutional blocks (32, 64 and 128 filters; two 3 × 3 convolutions each with batch normalisation and ReLU, then max-pooling and dropout), global average pooling, a 128-unit dense layer and a 2-class softmax output. 304,546 parameters. Trained for 15 epochs.
- **MobileNetV2 (transfer learning):** an ImageNet-pre-trained MobileNetV2 (width multiplier 0.35) with the input upscaled to 96 × 96 and copied to three channels. The new classification head was trained first with the backbone frozen, then the top 30 backbone layers were fine-tuned at a lower learning rate. 412,770 parameters. Trained for 18 epochs in total.

The closed-eye class was treated as the positive class, because failing to detect a closed eye is the safety-critical error.

## Quantitative results

**Table 1. Test-set performance (subject-disjoint, n = 10,076).**

| Model | Accuracy | Precision (closed) | Recall (closed) | F1 (closed) | ROC-AUC | Parameters | TFLite size | CPU latency |
|---|---|---|---|---|---|---|---|---|
| Custom CNN | **98.63 %** | **98.06 %** | **99.17 %** | **98.61 %** | **0.9994** | 304,546 | 0.32 MB | 4.30 ms |
| MobileNetV2 | 94.09 % | 92.25 % | 96.01 % | 94.09 % | 0.9828 | 412,770 | 0.56 MB | 1.96 ms |

**Table 2. Test accuracy by capture condition.**

| Condition | Images | Custom CNN | MobileNetV2 |
|---|---|---|---|
| No glasses | 7,818 | 99.62 % | 98.57 % |
| Glasses | 2,258 | 95.22 % | 78.61 % |
| Bad lighting | 9,017 | 98.55 % | 93.62 % |
| Good lighting | 1,059 | 99.34 % | 98.11 % |
| No reflection | 8,807 | 98.99 % | 96.16 % |
| Small reflection | 898 | 99.00 % | 87.75 % |
| Big reflection | 371 | 89.22 % | 60.38 % |

Figures to include: `results/cnn/curves.png` (training and validation curves), `results/cnn/confusion_matrix.png`, `results/comparison.png` and `results/cnn/gradcam.png`.

## Discussion

**Model comparison.** The custom CNN beat MobileNetV2 on every quality metric: 4.5 points higher accuracy, with 26 % fewer parameters and a smaller file. A likely reason is the domain gap between ImageNet, which consists of colour photographs of everyday objects, and small grayscale infrared eye crops. A compact network trained from scratch can learn the relevant feature, the shape of the eyelid and the visibility of the iris, more directly. The MobileNetV2 training curves show a sharp improvement once fine-tuning began at epoch 14, and validation loss was still falling when training ended. More fine-tuning epochs would therefore probably reduce the gap. MobileNetV2 had lower single-image latency on the Colab CPU (1.96 ms vs 4.30 ms), but both are far below the roughly 33 ms available per frame at 30 fps, so speed is not a deciding factor.

**Safety-relevant performance.** The custom CNN reached a recall of 99.17 % for closed eyes, so fewer than 1 % of closed-eye images were missed. Its precision of 98.06 % means that false "closed" predictions are also rare. In the application these remaining errors are further filtered: an alarm requires the eyes to be classified as closed continuously for 1.5 seconds, so isolated wrong frames do not trigger warnings.

**Generalisation and over-fitting.** The final training and validation accuracies were close (≈98.8 % and ≈98.3 %), and test accuracy (98.63 %) matched validation accuracy. Since the test subjects were never seen during training, this indicates that the model generalises to new people rather than memorising the training set. A single validation spike at epoch 5 was recovered in the next epoch. This kind of fluctuation is common with batch normalisation and data augmentation early in training.

**Failure analysis.** Accuracy was lowest for images with glasses (95.22 %) and with large reflections (89.22 %). The Grad-CAM visualisations explain this. On correct predictions, the network's attention is concentrated on the eyelid and iris region. On most misclassified images, the attention is spread across bright glare spots on spectacle lenses, which hide the eye. This matches the per-condition results and identifies reflections as the main remaining weakness.

## Limitations

The MRL images were captured with infrared sensors, whereas the prototype uses an ordinary visible-light webcam. Grayscale conversion, contrast-limited histogram equalisation (CLAHE) and brightness/contrast augmentation reduce this domain gap but do not remove it, so live performance may be lower than the test-set figures. The alarm duration (1.5 s), the PERCLOS warning level (15 %) and the yawn thresholds are configurable project settings chosen through testing, not medically validated values.

## Future work

Possible improvements are: (1) longer fine-tuning, or a grayscale-native pre-trained backbone, for the transfer-learning model; (2) augmentation that simulates glare to reduce errors with glasses; (3) temporal models (for example, a CNN combined with an LSTM) that learn from sequences of eye states; (4) collecting a small labelled webcam dataset to fine-tune the model for visible-light images.
