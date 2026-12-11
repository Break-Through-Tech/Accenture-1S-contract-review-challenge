# Class Imbalance Mitigation

## 1. Objective

This experiment investigates two approaches to addressing class imbalance in the LegalBERT multilabel classification model:

- Category-specific positive loss weighting.
- Negative chunk downsampling.

The goal is to improve the detection of underrepresented contract clauses while preserving the existing model architecture, preprocessing pipeline, and dataset splits.

Related issues: #9 and #18.

## 2. Methodology

### Negative downsampling

A target-positive chunk contains at least one of the ten categories predicted by our classifier. Chunks without any of these categories are treated as target-negative.

The `sample_target_negatives()` function preserves all target-positive chunks and randomly samples negative chunks to achieve a maximum negative-to-positive ratio of 3:1.

Sampling is applied exclusively to the training set using a fixed random seed of 42.

| Metric | Before sampling | After sampling |
|---|---:|---:|
| Positive chunks | 1,870 | 1,870 |
| Negative chunks | 10,051 | 5,610 |
| Total chunks | 11,921 | 7,480 |
| Negative-to-positive ratio | 5.37:1 | 3:1 |
| Positive representation | 15.69% | 25.00% |

Downsampling reduced the training dataset size by 37.25% while preserving all target-positive chunks.

### Class weighting

Positive weights are calculated independently for each target category:

`pos_weight = negative_count / positive_count`

Weights are clipped to the range [1, 100] to limit excessively large values. Categories without positive training examples receive a default weight of 1.

Weights are calculated after downsampling using the training data only.

A custom `WeightedTrainer` extends the Hugging Face Trainer and applies these weights through PyTorch's `BCEWithLogitsLoss`.

## 3. Implementation

| File | Description |
|---|---|
| `src/class_weights.py` | Positive weight calculation and target-specific negative sampling |
| `tests/test_class_weights.py` | Unit tests for weighting and sampling |
| `notebooks/class_imbalance_analysis.ipynb` | Initial class imbalance analysis |
| `notebooks/train_encoder_weighted.ipynb` | Weighted LegalBERT implementation and smoke testing |
| `notebooks/LegalBERT_Class_Imbalance_Experiments.ipynb` | GPU training and experimental evaluation |
| `results/class_imbalance/` | Evaluation metrics, class weight statistics and figures |

The original training notebook and existing model checkpoints remain unchanged.

## 4. Experimental Setup

Two models were trained from the same pretrained LegalBERT checkpoint, `nlpaueb/bert-base-uncased-contracts`.

- Experiment A: control model without class weighting or downsampling.
- Experiment D: combined class weighting and negative downsampling.

Both experiments used the same ten target categories, preprocessing strategy and contract-level dataset splits.

| Parameter | Value |
|---|---|
| Training contracts | 326 |
| Validation contracts | 82 |
| Held-out test contracts | 102 |
| Validation chunks | 2,386 |
| Epochs | 3 |
| Batch size | 4 |
| Learning rate | 2e-5 |
| Weight decay | 0.01 |
| Random seed | 42 |
| GPU | NVIDIA Tesla T4 |
| Mixed precision | FP16 |
| Checkpoint selection | Validation macro F1 |

The validation and test datasets were not rebalanced. All experimental metrics reported below are based on validation data.

## 5. Results

### Default classification threshold (0.5)

| Metric | Control | Combined |
|---|---:|---:|
| Chunk macro F1 | 0.7194 | 0.6930 |
| Chunk micro F1 | 0.7763 | 0.7454 |
| Macro precision | 0.7665 | 0.6441 |
| Macro recall | 0.6876 | 0.7696 |
| False alarm rate | 0.0274 | 0.0538 |
| Contract macro F1 | 0.8202 | 0.7974 |
| Contract micro F1 | 0.8827 | 0.8584 |
| Contract macro recall | 0.7898 | 0.8678 |
| Optimizer steps | 8,943 | 5,610 |
| Recorded training duration | 20m 26s | 12m 52s |

The combined approach increased macro recall at both the chunk and contract levels. However, precision and F1 decreased.

The combined model also completed training approximately 37% faster in these runs, consistent with the reduction in training examples and optimizer steps.

### Per-category performance

Recall improved for nine of the ten categories at the default threshold.

Non-compete showed the largest recall improvement, increasing from approximately 48.6% to 70.3%, with F1 increasing from 0.571 to 0.675.

Liquidated Damages recall increased from 50% to 62.5%. However, precision decreased from 44.4% to 23.8%. This category had only eight positive validation chunks, limiting the strength of conclusions.

![Per-category recall comparison](../results/class_imbalance/per_category_recall.png)

### False alarms

Among 1,969 validation chunks without fully labeled target categories:

- The control model incorrectly flagged 54 chunks.
- The combined model incorrectly flagged 106 chunks.

This increased the false alarm rate from 2.74% to 5.38%, demonstrating the precision-recall trade-off introduced by class imbalance mitigation.

### Threshold sensitivity

Global classification thresholds between 0.10 and 0.95 were evaluated for both models using saved validation predictions.

| Metric | Control | Combined |
|---|---:|---:|
| Best evaluated threshold | 0.25 | 0.95 |
| Chunk macro F1 | 0.7330 | 0.7088 |
| Chunk micro F1 | 0.7804 | 0.7671 |
| Macro precision | 0.7157 | 0.7849 |
| Macro recall | 0.7574 | 0.6617 |
| False alarm rate | 0.0371 | 0.0340 |
| Contract macro F1 | 0.8278 | 0.8091 |
| Contract macro recall | 0.8516 | 0.7632 |

![Threshold sensitivity analysis](../results/class_imbalance/threshold_analysis.png)

Threshold adjustment improved macro F1 for both models. The combined model benefited from a substantially higher threshold, but the control model retained higher validation macro F1.

The combined model's best evaluated threshold was at the upper boundary of the search range, so further threshold exploration may be useful.

## 6. Testing

Six unit tests passed in both the local development environment and Google Colab.

The tests cover:

- Positive class weight calculation.
- Categories without positive examples.
- Negative sampling ratio.
- Preservation of positive examples.
- Reproducible sampling.
- Treatment of non-target categories and weight clipping.

Additional integration checks verified dataset separation by contract title, preservation of per-category positive counts, alignment of class weights with model labels, finite weighted loss, successful training and valid prediction dimensions.

A two-step LegalBERT smoke test completed successfully before full GPU training.

## 7. Limitations

- Experiments were conducted with a single random seed.
- Class weighting and downsampling were evaluated together. Their individual effects have not yet been isolated.
- Both models were trained for three epochs, but downsampling resulted in fewer optimizer updates.
- Thresholds and checkpoints were selected using validation data. No final evaluation of the experimental model has been performed on the held-out test set.
- Contract-level ground truth was constructed by aggregating chunk labels, which may exclude annotations not fully captured by chunking.
- The existing preprocessing convention was preserved, including the treatment of partially captured clauses.
- The control model's recorded training evaluation metrics differ slightly from metrics recalculated using saved predictions. The cause has not been established. The final comparison uses saved-prediction metrics consistently.

## 8. Conclusion and Recommendations

Class weighting combined with negative downsampling successfully reduced training imbalance and improved recall across most categories. It also reduced training time in the recorded experiments.

However, the increased recall came at the cost of lower precision, more false alarms and lower macro F1 at the default threshold. Threshold adjustment improved performance, but the combined approach did not outperform the control model in validation macro F1.

Based on these results, the existing model should remain unchanged. Class imbalance mitigation is provided as an optional training strategy for further experimentation.

Potential next steps include:

- Evaluating class weighting and downsampling independently.
- Exploring smaller or smoothed positive weights.
- Tuning category-specific prediction thresholds.
- Repeating experiments across multiple random seeds.
- Evaluating the selected configuration on the untouched test set.