# Online Shopping Intent

Predict whether an e-commerce session ends in a purchase. The project compares logistic regression, a decision tree, a random forest and small PyTorch neural networks. The Python scripts also generate exploratory plots and confusion matrices.

## Reproduce the experiments

Use Python 3.13 or a compatible environment with PyTorch. From this directory:

```sh
python -m pip install -r requirements.txt
python main.py --data path/to/online_shoppers_intention.csv --out runs/uci
```

Download the CSV from the dataset page below. The program accepts the original UCI CSV and variants with an extra `SessionID` column. A run writes to the selected output directory. The [example outputs](results/uci/) were generated from the 12,330 sessions in the original UCI CSV.

## Evaluation

The pipeline fits one-hot encoding and scaling on training data. Splits are stratified. Model selection uses validation F1 or cross-validation as specified in the experiment. The four logistic-regression split-ratio experiments can have different test partitions. The tree, forest and neural-network comparisons use a common 70/15/15 partition.

Accuracy alone can hide poor detection of purchases. In the example UCI run the decision tree achieved **89.7% test accuracy**, **0.644 F1** and **60.5% recall**. The model uses session-level features including PageValues, whose availability should be checked for any earlier prediction point. [Model comparison](results/uci/04_bonusy/porovnanie_modelov.csv)

![Confusion matrices for the baseline](results/uci/01_jednoduchy_model/konfuzne_matice.png)

Dataset attribution: C. O. Sakar and Y. Kastro (2018), Online Shoppers Purchasing Intention Dataset, UCI Machine Learning Repository, CC BY 4.0. [Dataset and licence](https://doi.org/10.24432/C5F88Q)
