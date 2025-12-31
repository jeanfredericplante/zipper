import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score

def select_train_test_batches(size_per_batch, label="walking", percent=0.2):
    target = label
    percent_test = percent

    # Sort to ensure reproducibility
    size_per_batch = size_per_batch.reset_index().set_index([target,'batch']).sort_index()

    # Calculate target length for each class
    target_per_class = size_per_batch.groupby(target).sum() * percent_test

    test_batches = []

    # Sample for class 0
    if 0 in target_per_class.index:
        target_length = 0
        target_len_class = target_per_class.loc[0].length
        while target_length < target_len_class:
            # Note: Using sample on dataframe xs slice might be tricky if empty.
            # Assuming size_per_batch has content.
            try:
                sample_batch = size_per_batch.xs(0).sample()
                target_length += sample_batch.length.values[0]
                test_batches.append(sample_batch.index.values[0])
            except ValueError:
                break

    # Sample for class 1
    if 1 in target_per_class.index:
        target_length = 0
        target_len_class = target_per_class.loc[1].length
        while target_length < target_len_class:
            try:
                sample_batch = size_per_batch.xs(1).sample()
                target_length += sample_batch.length.values[0]
                test_batches.append(sample_batch.index.values[0])
            except ValueError:
                break

    train_batches = size_per_batch.index.get_level_values('batch').unique().values
    train_batches = list(set(train_batches) - set(test_batches))
    print(f"train batch:{train_batches}, test batches {test_batches}")
    return train_batches, test_batches

def get_precision_recall(X, y, m):
    # m is model with predict method
    return precision_score(y, m.predict(X)), recall_score(y, m.predict(X))

def plot_confusion_matrix(Y_true, Y_pred, label="walking", ax=None):
    cm = confusion_matrix(Y_true, Y_pred)
    prec = precision_score(Y_true, Y_pred)
    rec = recall_score(Y_true, Y_pred)

    if label == "walking":
        labels = ["still", "walking"]
    else:
        labels = ["close", "open"]

    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    if ax is None:
        fig, ax = plt.subplots()

    sns.heatmap(cm_df, annot=True, ax=ax)
    ax.set_title(f'Confusion Matrix, prec {prec:.2f} - recall {rec:.2f}')
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    return ax
