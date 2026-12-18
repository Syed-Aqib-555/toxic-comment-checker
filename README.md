# Toxic Comment Checker

[**Open the live checker**](https://syed-aqib-555.github.io/toxic-comment-checker/) · [Train in Google Colab](https://colab.research.google.com/github/Syed-Aqib-555/toxic-comment-checker/blob/main/Toxic-Comment-Checker.ipynb) · [Sample CSV](examples/bulk-input.csv)

Check an English comment or a CSV of comments for possible toxicity. The app highlights phrases, suggests a calmer reply when appropriate and lets you export the results. It runs in the browser with a trained TF-IDF and Logistic Regression model.

[![A sample comment scored at 72.32%, with two highlighted phrases and a suggested reply](docs/checker.png)](https://syed-aqib-555.github.io/toxic-comment-checker/)

## Try it

1. Open the [web app](https://syed-aqib-555.github.io/toxic-comment-checker/) or download the repository, extract it and open `index.html` locally. No server or API key is required.
2. Enter an English comment and select **Check toxicity**. The opening example is a preview. Running a check adds it to the session history.
3. For a batch, open **Bulk CSV**, select a UTF-8 file such as [bulk-input.csv](examples/bulk-input.csv), choose the text column and select **Analyze CSV**. Compare it with the [expected report](examples/bulk-results.csv).
4. Use **Dashboard & history** to review the session. Download a CSV report before reloading the page or changing models.

The static app processes comments and uploaded CSVs in your browser. Exported reports include the original comments. Avoid publishing reports that contain private information. Training files uploaded in Colab go to its Python runtime.

## Reproduce the model

Run the single cell in the [portable notebook](Toxic-Comment-Checker.ipynb) with **YouToxic English** selected. The notebook includes the dataset and the training vocabulary. Select **Open in new tab** to use the trained checker or **Download HTML** to export a standalone build.

For custom training, select **Upload training CSV**. Include `Text` and `IsToxic` columns with at least five positive and five negative examples. For unlabeled comments, use **Bulk CSV** in the app. The [original Python cell](src/PROJECT_.py) is also available for review.

## Evaluation

The notebook fits word unigrams and bigrams on 800 training comments and evaluates all three classifiers on the same 200 held-out comments. The stratified split uses seed 42. Precision, recall and F1 below refer to the toxic class.

| Model | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression (in use) | 71.0% | 78.3% | 51.1% | 61.8% |
| Multinomial Naive Bayes | 67.5% | 72.1% | 47.8% | 57.5% |
| Linear SVM | 70.0% | 70.5% | 59.8% | 64.7% |

Logistic Regression found 47 of 92 toxic examples and raised 13 false alarms. The browser displays **Unscored** when no vocabulary terms match. The score estimates the model’s prediction. It does not measure the severity of a comment. Read the surrounding conversation before acting on a flag. In particular, the model can miss negation and misinterpret quoted speech.

## Checks and deployment

Run `node --test tests/checker.test.cjs` with Node.js 20 or later to test scoring, CSV handling and model validation without installing dependencies. GitHub Pages serves the static app from the root of `main`. To deploy a retrained model, inspect the exported HTML, replace `index.html`, update the example results and run the tests before pushing.

## Dataset credit

Philipp Kogelnik and Roman Kern (2019). [YouToxic English, version 1.0.0](https://doi.org/10.5281/zenodo.2586669). Zenodo. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [original CSV](data/youtoxic_english_1000.csv) is unchanged and contains 1,000 labeled YouTube comments. Some entries contain offensive language. The dataset license applies to the dataset.
