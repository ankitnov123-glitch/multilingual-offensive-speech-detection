# Offensive Speech Detection: Naive Bayes, Bag-of-Words vs TF-IDF (English) and Hindi via dictionary translation

Classical NLP baselines for offensive language detection. An English experiment compares Bag-of-Words and TF-IDF with Multinomial Naive Bayes. A Hindi extension translates text to English with an offline dictionary and classifies it.

## Data
- English: Davidson et al. (2017), ~24.8K tweets, loaded from the original repo. Hate speech and offensive language are merged into one "offensive" class (20,620 tweets) vs "neither" (4,163).
- Hindi: `train_hindi_mod.csv` (Hindi text for testing).
- Dictionary: `hindi_english_mod2.csv` (32,680 unique Hindi words, from bdrillard/english-hindi-dictionary).
- `bad_words.csv`: manually curated list of abusive words.

## Method
- English: lowercase, remove links, mentions and non-letters, English stop-word removal, 80/20 stratified split (random_state=42), Multinomial Naive Bayes with BoW or TF-IDF features.
- Hindi: word-by-word dictionary translation to English, text preprocessing (stop words, stemming, lemmatisation), Naive Bayes classifier.

## Results
| Setup | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| English, BoW + NB | 0.930 | 0.935 | 0.984 | 0.959 |
| English, TF-IDF + NB | 0.862 | 0.859 | 0.998 | 0.923 |
| Hindi (translated), BoW + NB | 0.827 | 0.659 | 0.536 | 0.591 |

Metrics are for the "offensive" class. Majority-class baseline accuracy on the English split is about 0.83, so the gains are real but smaller than the raw accuracy suggests.

Confusion matrices (English, rows = true, columns = predicted: neither, offensive):
- BoW: [[551, 282], [66, 4058]]
- TF-IDF: [[157, 676], [7, 4117]]

## Limitations
- The English data is heavily imbalanced, and TF-IDF predicts "offensive" for most tweets (low specificity).
- Hindi performance is much lower: dictionary translation is word-by-word and loses context, and code-mixed text is not handled.
- No transformer baseline yet.

## How to run
Open `hate_speech_final.ipynb` in Google Colab (use the Open in Colab badge in the notebook), download the three CSV files from this repo, and run all cells.

## Credits
- Developed by Ankit Kumar together with Aman. Original repository: [PASTE AMAN'S REPO LINK HERE]
- Datasets: Davidson et al. (2017), bdrillard/english-hindi-dictionary.
