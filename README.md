# 🍿 IMDB Reviews Sentiment Classifier

## 📌 About the Project
Classifying long-form text presents unique challenges, especially in movie reviews where users mix plot summaries with sarcasm and emotional opinions. This project builds a robust Natural Language Processing (NLP) pipeline to classify IMDB reviews as Positive or Negative, focusing heavily on text standardization and hyperparameter tuning.

## 🛠️ Project Architecture & MLOps
The project is modularized into data preparation and model training workflows:

* **`01_prep_dados.py` (Text Engineering):** * **Noise Reduction:** Uses Regular Expressions (Regex) to strip HTML tags (`<br />`) and non-alphabetical characters.
  * **Context-Aware Stopwords:** Customizes the NLTK stopword list to explicitly **preserve negations** (`not`, `no`, `nor`, `but`, `against`). Removing these would flip the mathematical sentiment of sentences like "not good".
  * **Lemmatization:** Applies `WordNetLemmatizer` to reduce words to their base form.
* **`02_treino_pipeline.py` (Model Optimization):** * Encapsulates the `TfidfVectorizer` and the classifier inside a Scikit-Learn `Pipeline` to prevent data leakage.
  * Employs `GridSearchCV` to pit a `MultinomialNB` (Naive Bayes) against a `LogisticRegression`, while dynamically tuning `min_df`, `ngram_range` (unigrams vs. bigrams), and regularization parameters (`C` and `alpha`).
* **`imdb_tradicional.py` (Exploratory & Mathematical Proof):** An exploratory script that proves mathematically how Lemmatization rescues valuable features. By consolidating plurals and singulars (e.g., "reviewers" and "reviewer"), words that would normally be discarded by the TF-IDF `min_df` threshold gain enough frequency to be retained by the model.

## 🧠 Technologies Used
* **Data Engineering:** Pandas, Regular Expressions (Regex).
* **NLP:** NLTK (Stopwords, WordNetLemmatizer).
* **Machine Learning:** Scikit-Learn (Pipelines, TF-IDF, Naive Bayes, Logistic Regression, GridSearchCV).

## 📊 Key Learnings & Results
* **The Math Behind Lemmatization:** Demonstrated that lemmatization doesn't just "clean" text; it directly increases the number of valid mathematical features passing through the TF-IDF frequency filters.
* **Algorithm Comparison:** Showcased how Logistic Regression handles complex unigram/bigram matrices compared to probabilistic models like Naive Bayes.

## 🚀 How to Run
1. Clone the repository.
2. Install dependencies: `pip install pandas scikit-learn nltk`
3. Execute the pipeline sequentially:
   * `python 01_prep_dados.py`
   * `python 02_treino_pipeline.py`
