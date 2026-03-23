import pandas as pd
import nltk
from nltk.corpus import stopwords
import matplotlib.pyplot as plt
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix
from nltk.stem import WordNetLemmatizer

df = pd.read_csv("IMDB Dataset.csv")

# EDA (explorar os dados

pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

print ("Dimensões do Dataset: ", df.shape)
print ("\nPrimeiras instâncias: \n", df.head())

print ("\nValores nulos: \n", df.isnull().sum())

print ("\n",df['sentiment'].value_counts(normalize=True) * 100)

# STOP WORDS

nltk.download('stopwords', quiet=True)

stop_words_base = set(stopwords.words('english'))

palavras_a_nao_remover = {'not', 'no', 'nor','but', 'against','very'}

words_costumizadas = stop_words_base - palavras_a_nao_remover

print (f"Stop Words base do NLKT: {len(stop_words_base)} palavras")
print (f"Stop Costumizadas: {len(words_costumizadas)} palavras")

# LIMPEZA DE TEXTO

def limpar_texto (texto):
    # remover tags HTML
    texto = re.sub(r'<.*?>', ' ', texto)

    # Manter as letras e remover pontuação e números
    texto = re.sub(r'[^a-zA-Z]', ' ',texto)

    texto = texto.lower()

    # Tokenização e remoção das stop words
    tokens = texto.split()
    clean_tokens = [token for token in tokens if token not in words_costumizadas]

    return ' '.join(clean_tokens)

df['review_limpa'] = df['review'].apply(limpar_texto)
print ("\nLimpeza concluída.")
print (f"Review antes da limpeza: \n", df['review'].head())
print (f"Review depois da limpeza: \n", df['review_limpa'].head())

# FEATURE ENGINEERING (transformar a feature target (sentiment) em 0 ou 1 (0 = negative, 1 = positive)

df['target'] = df['sentiment'].map({'positive' : 1, 'negative' : 0})

# INICIALIZAR TF-IDF
tfidf = TfidfVectorizer (ngram_range=(1,2), min_df=10)

X_tfidf = tfidf.fit_transform(df['review_limpa'])
y = df['target']

print (f"O TF-IDF conseguiu descobrir {X_tfidf.shape[1]} features úteis.")

features = tfidf.get_feature_names_out()
print (features[0:21])

# MODELO BASELINE MULTINOMIAL NAIVE BAYES

X_train, X_test, y_train, y_test = train_test_split (X_tfidf,y,test_size=0.2,random_state=42, stratify=y)

modelo_nb_base = MultinomialNB()

modelo_nb_base.fit(X_train,y_train)

y_pred_nb_base = modelo_nb_base.predict(X_test)

print ("\nClassification report: \n}", classification_report(y_test,y_pred_nb_base))
print ("\nMatriz de confusão: \n", confusion_matrix(y_test,y_pred_nb_base))

# Melhorar a limpeza de texto, como podemos observar no output das primeiras 20 features, temos
# 'abandon' 'abandoned' 'abandoned building' 'abandoning' 'abandonment' 'abandons'
# palavras que têm todas o mesmo significado, porém o modelo trata as palavras como se tivessem significados
# totalmente diferentes, para isto vou recorrer à lemmatization, que basicamente usa um dicionário real
# para descobrir a raiz da palavra (sabe que abandoned e abandoning vem de abandon)

nltk.download('wordnet',quiet=True)
lemmatizer = WordNetLemmatizer()

def limpar_texto_v2 (texto):
    texto = re.sub(r'<.*?>', ' ', texto)
    texto = re.sub(r'[^A-Za-z]', ' ', texto)

    texto = texto.lower()
    tokens = texto.split()
    clean_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in words_costumizadas]

    return ' '.join(clean_tokens)

df['review_limpa_lemma'] = df['review'].apply(limpar_texto_v2)
print (f"\nReview depois da limpeza: Shape({df['review_limpa'].shape})\n", df['review_limpa'].head())
print (f"Review depois da limpeza (COM LEMMATIZER): Shape({df['review_limpa_lemma'].shape})\n", df['review_limpa_lemma'].head())

# INICIALIZAR TF-IDF E MODELO BASELINE MULTINOMIAL NAIVE BAYES

tfidf_lemma = TfidfVectorizer(ngram_range=(1,2),min_df=10)
X_tfidf_lemma = tfidf_lemma.fit_transform(df['review_limpa_lemma'])
y_lemma = df['target']

print (f"\nO TF-IDF descobriu {X_tfidf_lemma.shape[1]} features úteis.")

features_lemma = tfidf_lemma.get_feature_names_out()
print (features_lemma[0:21])

# Isto é um fenómeno lindo de Machine Learning! Como é que agrupar palavras faz o número de colunas aumentar de 82.725 para 83.840?
# Lembra-te do nosso segurança da discoteca (min_df=10).
# Imagina duas palavras raras no dataset:
# "reviewers" (plural) aparecia 6 vezes. (O segurança deitou ao lixo).
# "reviewer" (singular) aparecia 7 vezes. (O segurança deitou ao lixo).
# O que o teu Lemmatizer fez foi transformar os 6 "reviewers" em "reviewer".
# De repente, a palavra "reviewer" passou a aparecer 13 vezes (6+7)!
# Como 13 é maior que 10, o segurança deixou-a entrar!
# Ou seja, o teu Lemmatizer não engordou a matriz com lixo. Ele resgatou milhares de features altamente válidas que antes
# estavam a ser deitadas ao lixo por estarem divididas entre singular e plural!

X_train,X_test,y_train,y_test = train_test_split (X_tfidf_lemma,y_lemma,test_size=0.2,stratify=y,random_state=42)
modelo_nb_lemma = MultinomialNB()
modelo_nb_lemma.fit(X_train,y_train)

y_pred_nb_lemma = modelo_nb_lemma.predict(X_test)
print ("\nClassification report COM LEMMA: \n}", classification_report(y_test,y_pred_nb_lemma))
print ("\nMatriz de confusão COM LEMMA: \n", confusion_matrix(y_test,y_pred_nb_lemma))