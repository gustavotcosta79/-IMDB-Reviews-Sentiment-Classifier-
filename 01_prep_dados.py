import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import time

start_time = time.time()

df = pd.read_csv("IMDB Dataset.csv")

pd.set_option('display.width', None)
pd.set_option('display.max_columns', None)

print ("Dimensões do Dataset: ", df.shape)
print ("\nPrimeiras instâncias: \n", df.head())
print ("\nValores nulos: \n", df.isnull().sum())

print ("\n",df['sentiment'].value_counts(normalize=True))

df['target'] = df['sentiment'].map({'positive' : 1, 'negative' : 0})

nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

stopwords_base = set (stopwords.words('english'))
palavras_nao_remover = {'not', 'no', 'nor', 'but', 'against', 'very'}
words_costumizadas_remover = stopwords_base - palavras_nao_remover

lemmatizer = WordNetLemmatizer()

def limpar_texto (texto):

    texto = re.sub(r'<.*?>', ' ',texto)
    texto = re.sub(r'[^A-Za-z]', ' ',texto)

    texto = texto.lower()

    tokens = texto.split()

    clear_tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in words_costumizadas_remover]

    return ' '.join(clear_tokens)

df['review_limpa'] = df['review'].apply(limpar_texto)

# Guardar os dados limpos
df_final = df[['review_limpa', 'target']]
df_final.to_pickle("imdb_limpo_lemma.pkl")

end_time = time.time()

print(f"\nDados guardados em 'imdb_limpo_lemma.pkl'")
print(f"Tempo total de execução: {round((end_time - start_time) / 60, 2)} minutos.")

