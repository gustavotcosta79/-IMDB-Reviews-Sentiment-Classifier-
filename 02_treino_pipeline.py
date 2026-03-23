import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.linear_model import LogisticRegression
import time

start_time = time.time()

df = pd.read_pickle("imdb_limpo_lemma.pkl")
print (df.head())
X = df['review_limpa']
y = df['target'].copy()

X_train, X_test , y_train, y_test = train_test_split (X,y,test_size=0.2,random_state=42,stratify=y)

pipeline_nb = Pipeline ([
    ('tradutor_tfidf', TfidfVectorizer()),
    ('model', MultinomialNB())
])

param_grid_search = [
    {
        'model' : [MultinomialNB()],
        'tradutor_tfidf__min_df' : [10,20],
        'tradutor_tfidf__ngram_range' : [(1,1),(1,2)],
        'model__alpha': [0.5, 1.0]
    },
    {
        'model' : [LogisticRegression()],
        'tradutor_tfidf__min_df': [10, 20],
        'tradutor_tfidf__ngram_range': [(1, 1), (1, 2)],
        'model__C' : [1.0,5.0,10.0]

    }
]

grid_search_model = GridSearchCV (pipeline_nb,param_grid=param_grid_search,cv=3,n_jobs=-1,verbose=2)

grid_search_model.fit (X_train,y_train)

print ("\nA melhor combinação de parâmetros para a Grid Search foi: ", grid_search_model.best_params_)

best_grid_search = grid_search_model.best_estimator_

y_pred = best_grid_search.predict(X_test)

print ("\nClassification Report: \n", classification_report(y_test,y_pred))
print ("\nMatriz Confusão:\n",confusion_matrix(y_test,y_pred))

end_time = time.time()
print(f"\nTempo total de treino e otimização: {round((end_time - start_time) / 60,2)} minutos")