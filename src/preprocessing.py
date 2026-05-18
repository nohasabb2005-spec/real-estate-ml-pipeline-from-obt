import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE
from src.extraction import extract_data


def clean_annee(df,annee_col):
    annee=2026
    # Remplacer les années trop grandes ou trop petites
    df.loc[df[annee_col] > annee,annee_col]=None
    df.loc[df[annee_col] < 1990,annee_col]=None
    #Remplacer les None par mediane
    df[annee_col]=df[annee_col].fillna(df[annee_col].median())
    return df
def clean_data(df):
    
    df = df.drop_duplicates()
    df = df.dropna(subset=["titre"])  

    # Remplissage simple des valeurs manquantes
    df = df.fillna(df.median(numeric_only=True))

    return df

def split_data(df, prix_col, test_size=0.2):
          #Separation des donnees 

          X=df.drop(columns=[prix_col])
          Y=df[prix_col]

          #Creation du jeux d'entrainemnet et du test

          X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=test_size,random_state=0)

          return X_train,X_test,Y_train,Y_test

def encoding_and_scaling(X_train,X_test):
       cat_cols = X_train.select_dtypes(include=["object", "string"]).columns
       num_cols = X_train.select_dtypes(exclude="object").columns

       preprocessor=ColumnTransformer(transformers=[
             ("num",StandardScaler(),num_cols),
             ("cat",OneHotEncoder(handle_unknown='ignore'),cat_cols)
       ])

       X_train_processed=preprocessor.fit_transform(X_train)
       X_test_processed=preprocessor.transform(X_test)
       return X_train_processed,X_test_processed,preprocessor

from imblearn.over_sampling import RandomOverSampler

def apply_oversampling(X_train, Y_train):
    ros = RandomOverSampler(random_state=42)
    X_res, Y_res = ros.fit_resample(X_train, Y_train)
    return X_res, Y_res


if __name__ == "__main__":

    # Charger les données
    df =pd.read_csv("data/raw/raw_modifies.csv")

    print("Dataset chargé :", df.shape)

    # Nettoyage général
    df = clean_data(df)

    # Nettoyage des années
    df = clean_annee(df, "annee")

    print("Nettoyage terminé")

    # Split
    X_train, X_test, Y_train, Y_test = split_data(
        df,
        prix_col="prix"
    )

    print("Split terminé")

    # Encoding + Scaling
    X_train_processed, X_test_processed, preprocessor = encoding_and_scaling(
        X_train,
        X_test
    )

    print("Encoding + Scaling terminés")

    

    # Affichage dimensions
    print("Train shape :", X_train_processed.shape)
    print("Test shape :", X_test_processed.shape)
   
